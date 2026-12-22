"""확산 과정 — 학습 손실과 맵 그리기 (PLAN_PRETRAIN_FINETUNE §3).

`experiments/generators/gen_label/all_8_defects/models/diffusion.py` 를 그대로 복사한 것이다 (저장소의 규칙 — 모델 폴더끼리 임포트하지 않는다). 두 단계가 같은 코드를 쓴다.
- 그리는 것은 **결함 맵** 이다: 채널 아홉 (결함 없음 + 결함 여덟) 을 켜짐 +1 / 꺼짐 −1 의 그림으로 놓고 연속값 확산을 건다 (1,000 단계 cosine · v-prediction · min-SNR 가중).
  다 그린 뒤 칸마다 가장 큰 채널을 고른다 (`decode`).
- 인페인팅이 아니다 — 판 전체를 잡음에서 그린다.
- 조건: 그림 (부품 배치 · 라벨 있음 · 좌표) 은 입력 채널로, 결함 종류의 스위치 여덟 개는 벡터로 준다. guidance 는 스위치에 건다 (켠 예측과 "모름" 의 차이를 키운다).
- 손실: 라벨 없는 칸은 세지 않는다. 결함 칸에 가중을 더 주지 않는다 (config 의 DEFECT_LOSS_WEIGHT = 0).
"""
from __future__ import annotations

import math

import torch

from .. import config_pretrain_finetune as cfg


class Diffusion:
    def __init__(self, T: int = cfg.T_STEPS, device: torch.device | str = "cpu"):
        self.T = T
        s = 0.008
        x = torch.linspace(0, T, T + 1, dtype=torch.float64)
        f = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
        betas = (1 - f[1:] / f[:-1]).clamp(max=0.999)
        ac = torch.cumprod(1 - betas, dim=0)                       # ᾱ_t,  t = 0 … T-1
        self.sqrt_ac = ac.sqrt().float().to(device)
        self.sqrt_1mac = (1 - ac).sqrt().float().to(device)
        self.snr = (ac / (1 - ac)).float().to(device)

    def to(self, device) -> "Diffusion":
        self.sqrt_ac, self.sqrt_1mac, self.snr = (t.to(device) for t in (self.sqrt_ac, self.sqrt_1mac, self.snr))
        return self

    @staticmethod
    def _b(v: torch.Tensor) -> torch.Tensor:
        return v[:, None, None, None]

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """원본에 단계 t 만큼의 잡음을 섞는다."""
        return self._b(self.sqrt_ac[t]) * x0 + self._b(self.sqrt_1mac[t]) * noise

    def v_target(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return self._b(self.sqrt_ac[t]) * noise - self._b(self.sqrt_1mac[t]) * x0

    def x0_eps_from_v(self, x_t: torch.Tensor, t: torch.Tensor, v: torch.Tensor):
        a, s = self._b(self.sqrt_ac[t]), self._b(self.sqrt_1mac[t])
        return a * x_t - s * v, s * x_t + a * v

    def loss_weight(self, t: torch.Tensor, gamma: float = cfg.MIN_SNR_GAMMA) -> torch.Tensor:
        """min-SNR 가중 (v-prediction 꼴): min(SNR, γ) / (SNR + 1)."""
        snr = self.snr[t]
        return torch.clamp(snr, max=gamma) / (snr + 1.0)


def training_loss(model, diff: Diffusion, x0: torch.Tensor, cond: torch.Tensor, sw: torch.Tensor, valid: torch.Tensor,
                  cond_drop: float = cfg.COND_DROP, generator: torch.Generator | None = None):
    """한 배치의 손실. (평균 손실, 표본별 손실, 뽑은 단계) 를 돌려준다.

    x0    (B, 9, S, S)  ±1   결함 맵 (결함 없음 + 결함 여덟)
    cond  (B, 4, S, S)       조건 그림
    sw    (B, 8)        0/1  스위치 — 이 장에 그 결함이 있는가
    valid (B, 1, S, S)  0/1  라벨이 있는 칸 (없는 칸은 손실에서 뺀다)
    """
    B = x0.shape[0]
    t = torch.randint(0, diff.T, (B,), device=x0.device, generator=generator)
    noise = torch.randn(x0.shape, device=x0.device, generator=generator, dtype=x0.dtype)
    x_t = diff.q_sample(x0, t, noise)
    if cond_drop > 0:                                               # 일부 표본은 스위치를 전부 "모름" 으로
        drop = torch.rand(B, device=x0.device, generator=generator) < cond_drop
        sw = torch.where(drop[:, None], torch.full_like(sw, cfg.SW_UNKNOWN), sw)
    v = model(torch.cat([x_t, cond], dim=1), t, sw)
    target = diff.v_target(x0, t, noise)
    defect = (x0[:, :1] < 0).to(x0.dtype)                           # "결함 없음" 채널이 꺼진 칸
    w = valid * (1.0 + cfg.DEFECT_LOSS_WEIGHT * defect)             # (B, 1, S, S)
    per = ((v.float() - target.float()) ** 2 * w).sum(dim=(1, 2, 3)) / (w.sum(dim=(1, 2, 3)).clamp(min=1.0) * x0.shape[1])
    return (per * diff.loss_weight(t)).mean(), per.detach(), t


@torch.no_grad()
def constrain_x0(x0: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """결함 생성 규칙 (`gen_label/rules`) 이 허용하지 않는 칸에서 그 결함을 끈다.

    x0 (B, 9, S, S) 는 그리는 단계의 "다 그린 맵" 의 예측, allowed (B, 8, S, S) bool 은 결함마다 놓일 수 있는 칸.
    허용되지 않은 칸의 결함 채널을 꺼짐 (−1) 으로 두고, 꺼진 것 가운데 가장 셌던 값을 "결함 없음" 채널로 옮긴다 (그 칸은 결함 없음 쪽으로 기운다).
    단계마다 걸므로 모델은 다음 단계에서 "거기에는 그 결함이 없다" 는 그림을 보고 나머지를 맞춰 그린다 — 다 그린 뒤에 지우는 것과 다르다.
    """
    d = x0[:, 1:]
    off = torch.full_like(d, -1.0)
    removed = torch.where(allowed, off, d).amax(dim=1, keepdim=True)
    return torch.cat([torch.maximum(x0[:, :1], removed), torch.where(allowed, d, off)], dim=1)


@torch.no_grad()
def sample_maps(model, diff: Diffusion, cond: torch.Tensor, sw: torch.Tensor, steps: int = cfg.SAMPLE_STEPS,
                guidance: float = cfg.SAMPLE_CFG, generator: torch.Generator | None = None, amp: bool = False,
                allowed: torch.Tensor | None = None) -> torch.Tensor:
    """결함 맵을 그린다 (DDIM, 무작위성은 처음의 잡음뿐).

    cond (B, 4, S, S) 조건 그림 · sw (B, 8) 스위치 (0 끔 · 1 켬).  돌려주는 값: (B, 9, S, S) — `decode` 로 칸마다의 클래스가 된다.
    allowed (B, 8, S, S) bool 을 주면 결함 생성 규칙 (자리) 을 참고해 그린다 — 단계마다 허용되지 않은 칸의 결함을 끈다 (`constrain_x0`). None (기본) 이면 전과 같다.
    """
    dev = cond.device
    B, _, H, W = cond.shape
    x = torch.randn((B, cfg.N_MAP_CH, H, W), device=dev, generator=generator)
    ts = torch.linspace(diff.T - 1, 0, max(1, min(int(steps), diff.T)), device=dev).round().long().unique_consecutive()
    null = torch.full_like(sw, cfg.SW_UNKNOWN)
    use_cfg = guidance != 1.0
    for i, t in enumerate(ts.tolist()):
        tb = torch.full((B,), t, device=dev, dtype=torch.long)
        inp = torch.cat([x, cond], dim=1)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            if use_cfg:
                v_c, v_u = model(torch.cat([inp, inp]), torch.cat([tb, tb]), torch.cat([sw, null])).float().chunk(2)
                v = v_u + guidance * (v_c - v_u)
            else:
                v = model(inp, tb, sw).float()
        x0, _ = diff.x0_eps_from_v(x, tb, v)
        x0 = x0.clamp(-1.0, 1.0)
        if allowed is not None:
            x0 = constrain_x0(x0, allowed)
        if i + 1 < len(ts):
            a_t, s_t = diff._b(diff.sqrt_ac[tb]), diff._b(diff.sqrt_1mac[tb])
            eps = (x - a_t * x0) / s_t
            tp = torch.full((B,), int(ts[i + 1]), device=dev, dtype=torch.long)
            x = diff._b(diff.sqrt_ac[tp]) * x0 + diff._b(diff.sqrt_1mac[tp]) * eps
        else:
            x = x0
    return x


def decode(x0: torch.Tensor) -> torch.Tensor:
    """(B, 9, S, S) → (B, S, S) uint8 — 칸마다 0 결함 없음 · k + 1 = GEN_CLASSES[k] (가장 큰 채널)."""
    return x0.argmax(dim=1).to(torch.uint8)
