"""SoMA — Singular Value Decomposed Minor Components Adaptation (Yun et al., CVPR 2025, arXiv 2412.04077).

사전학습 가중치 W 를 SVD 해서 **가장 작은 특이값 r 개의 성분 (minor components) 만 학습**하고, 나머지 (W_res) 는 얼려 둔다:

    W = U Σ Vᵀ                      B = U[:, -r:] · √Σ[-r:]        A = √Σ[-r:] · Vᵀ[-r:, :]
    W_res = W − B·A  (얼림)          forward:  y = W_res x + b + B (A x)

처음에는 B·A 가 W 의 minor 성분 그대로라 **출력이 사전학습 모델과 같다**. 학습되는 것은 A · B (와 그 층의 bias) 뿐이다.
큰 특이값의 성분 (사전학습이 담은 일반 지식) 은 건드리지 않고, 작은 성분의 방향만 새 과제에 맞게 움직인다는 생각이다.

공식 코드 (github.com/ysj9909/SoMA — `rein/peft/sora.py` 의 `Linear.sora_init`) 를 읽고 옮겼다. 공식 설정:
r = 16 · lora_alpha = r (배율 1) · dropout 0 · 대상 = attention 의 q · k · v · proj 와 MLP 의 fc1 · fc2 · 그 층들의 bias 도 학습.

**공식 구현과 다른 점 하나** — torch.hub 의 DINOv2 는 q · k · v 가 한 Linear (`qkv`: D → 3D) 로 묶여 있다. 공식 구현은 가중치를 q · k · v
세 Linear 로 나눠 놓고 (convert 스크립트의 `split_qkv_weights`) 하나씩 SVD 한다. 여기서는 Linear 를 나누지 않고 `groups=3` 으로 같은 일을 한다:
가중치를 출력 쪽으로 세 조각 (각 D × D) 으로 보고 조각마다 따로 SVD · 따로 A, B 를 둔다 (수식으로 공식 구현과 같다).

의존: torch 뿐 (저장소의 다른 코드를 임포트하지 않는다).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

TARGETS = ("qkv", "proj", "fc1", "fc2")          # DINOv2 block 안의 Linear — attn.qkv · attn.proj · mlp.fc1 · mlp.fc2
_TARGET_PATH = {"qkv": ("attn", "qkv"), "proj": ("attn", "proj"), "fc1": ("mlp", "fc1"), "fc2": ("mlp", "fc2")}
_TARGET_GROUPS = {"qkv": 3, "proj": 1, "fc1": 1, "fc2": 1}
COMPONENTS = ("minor", "principal")              # minor = SoMA, principal = PiSSA 식 (큰 특이값 쪽 — 견줄 때만)


def _svd_factors(weight: torch.Tensor, rank: int, component: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(out, in) 가중치 → (A (r, in), B (out, r)) — float64 · CPU 에서 SVD 한 뒤 float32 로 (같은 가중치면 같은 값이 나오게)."""
    w = weight.detach().to("cpu", torch.float64)
    u, s, vh = torch.linalg.svd(w, full_matrices=False)             # 특이값은 큰 것부터
    if rank > s.numel():
        raise ValueError(f"rank {rank} > min(out, in) = {s.numel()}")
    sl = slice(s.numel() - rank, s.numel()) if component == "minor" else slice(0, rank)
    root = torch.sqrt(s[sl])
    a = root[:, None] * vh[sl, :]                                   # diag(√S) · Vh
    b = u[:, sl] * root[None, :]                                    # U · diag(√S)
    return a.to(torch.float32), b.to(torch.float32)


class SomaLinear(nn.Module):
    """`nn.Linear` 를 대신하는 층: y = F.linear(x, W_res, bias) + B(A(x)).

    groups > 1 이면 가중치를 출력 쪽으로 groups 개의 같은 크기 조각으로 보고 조각마다 따로 분해한다 (DINOv2 의 `qkv`).
        A       (groups · r, in)        학습
        B       (groups, out/groups, r) 학습
        weight  (out, in)               W_res — 얼림 (ckpt 에 넣지 않는다. 사전학습 가중치와 A_init · B_init 에서 다시 만든다)
        A_init · B_init                 처음의 A · B (얼림) — ckpt 에 함께 저장해 W_res 를 SVD 없이 똑같이 되살린다
    """

    def __init__(self, base: nn.Linear, rank: int, groups: int = 1, train_bias: bool = True, component: str = "minor",
                 init: tuple[torch.Tensor, torch.Tensor] | None = None):
        super().__init__()
        if component not in COMPONENTS:
            raise ValueError(f"component 는 {COMPONENTS} 가운데 하나다: {component!r}")
        out_f, in_f = base.weight.shape
        if out_f % groups:
            raise ValueError(f"out_features {out_f} 가 groups {groups} 로 나뉘지 않는다")
        self.in_features, self.out_features = in_f, out_f
        self.rank, self.groups, self.component = rank, groups, component
        og = out_f // groups
        w = base.weight.detach()
        if init is None:
            parts = [_svd_factors(w[g * og:(g + 1) * og], rank, component) for g in range(groups)]
            a0 = torch.cat([p[0] for p in parts], dim=0)                                    # (G·r, in)
            b0 = torch.stack([p[1] for p in parts], dim=0)                                  # (G, og, r)
        else:
            a0, b0 = (t.detach().to("cpu", torch.float32).clone() for t in init)
            if a0.shape != (groups * rank, in_f) or b0.shape != (groups, og, rank):
                raise ValueError(f"저장된 A_init {tuple(a0.shape)} · B_init {tuple(b0.shape)} 이 이 층 (groups {groups}, r {rank}, {out_f}×{in_f}) 과 맞지 않는다")
        a0, b0 = a0.to(w.device), b0.to(w.device)
        self.A = nn.Parameter(a0.clone())
        self.B = nn.Parameter(b0.clone())
        # 얼린 값 셋은 buffer 가 아니라 requires_grad=False 인 Parameter 로 둔다 — DDP 는 forward 마다 buffer 를 rank 0 에서
        # 다른 rank 로 다시 보낸다 (W_res 만 9 block 에 255 MB). Parameter 는 보내지 않는다.
        self.A_init = nn.Parameter(a0.clone(), requires_grad=False)
        self.B_init = nn.Parameter(b0.clone(), requires_grad=False)
        self.weight = nn.Parameter((w - self._delta(a0, b0)).clone(), requires_grad=False)   # W_res
        if base.bias is not None:
            self.bias = nn.Parameter(base.bias.detach().clone(), requires_grad=bool(train_bias))
        else:
            self.register_parameter("bias", None)

    def _delta(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """A · B → (out, in) 의 저계수 행렬 (조각마다 B_g · A_g 를 세로로 쌓은 것)."""
        a = a.reshape(self.groups, self.rank, self.in_features)
        return torch.bmm(b, a).reshape(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        h = F.linear(x, self.A)                                                             # (…, G·r)
        if self.groups == 1:
            return out + F.linear(h, self.B[0])
        h = h.unflatten(-1, (self.groups, self.rank))                                       # (…, G, r)
        return out + torch.einsum("...gr,gor->...go", h, self.B).flatten(-2)                # (…, G·og) = (…, out)

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        """지금의 A · B 를 합친 가중치 (out, in) — 추론 때 보통의 Linear 로 되돌릴 때 쓴다 (추가 비용 0)."""
        return self.weight + self._delta(self.A, self.B)

    @torch.no_grad()
    def drift(self) -> float:
        """학습이 가중치를 얼마나 옮겼는가 — ‖B·A − B_init·A_init‖_F / ‖W_사전학습‖_F."""
        d = self._delta(self.A, self.B) - self._delta(self.A_init, self.B_init)
        w0 = self.weight + self._delta(self.A_init, self.B_init)
        return float(d.norm() / w0.norm())

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, rank={self.rank}, groups={self.groups}, "
                f"component={self.component}, bias={'train' if (self.bias is not None and self.bias.requires_grad) else 'frozen'}")


def apply_soma(backbone: nn.Module, rank: int = 16, first_block: int = 0, targets: tuple[str, ...] = TARGETS,
               train_bias: bool = True, component: str = "minor",
               init_state: dict[str, torch.Tensor] | None = None) -> dict[str, SomaLinear]:
    """DINOv2 (torch.hub) 의 block `first_block` 부터 끝까지 대상 Linear 를 `SomaLinear` 로 바꾼다 → {이름: 층}.

    이름은 `blocks.<i>.attn.qkv` 꼴이다. `first_block` 앞의 block 은 손대지 않는다 (얼린 채).
    `init_state` (ckpt 에서 읽은 `<이름>.A_init` · `<이름>.B_init`) 를 주면 SVD 를 다시 하지 않고 그 값으로 W_res 를 만든다.
    """
    if getattr(backbone, "chunked_blocks", False):
        raise ValueError("block 이 묶음 (chunked) 인 백본은 다루지 않는다 — torch.hub 의 DINOv2 는 묶지 않는다")
    unknown = [t for t in targets if t not in _TARGET_PATH]
    if unknown:
        raise ValueError(f"대상은 {TARGETS} 가운데서 고른다: {unknown}")
    n_blocks = len(backbone.blocks)
    if not 0 <= first_block < n_blocks:
        raise ValueError(f"first_block {first_block} 이 block 수 {n_blocks} 를 벗어난다")
    layers: dict[str, SomaLinear] = {}
    for i in range(first_block, n_blocks):
        blk = backbone.blocks[i]
        for t in targets:
            parent_name, child = _TARGET_PATH[t]
            parent = getattr(blk, parent_name)
            base = getattr(parent, child)
            if not isinstance(base, nn.Linear):
                raise TypeError(f"blocks.{i}.{parent_name}.{child} 가 nn.Linear 가 아니다 ({type(base).__name__}) — 이미 바꿨거나 다른 구조의 백본이다")
            name = f"blocks.{i}.{parent_name}.{child}"
            init = None
            if init_state is not None:
                try:
                    init = (init_state[f"{name}.A_init"], init_state[f"{name}.B_init"])
                except KeyError as e:
                    raise KeyError(f"ckpt 에 {name} 의 처음 값 (A_init · B_init) 이 없다 — 다른 설정으로 학습한 모델이다") from e
            layer = SomaLinear(base, rank, groups=_TARGET_GROUPS[t], train_bias=train_bias, component=component, init=init)
            setattr(parent, child, layer)
            layers[name] = layer
    return layers
