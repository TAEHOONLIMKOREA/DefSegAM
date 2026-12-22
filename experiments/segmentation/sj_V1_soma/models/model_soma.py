"""SomaDefSegModel — `DefSegModel` (DINOv2 얼림 + DPT decoder) 의 백본에 SoMA 를 건 모델.

`common/models/model.py` 는 고치지 않는다 (다른 버전과 형제 프로젝트가 쓴다) — 그 클래스를 물려받아 달라지는 것만 덮어쓴다:

    1. 백본의 block `first_block` 부터 끝까지 attention · MLP 의 Linear 를 `SomaLinear` 로 바꾼다 (models/soma.py)
    2. `_multi_scale_features` — 원래는 통째로 `torch.no_grad()` 다. 여기서는 **앞쪽의 얼린 block 만 no_grad** 로 돌고
       SoMA 를 건 block 은 기울기를 흘린다. 내놓는 특징은 `get_intermediate_layers(reshape=True, norm=True)` 와 같은 것이다
    3. 학습되는 가중치 · ckpt 에 SoMA 의 A · B · bias (와 처음 값 A_init · B_init) 가 더해진다

`first_block` 의 기본값은 논문의 규칙을 따른다 — "decoder 에 가장 높은 해상도로 들어가는 특징을 내는 block 까지 얼린다":
우리의 특징은 block 2 · 5 · 8 · 11 에서 나오므로 block 0 – 2 를 얼리고 3 – 11 에 건다 (논문의 ViT-L: 특징 7 · 11 · 15 · 23 → 0 – 7 얼림).

`backbone_precision="bf16"` 이면 백본만 `torch.autocast(bfloat16)` 안에서 돈다 (decoder · 손실은 fp32 그대로). 1036² 에서 fp32 의 1/3 시간이다.
값이 조금 달라지므로 이 값은 ckpt 에 적히고, 채점도 같은 정밀도로 한다.

`grad_checkpoint=True` 면 SoMA 를 건 block 마다 `torch.utils.checkpoint` 를 쓴다 — 역전파 때 block 을 한 번 더 계산하는 대신
block 안쪽의 중간 값을 쌓아 두지 않는다 (메모리 ↓ · 시간 ↑, 값은 같다). 1036² 는 토큰이 5,481 개라 필요할 수 있다.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .....common.models.model import DefSegModel
from .soma import COMPONENTS, TARGETS, SomaLinear, apply_soma

PRECISIONS = ("fp32", "bf16")

SOMA_PREFIX = "soma."                      # ckpt 의 state_dict 에서 SoMA 텐서의 이름 머리 (`soma.blocks.3.attn.qkv.A`)
_SOMA_TENSORS = ("A", "B", "bias", "A_init", "B_init")


class SomaDefSegModel(DefSegModel):
    def __init__(self, *args, soma_rank: int = 16, soma_first_block: int | None = None,
                 soma_targets: tuple[str, ...] = TARGETS, soma_bias: bool = True, soma_component: str = "minor",
                 soma_init_state: dict[str, torch.Tensor] | None = None, grad_checkpoint: bool = False,
                 backbone_precision: str = "fp32", **kwargs):
        super().__init__(*args, **kwargs)
        if soma_component not in COMPONENTS:
            raise ValueError(f"soma_component 는 {COMPONENTS} 가운데 하나다: {soma_component!r}")
        if backbone_precision not in PRECISIONS:
            raise ValueError(f"backbone_precision 은 {PRECISIONS} 가운데 하나다: {backbone_precision!r}")
        if soma_first_block is None:
            soma_first_block = min(self.intermediate_layers) + 1          # 논문의 규칙 (모듈 설명)
        init_state = None
        if soma_init_state is not None:                                   # `soma.` 머리가 붙은 채로 와도 받는다
            init_state = {(k[len(SOMA_PREFIX):] if k.startswith(SOMA_PREFIX) else k): v for k, v in soma_init_state.items()}
        self.soma_layers: dict[str, SomaLinear] = apply_soma(
            self.backbone, rank=soma_rank, first_block=soma_first_block, targets=tuple(soma_targets),
            train_bias=soma_bias, component=soma_component, init_state=init_state)
        self.soma_first_block = int(soma_first_block)
        self.grad_checkpoint = bool(grad_checkpoint)
        self.backbone_precision = backbone_precision
        # ckpt 의 config 에 그대로 적는다 — 채점할 때 이 값으로 같은 모델을 짓는다 (grad_checkpoint 는 결과를 바꾸지 않아 넣지 않는다)
        self.soma_config = {"rank": int(soma_rank), "first_block": int(soma_first_block), "targets": list(soma_targets),
                            "bias": bool(soma_bias), "component": soma_component, "n_blocks": len(self.backbone.blocks),
                            "precision": backbone_precision}

    # ------------------------------------------------------------------
    # 백본 — 얼린 block 은 no_grad, SoMA 를 건 block 은 기울기를 흘린다
    # ------------------------------------------------------------------
    def _multi_scale_features(self, img: torch.Tensor) -> list[torch.Tensor]:
        if self.backbone_precision == "bf16" and img.is_cuda:
            # 백본만 bfloat16 으로 (학습 · 추론 모두 같은 정밀도). 나온 특징은 fp32 로 되돌려 decoder 에 준다
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feats = self._backbone_features(img)
            return [f.float() for f in feats]
        return self._backbone_features(img)

    def _backbone_features(self, img: torch.Tensor) -> list[torch.Tensor]:
        bb = self.backbone
        B, _, H, W = img.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0, (
            f"H={H} W={W} must be multiples of patch_size={self.patch_size}"
        )
        take = set(self.intermediate_layers)
        outs: dict[int, torch.Tensor] = {}
        with torch.no_grad():
            x = bb.prepare_tokens_with_masks(img)
            for i in range(self.soma_first_block):
                x = bb.blocks[i](x)
                if i in take:
                    outs[i] = x
        use_ckpt = self.grad_checkpoint and torch.is_grad_enabled()
        for i in range(self.soma_first_block, len(bb.blocks)):
            x = checkpoint(bb.blocks[i], x, use_reentrant=False) if use_ckpt else bb.blocks[i](x)
            if i in take:
                outs[i] = x
        feats = []
        skip = 1 + bb.num_register_tokens                                  # cls + register 토큰을 떼고 patch 토큰만
        for i in self.intermediate_layers:                                 # get_intermediate_layers(reshape=True, norm=True) 와 같은 처리
            o = bb.norm(outs[i])[:, skip:]
            feats.append(o.reshape(B, H // self.patch_size, W // self.patch_size, -1).permute(0, 3, 1, 2).contiguous())
        return feats

    # ------------------------------------------------------------------
    # 학습되는 가중치 · ckpt
    # ------------------------------------------------------------------
    def decoder_parameters(self) -> list[nn.Parameter]:
        return super().trainable_parameters()

    def soma_parameters(self) -> list[nn.Parameter]:
        """SoMA 의 A · B 와 (학습하는) bias."""
        params: list[nn.Parameter] = []
        for layer in self.soma_layers.values():
            params += [layer.A, layer.B]
            if layer.bias is not None and layer.bias.requires_grad:
                params.append(layer.bias)
        return params

    def trainable_parameters(self):
        return self.decoder_parameters() + self.soma_parameters()

    def trainable_state_dict(self) -> dict:
        sd = super().trainable_state_dict()
        for name, layer in self.soma_layers.items():
            for t in _SOMA_TENSORS:
                v = getattr(layer, t)
                if v is not None:
                    sd[f"{SOMA_PREFIX}{name}.{t}"] = v.detach()
        return sd

    def load_trainable_state_dict(self, sd: dict) -> None:
        """decoder 와 SoMA 의 가중치를 읽어 넣는다.

        SoMA 텐서가 없는 state (얼린 백본으로 배운 v6 – v9 의 ckpt) 면 decoder 만 읽고 SoMA 는 처음 값 그대로 둔다 (= 사전학습 백본).
        SoMA 텐서가 있으면 이 모델의 층과 이름이 꼭 맞아야 하고, 저장된 처음 값 (A_init · B_init) 이 이 모델의 것과 같아야 한다 —
        다르면 W_res 가 어긋난다. ckpt 로 모델을 만들 때는 `soma_init_state=ckpt["model_state"]` 로 지어 처음 값을 그대로 쓴다.
        """
        super().load_trainable_state_dict(sd)
        soma_keys = [k for k in sd if k.startswith(SOMA_PREFIX)]
        if not soma_keys:
            return
        want = {f"{SOMA_PREFIX}{name}.{t}" for name, layer in self.soma_layers.items() for t in _SOMA_TENSORS if getattr(layer, t) is not None}
        if set(soma_keys) != want:
            miss, extra = sorted(want - set(soma_keys))[:3], sorted(set(soma_keys) - want)[:3]
            raise ValueError(f"ckpt 의 SoMA 텐서가 이 모델과 다르다 (없는 것 {miss}, 남는 것 {extra}) — rank · first_block · 대상이 같은지 본다")
        with torch.no_grad():
            for name, layer in self.soma_layers.items():
                p = f"{SOMA_PREFIX}{name}."
                for t in ("A_init", "B_init"):
                    saved, cur = sd[p + t].to(getattr(layer, t)), getattr(layer, t)
                    if not torch.allclose(saved, cur, rtol=0, atol=1e-6):
                        raise ValueError(f"{name} 의 처음 값 ({t}) 이 ckpt 와 다르다 — 모델을 soma_init_state=<ckpt 의 state> 로 지어야 한다")
                layer.A.copy_(sd[p + "A"])
                layer.B.copy_(sd[p + "B"])
                if layer.bias is not None:
                    layer.bias.copy_(sd[p + "bias"])

    # ------------------------------------------------------------------
    # 점검용
    # ------------------------------------------------------------------
    def soma_param_count(self) -> dict:
        ab = sum(l.A.numel() + l.B.numel() for l in self.soma_layers.values())
        bias = sum(l.bias.numel() for l in self.soma_layers.values() if l.bias is not None and l.bias.requires_grad)
        dec = sum(p.numel() for p in self.decoder_parameters())
        return {"soma_AB": ab, "soma_bias": bias, "soma_total": ab + bias, "decoder": dec,
                "backbone_total": sum(p.numel() for p in self.backbone.parameters()) + sum(l.weight.numel() for l in self.soma_layers.values())}

    @torch.no_grad()
    def soma_drift(self) -> dict:
        """학습이 백본을 얼마나 옮겼는가 — 층마다의 ‖ΔW‖/‖W‖ 의 평균 · 최대."""
        d = {name: layer.drift() for name, layer in self.soma_layers.items()}
        vals = list(d.values())
        return {"mean": sum(vals) / max(1, len(vals)), "max": max(vals) if vals else 0.0,
                "argmax": max(d, key=d.get) if d else None}
