"""SoMA 모듈 점검: 처음에 사전학습 모델과 같은가 · 가중치 수 · ckpt 왕복 · 1036² 에서의 메모리와 속도."""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import torch, torch.nn.functional as F
from DefSeg_AM.common.models.model import DefSegModel
from DefSeg_AM.experiments.segmentation.sj_V1_soma.models.model_soma import SomaDefSegModel

dev = torch.device("cuda")
BB = "dinov2_vitb14_reg"
out = {}

def build(cls, **kw):
    torch.manual_seed(0)
    return cls(backbone_name=BB, n_classes=10, **kw).to(dev)

if "equiv" in sys.argv:
    base = build(DefSegModel); soma = build(SomaDefSegModel)
    out["soma_config"] = soma.soma_config
    out["params"] = soma.soma_param_count()
    torch.manual_seed(1)
    x0 = torch.rand(2, 3, 560, 560, device=dev); x1 = torch.rand(2, 3, 560, 560, device=dev)
    base.eval(); soma.eval()
    with torch.no_grad():
        fb = base._multi_scale_features(x0); fs = soma._multi_scale_features(x0)
        out["feat_max_abs_diff"] = [float((a - b).abs().max()) for a, b in zip(fb, fs)]
        out["feat_abs_mean"] = [float(a.abs().mean()) for a in fb]
        lb = base(x0, x1); ls = soma(x0, x1)
        out["logit_max_abs_diff"] = float((lb - ls).abs().max()); out["logit_abs_mean"] = float(lb.abs().mean())
        out["argmax_agree"] = float((lb.argmax(1) == ls.argmax(1)).float().mean())
    # 특이값: block 3 의 qkv 의 q 조각 — 건드리는 성분이 전체에서 얼마나 작은가
    w = torch.hub.load("facebookresearch/dinov2:main", BB, trust_repo=True, verbose=False).blocks[3].attn.qkv.weight[:768].double()
    s = torch.linalg.svdvals(w)
    out["sv_block3_q"] = {"max": float(s[0]), "median": float(s[384]), "minor16_max": float(s[-16]), "min": float(s[-1]),
                          "minor16_energy_frac": float((s[-16:] ** 2).sum() / (s ** 2).sum())}
    # 기울기가 SoMA 로 흐르는가 · 얼린 block 에는 없는가
    soma.train(); soma.backbone.eval()
    y = torch.randint(0, 10, (2, 560, 560), device=dev)
    loss = F.cross_entropy(soma(x0, x1), y); loss.backward()
    g = {n: float(l.A.grad.norm()) for n, l in soma.soma_layers.items()}
    out["grad_A_norm_first_last"] = [list(g.items())[0], list(g.items())[-1]]
    out["n_requires_grad_backbone"] = sum(p.requires_grad for p in soma.backbone.parameters())
    out["frozen_block0_has_grad"] = any(p.grad is not None for p in soma.backbone.blocks[0].parameters())
    # ckpt 왕복: A · B 를 흔들고 저장 → 새 모델 (저장된 처음 값으로) → 같은 출력
    with torch.no_grad():
        for l in soma.soma_layers.values():
            l.A.add_(torch.randn_like(l.A) * 1e-2); l.B.add_(torch.randn_like(l.B) * 1e-2)
            l.bias.add_(0.01)
    sd = {k: v.cpu().clone() for k, v in soma.trainable_state_dict().items()}
    out["ckpt_tensors"] = len(sd); out["ckpt_MB"] = round(sum(v.numel() * 4 for v in sd.values()) / 2**20, 1)
    soma.eval()
    with torch.no_grad():
        ref = soma(x0, x1)
        m2 = build(SomaDefSegModel, soma_init_state=sd); m2.load_trainable_state_dict(sd); m2.eval()
        out["roundtrip_max_abs_diff"] = float((m2(x0, x1) - ref).abs().max())
        out["drift_after_perturb"] = soma.soma_drift()
        # 합치기: 보통의 DINOv2 에 합친 가중치를 넣으면 같은 출력인가 (추론 비용 0)
        plain = build(DefSegModel); plain.load_trainable_state_dict({k: v for k, v in sd.items() if not k.startswith("soma.")})
        for name, l in soma.soma_layers.items():
            mod = plain.backbone
            for part in name.split("."):
                mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
            mod.weight.copy_(l.merged_weight()); mod.bias.copy_(l.bias)
        plain.eval()
        out["merged_max_abs_diff"] = float((plain(x0, x1) - ref).abs().max())
    print(json.dumps(out, indent=1, ensure_ascii=False))

if "bench" in sys.argv:
    S = 1036
    def bench(tag, cls, bs, steps=6, **kw):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        m = build(cls, **kw); m.train(); m.backbone.eval()
        opt = torch.optim.AdamW(m.trainable_parameters(), lr=1e-4)
        x0 = torch.rand(bs, 3, S, S, device=dev); x1 = torch.rand(bs, 3, S, S, device=dev); y = torch.randint(0, 10, (bs, S, S), device=dev)
        ts = []
        try:
            for i in range(steps):
                torch.cuda.synchronize(); t = time.time()
                loss = F.cross_entropy(m(x0, x1), y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                torch.cuda.synchronize(); ts.append(time.time() - t)
            r = {"tag": tag, "bs": bs, "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                 "reserved_GB": round(torch.cuda.max_memory_reserved() / 2**30, 2), "s_per_step": round(sum(ts[2:]) / len(ts[2:]), 3)}
        except torch.OutOfMemoryError:
            r = {"tag": tag, "bs": bs, "oom": True, "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        del m, opt; print(json.dumps(r), flush=True)
    bench("frozen (baseline)", DefSegModel, 4)
    bench("soma", SomaDefSegModel, 4)
    bench("soma + grad ckpt", SomaDefSegModel, 4, grad_checkpoint=True)
    bench("soma", SomaDefSegModel, 2)
    bench("soma + grad ckpt", SomaDefSegModel, 2, grad_checkpoint=True)
