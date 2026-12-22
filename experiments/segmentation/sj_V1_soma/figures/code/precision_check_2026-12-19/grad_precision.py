"""측정 (학습 없음): 같은 배치에서 SoMA 가중치의 gradient 를 fp32 와 bf16 (백본만 autocast) 로 구해 견준다.
decoder 는 기준선 J (fold 0) 의 학습된 것을 넣는다 — 무작위 decoder 의 gradient 가 아니라 실제 학습 도중과 비슷한 것을 보려고.
레이어 6 장 (HBNU 3 · 기존 GT 3), 1036², 가중 CE (기준선의 가중치)."""
from pathlib import Path
import json
import numpy as np, torch, torch.nn.functional as F
from DefSeg_AM.common.data.image_utils import normalize_image, resize_image_uint8, resize_label
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg
from DefSeg_AM.experiments.segmentation.v6_diva.inference.evaluate import load_sample_native
from DefSeg_AM.experiments.segmentation.v9_staged import config_v9 as v9cfg
from DefSeg_AM.experiments.segmentation.v9_staged.data.stage_data import data_samples
from DefSeg_AM.experiments.segmentation.sj_V1_soma.models.model_soma import SomaDefSegModel

RUN = "vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J"
import sys
dev = torch.device("cuda"); S = 1036; FOLD = int(sys.argv[1])    # 0 = 그 decoder 가 본 적 없는 레이어 · 1 = 학습한 레이어
ck = torch.load(v6cfg.run_ckpt_dir(RUN, "f0") / "last.pt", map_location="cpu", weights_only=False)
rj = json.loads((v6cfg.run_fig_dir(RUN, "f0") / "run.json").read_text())
w = torch.tensor(rj["class_weights"], device=dev, dtype=torch.float32)

m32 = SomaDefSegModel(backbone_name=v6cfg.DINO_BACKBONE, n_classes=10, grad_checkpoint=True, backbone_precision="fp32").to(dev)
m32.load_trainable_state_dict(ck["model_state"])            # decoder 만 — SoMA 는 처음 값
init = {k: v for k, v in m32.trainable_state_dict().items()}
m16 = SomaDefSegModel(backbone_name=v6cfg.DINO_BACKBONE, n_classes=10, grad_checkpoint=True, backbone_precision="bf16", soma_init_state=init).to(dev)
m16.load_trainable_state_dict(init)
for m in (m32, m16):
    m.train(); m.backbone.eval()

def batch(keys, by):
    xs0, xs1, ys = [], [], []
    for k in keys:
        i0, i1, gt = load_sample_native(by[k])
        xs0.append(torch.from_numpy(normalize_image(resize_image_uint8(i0, S))))
        xs1.append(torch.from_numpy(normalize_image(resize_image_uint8(i1, S))))
        ys.append(torch.from_numpy(resize_label(gt, S).astype(np.int64)))
    return torch.stack(xs0).to(dev), torch.stack(xs1).to(dev), torch.stack(ys).to(dev)

def grads(m, x0, x1, y):
    m.zero_grad(set_to_none=True)
    torch.manual_seed(1234); torch.cuda.manual_seed_all(1234)      # decoder 의 Dropout2d 가 같은 칸을 끄게 한다
    logits = m(x0, x1)
    loss = F.cross_entropy(logits, y, weight=w, ignore_index=-1)
    loss.backward()
    g = {n: p.grad.detach().double().flatten().cpu() for n, p in m.named_parameters() if p.requires_grad and p.grad is not None and ".soma" not in n and "decoder" not in n}
    return loss.item(), logits.detach(), {n: p.grad.detach().double().flatten().cpu() for n, p in m.named_parameters() if p.requires_grad and p.grad is not None}

out = []
for data in ("hbnu", "legacy"):
    keys = json.loads(v9cfg.cv_list_file(data, FOLD).read_text())["val"][::7][:4]
    by = {s.key: s for s in data_samples(data)}
    for k in keys:
        x0, x1, y = batch([k], by)
        l32, z32, g32 = grads(m32, x0, x1, y)
        l16, z16, g16 = grads(m16, x0, x1, y)
        l32b, _, g32b = grads(m32, x0, x1, y)                               # fp32 를 두 번 — 같은 계산의 흔들림 (바닥)
        soma = [n for n in g32 if n.startswith("backbone.")]
        dec = [n for n in g32 if not n.startswith("backbone.")]
        def cos(a, b, names):
            va = torch.cat([a[n] for n in names]); vb = torch.cat([b[n] for n in names])
            return float(torch.dot(va, vb) / (va.norm() * vb.norm() + 1e-30)), float(vb.norm() / (va.norm() + 1e-30))
        per = {n: cos(g32, g16, [n])[0] for n in soma}
        kinds = {}
        for tag in (".A", ".B", ".bias"):
            ns = [n for n in soma if n.endswith(tag)]
            kinds[tag] = cos(g32, g16, ns)
        c_s, r_s = cos(g32, g16, soma); c_d, r_d = cos(g32, g16, dec); c_floor, _ = cos(g32, g32b, soma)
        agree = float((z32.argmax(1) == z16.argmax(1)).float().mean())
        worst = sorted(per.items(), key=lambda t: t[1])[:3]
        rec = {"data": data, "key": k, "loss_fp32": l32, "loss_bf16": l16, "argmax_agree": agree, "logit_maxdiff": float((z32 - z16).abs().max()),
               "cos_soma": c_s, "norm_ratio_soma": r_s, "cos_decoder": c_d, "norm_ratio_decoder": r_d, "cos_fp32_twice": c_floor,
               "cos_A": kinds[".A"][0], "cos_B": kinds[".B"][0], "cos_bias": kinds[".bias"][0], "worst_layers": worst,
               "n_layers_cos_below_0.9": sum(v < 0.9 for v in per.values()), "n_soma_tensors": len(per)}
        out.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
json.dump(out, open(Path(__file__).resolve().parent / f"grad_precision_f{FOLD}.json", "w"), indent=1, ensure_ascii=False)
print("mean cos soma", np.mean([r["cos_soma"] for r in out]), "A", np.mean([r["cos_A"] for r in out]), "B", np.mean([r["cos_B"] for r in out]), "bias", np.mean([r["cos_bias"] for r in out]), "decoder", np.mean([r["cos_decoder"] for r in out]))
