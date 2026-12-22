"""뺀 사람 GT 65 장의 부품 배치 · 스위치로 맵을 만들어 — 결함 여덟 종류의 양을 진짜 맵과 견준다 (짧은 점검 — 저장소 코드가 아니다).

gen_labelmap 의 `held_check_2026-12-02/held_sweep*.py` 를 8 클래스판으로 옮긴 것이다. 그리는 설정 (가중치 · guidance) 을 바꿔 가며 잰다.

    cd 3DP_VPPM && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일>
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from DefSeg_AM.gen_labelmap_c8 import config_labelmap_c8 as cfg
from DefSeg_AM.gen_labelmap_c8.data.label_pool import LabelPool
from DefSeg_AM.gen_labelmap_c8.data.maps import make_coords, to_targets
from DefSeg_AM.gen_labelmap_c8.models.diffusion import Diffusion, decode, sample_maps
from DefSeg_AM.gen_labelmap_c8.models.unet import build_unet

RUN = "map_c8_s512"
OUT = Path(__file__).resolve().parent
device = torch.device("cuda")
ck = torch.load(cfg.ckpt_dir(RUN) / "last.pt", map_location="cpu", weights_only=False)
conf = ck["config"]
pool = LabelPool(holdout="f0", sources=conf.get("sources", list(cfg.DATA_NAMES)), dscnn_classes=conf.get("dscnn_classes"))
coords = make_coords(cfg.MAP_SIZE, device)
diff = Diffusion(cfg.T_STEPS, device)
AB = list(cfg.GEN_ABBRS)                      # ['IS', 'PS', 'RS', 'RH', 'SE', 'SP', 'OM', 'DB']
K = cfg.MIN_SWITCH_CELLS
N = len(pool.held_layers)


def get_model(sd):
    m = build_unet(ck["model_cfg"])
    m.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
    return m.to(device).eval()


def line_len(rs: torch.Tensor) -> np.ndarray:
    """(B, S, S) bool → 장마다 가장 긴 가로 줄의 길이 (칸). 위 · 아래 2 칸의 기울기를 봐준다."""
    d = F.max_pool2d(rs.float()[:, None], (5, 1), stride=1, padding=(2, 0))[:, 0]
    return d.sum(-1).amax(-1).cpu().numpy()


def run_one(model, guidance: float, tag: str) -> dict:
    t0 = time.time()
    gen = torch.Generator(device=device); gen.manual_seed(1234)
    sw, real, made, rl, gl, onp = [], [], [], [], [], []
    for i in range(0, N, 8):
        f = torch.from_numpy(pool.held_frac[i:i + 8]).to(device).float() / 255.0
        t = to_targets(f, coords)
        g = decode(sample_maps(model, diff, t["cond"], t["sw"], steps=cfg.SAMPLE_STEPS, guidance=guidance, generator=gen, amp=True))
        g = torch.where(t["valid_b"], g, torch.zeros_like(g))
        sw.append(t["sw"].cpu().numpy())
        real.append(np.stack([(t["cls"] == k + 1).flatten(1).sum(1).cpu().numpy() for k in range(len(AB))], 1))
        made.append(np.stack([(g == k + 1).flatten(1).sum(1).cpu().numpy() for k in range(len(AB))], 1))
        rs = AB.index("RS") + 1
        rl.append(line_len(t["cls"] == rs)); gl.append(line_len(g == rs))
        op = []
        for a in ("SE", "OM"):                                    # 부품 위에 놓이는 결함 — 그리기 전의 부품 배치 (조건) 위에 있는가
            m = g == AB.index(a) + 1
            lay = t["cond"][:, 0] > 0
            op.append(((m & lay).flatten(1).sum(1) / m.flatten(1).sum(1).clamp(min=1)).cpu().numpy())
        onp.append(np.stack(op, 1))
    sw, real, made = np.concatenate(sw).astype(bool), np.concatenate(real).astype(float), np.concatenate(made).astype(float)
    rl, gl, onp = np.concatenate(rl), np.concatenate(gl), np.concatenate(onp)
    rec = {"tag": tag, "guidance": guidance, "classes": {}}
    for k, a in enumerate(AB):
        on, off = sw[:, k], ~sw[:, k]
        rec["classes"][a] = {
            "layers_on": int(on.sum()),
            "amount": float(made[on, k].sum() / max(real[on, k].sum(), 1.0)),
            "median_real": float(np.median(real[on, k])) if on.any() else None,
            "median_made": float(np.median(made[on, k])) if on.any() else None,
            "on_hit": float(np.mean(made[on, k] >= K)) if on.any() else None,
            "off_hit": float(np.mean(made[off, k] >= K)) if off.any() else None,
            "off_cells_mean": float(made[off, k].mean()) if off.any() else None,
        }
    on = sw[:, AB.index("RS")]
    rec["rs_long_line"] = {"real": float(np.mean(rl[on] >= 256)), "made": float(np.mean(gl[on] >= 256))}
    for j, a in enumerate(("SE", "OM")):
        has = made[:, AB.index(a)] >= K
        rec[f"{a}_on_part"] = float(onp[has, j].mean()) if has.any() else None
    rec["seconds"] = time.time() - t0
    print(f"{tag:26s} " + " ".join(f"{a} {rec['classes'][a]['amount']:.2f}" for a in AB)
          + f" | 긴 RS 줄 {rec['rs_long_line']['made']:.2f} (진짜 {rec['rs_long_line']['real']:.2f})  [{rec['seconds']:.0f}초]", flush=True)
    return rec


print(f"run={RUN} step={ck['step']}  뺀 레이어 {N} 장, 한 장에 맵 하나. 양 = 만든 칸의 합 / 진짜 칸의 합 (스위치를 켠 레이어)", flush=True)
res = []
ema = get_model(ck["ema"])
for g in (1.0, 2.0, 4.0, 8.0, 12.0):
    res.append(run_one(ema, g, f"EMA 30000  g{g:g}"))
del ema
raw = get_model(ck["model"])
for g in (1.0, 2.0, 4.0):
    res.append(run_one(raw, g, f"학습용 가중치 30000  g{g:g}"))
del raw
for step in (10000, 20000):
    e = torch.load(cfg.ckpt_dir(RUN) / f"ema_step_{step:06d}.pt", map_location="cpu", weights_only=False)
    res.append(run_one(get_model(e["ema"]), 2.0, f"EMA {step}  g2"))
(OUT / "held_sweep.json").write_text(json.dumps({"run": RUN, "step": int(ck["step"]), "held_layers": N, "min_cells": K, "results": res}, indent=1, ensure_ascii=False))

# ── 표 (markdown)
L = [f"| 가중치 · guidance | " + " | ".join(AB) + " | 긴 RS 줄 |", "|---|" + "---:|" * (len(AB) + 1)]
L.append("| (스위치를 켠 레이어 수) | " + " | ".join(str(res[0]["classes"][a]["layers_on"]) for a in AB) + f" | 진짜 {res[0]['rs_long_line']['real']:.2f} |")
for r in res:
    L.append(f"| {r['tag']} | " + " | ".join(f"{r['classes'][a]['amount']:.2f}" for a in AB) + f" | {r['rs_long_line']['made']:.2f} |")
L += ["", "켠 결함이 나온 비율 / 끈 결함이 나온 비율 (4 칸 이상):", "", "| 가중치 · guidance | " + " | ".join(AB) + " |", "|---|" + "---:|" * len(AB)]
f2 = lambda v: "–" if v is None else f"{v:.2f}"
for r in res:
    L.append(f"| {r['tag']} | " + " | ".join(f"{f2(r['classes'][a]['on_hit'])} / {f2(r['classes'][a]['off_hit'])}" for a in AB) + " |")
L += ["", "부품 위에 놓인 비율 (그 결함이 나온 맵): " + " · ".join(f"{r['tag']} — SE {f2(r['SE_on_part'])} · OM {f2(r['OM_on_part'])}" for r in res[:5])]
(OUT / "held_sweep_table.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
