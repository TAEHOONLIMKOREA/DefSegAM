"""뺀 사람 GT 65 장의 부품 배치로 맵을 만들어 진짜 맵과 양을 견준다 (짧은 점검 — 저장소 코드가 아니다)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from DefSeg_AM.gen_labelmap import config_labelmap as cfg
from DefSeg_AM.gen_labelmap.data.label_pool import LabelPool
from DefSeg_AM.gen_labelmap.data.maps import make_coords, to_targets
from DefSeg_AM.gen_labelmap.models.diffusion import Diffusion, decode, sample_maps
from DefSeg_AM.gen_labelmap.sampling.draw import load_model

run = sys.argv[1] if len(sys.argv) > 1 else "map_s512"
n_rep = 2
device = torch.device("cuda")
model, info = load_model(cfg.ckpt_dir(run) / "last.pt", device)
pool = LabelPool(holdout="f0", sources=info["config"].get("sources", list(cfg.GT_ROOTS)))
coords = make_coords(cfg.MAP_SIZE, device)
diff = Diffusion(cfg.T_STEPS, device)
gen = torch.Generator(device=device); gen.manual_seed(1234)


def line_len(rs: torch.Tensor) -> np.ndarray:
    """(B, S, S) bool → 장마다 가장 긴 가로 줄의 길이 (칸). 위 · 아래 2 칸의 기울기를 봐준다."""
    d = F.max_pool2d(rs.float()[:, None], (5, 1), stride=1, padding=(2, 0))[:, 0]
    return d.sum(-1).amax(-1).cpu().numpy()


rows = []
N = len(pool.held_layers)
for i in range(0, N, 4):
    f = torch.from_numpy(pool.held_frac[i:i + 4]).to(device).float() / 255.0
    t = to_targets(f, coords)
    b = f.shape[0]
    cond = t["cond"].repeat_interleave(n_rep, 0)
    sw = t["sw"].repeat_interleave(n_rep, 0)
    g = decode(sample_maps(model, diff, cond, sw, steps=cfg.SAMPLE_STEPS, guidance=cfg.SAMPLE_CFG, generator=gen, amp=True))
    valid = t["valid_b"].repeat_interleave(n_rep, 0)
    part = t["part"].repeat_interleave(n_rep, 0)
    g_rs, g_se = (g == 1) & valid, (g == 2) & valid
    r_rs, r_se = t["cls"] == 1, t["cls"] == 2
    gl, rl = line_len(g_rs), line_len(r_rs)
    for k in range(b):
        m = pool.held_layers[i + k]
        for j in range(n_rep):
            q = k * n_rep + j
            rows.append({"key": m["key"], "data": m["data"], "sw_rs": int(t["sw"][k, 0]), "sw_se": int(t["sw"][k, 1]),
                         "real_rs": int(r_rs[k].sum()), "real_se": int(r_se[k].sum()), "real_line": float(rl[k]),
                         "gen_rs": int(g_rs[q].sum()), "gen_se": int(g_se[q].sum()), "gen_line": float(gl[q]),
                         "gen_se_on_part": float((g_se[q] & part[q]).sum() / max(int(g_se[q].sum()), 1)),
                         "part_cells": int(part[q].sum())})

out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("held_check.json")
out.write_text(json.dumps(rows, indent=0))
R = rows


def q(v):
    v = np.asarray(v, float)
    return f"중앙값 {np.median(v):,.0f} · 평균 {v.mean():,.0f} · 10% {np.percentile(v, 10):,.0f} · 90% {np.percentile(v, 90):,.0f}"


print(f"run={run} step={info['step']}  뺀 레이어 {N} 장 × {n_rep} = 만든 맵 {len(R)} 장  (칸 = 512² 의 한 칸)")
for data in ("legacy", "hbnu", "all"):
    S = [r for r in R if data == "all" or r["data"] == data]
    print(f"\n== {data} ({len(S) // n_rep} 레이어)")
    for name, sw, real, genk in (("SE", "sw_se", "real_se", "gen_se"), ("RS", "sw_rs", "real_rs", "gen_rs")):
        on = [r for r in S if r[sw]]
        off = [r for r in S if not r[sw]]
        if on:
            print(f" {name} 켠 맵 {len(on)} 장  진짜: {q([r[real] for r in on])}")
            print(f"                    만든: {q([r[genk] for r in on])}")
            print(f"    만든 맵에 {name} 가 {cfg.MIN_SWITCH_CELLS} 칸 이상 나온 비율 {np.mean([r[genk] >= cfg.MIN_SWITCH_CELLS for r in on]):.2f}"
                  f"   만든 양 / 진짜 양 (합계) {sum(r[genk] for r in on) / max(sum(r[real] for r in on), 1):.2f}")
        if off:
            print(f" {name} 끈 맵 {len(off)} 장  만든 맵에 {name} 가 {cfg.MIN_SWITCH_CELLS} 칸 이상 나온 비율 {np.mean([r[genk] >= cfg.MIN_SWITCH_CELLS for r in off]):.2f}")
    on = [r for r in S if r["sw_rs"]]
    if on:
        print(f" RS 의 가장 긴 가로 줄 (칸, 판 너비 512)  진짜: {q([r['real_line'] for r in on])}")
        print(f"                                          만든: {q([r['gen_line'] for r in on])}")
        print(f"    판 너비의 절반 (256 칸) 을 넘는 줄이 있는 맵  진짜 {np.mean([r['real_line'] >= 256 for r in on]):.2f} · 만든 {np.mean([r['gen_line'] >= 256 for r in on]):.2f}")
    se = [r for r in S if r["gen_se"] >= cfg.MIN_SWITCH_CELLS]
    if se:
        print(f" 만든 SE 가 부품 위에 놓인 비율 (SE 가 나온 {len(se)} 장) {np.mean([r['gen_se_on_part'] for r in se]):.3f}")
