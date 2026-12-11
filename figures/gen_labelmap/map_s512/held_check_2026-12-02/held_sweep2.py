"""뺀 사람 GT 65 장의 배치로 — 그리는 설정을 바꿔 가며 결함의 양을 진짜와 견준다 (짧은 점검 — 저장소 코드가 아니다)."""
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from DefSeg_AM.gen_labelmap import config_labelmap as cfg
from DefSeg_AM.gen_labelmap.data.label_pool import LabelPool
from DefSeg_AM.gen_labelmap.data.maps import make_coords, to_targets
from DefSeg_AM.gen_labelmap.models.diffusion import Diffusion, decode, sample_maps
from DefSeg_AM.gen_labelmap.models.unet import build_unet

run = sys.argv[1]
device = torch.device("cuda")
ck = torch.load(cfg.ckpt_dir(run) / "last.pt", map_location="cpu", weights_only=False)
pool = LabelPool(holdout="f0", sources=ck["config"].get("sources", list(cfg.GT_ROOTS)))
coords = make_coords(cfg.MAP_SIZE, device)
diff = Diffusion(cfg.T_STEPS, device)


def get_model(which: str):
    m = build_unet(ck["model_cfg"])
    sd = ck[which]
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    m.load_state_dict(sd)
    return m.to(device).eval()


def line_len(rs):
    d = F.max_pool2d(rs.float()[:, None], (5, 1), stride=1, padding=(2, 0))[:, 0]
    return d.sum(-1).amax(-1).cpu().numpy()


def run_one(model, guidance: float, steps: int, tag: str):
    t0 = time.time()
    gen = torch.Generator(device=device); gen.manual_seed(1234)
    A = {k: [] for k in ("sw_rs", "sw_se", "real_rs", "real_se", "gen_rs", "gen_se", "real_line", "gen_line")}
    N = len(pool.held_layers)
    for i in range(0, N, 8):
        f = torch.from_numpy(pool.held_frac[i:i + 8]).to(device).float() / 255.0
        t = to_targets(f, coords)
        g = decode(sample_maps(model, diff, t["cond"], t["sw"], steps=steps, guidance=guidance, generator=gen, amp=True))
        g_rs, g_se = (g == 1) & t["valid_b"], (g == 2) & t["valid_b"]
        r_rs, r_se = t["cls"] == 1, t["cls"] == 2
        A["sw_rs"] += t["sw"][:, 0].tolist(); A["sw_se"] += t["sw"][:, 1].tolist()
        A["real_rs"] += r_rs.flatten(1).sum(1).tolist(); A["real_se"] += r_se.flatten(1).sum(1).tolist()
        A["gen_rs"] += g_rs.flatten(1).sum(1).tolist(); A["gen_se"] += g_se.flatten(1).sum(1).tolist()
        A["real_line"] += line_len(r_rs).tolist(); A["gen_line"] += line_len(g_rs).tolist()
    A = {k: np.asarray(v, float) for k, v in A.items()}
    on_se, on_rs = A["sw_se"] > 0, A["sw_rs"] > 0
    k = cfg.MIN_SWITCH_CELLS
    print(f"{tag:28s} SE: 양 {A['gen_se'][on_se].sum() / A['real_se'][on_se].sum():.2f} · 중앙값 {np.median(A['gen_se'][on_se]):5.0f} (진짜 {np.median(A['real_se'][on_se]):.0f})"
          f" · 켠 것 {np.mean(A['gen_se'][on_se] >= k):.2f} · 끈 것 {np.mean(A['gen_se'][~on_se] >= k):.2f}"
          f"  | RS: 양 {A['gen_rs'][on_rs].sum() / A['real_rs'][on_rs].sum():.2f} · 중앙값 {np.median(A['gen_rs'][on_rs]):5.0f} (진짜 {np.median(A['real_rs'][on_rs]):.0f})"
          f" · 켠 것 {np.mean(A['gen_rs'][on_rs] >= k):.2f} · 끈 것 {np.mean(A['gen_rs'][~on_rs] >= k):.2f}"
          f" · 긴 줄 {np.mean(A['gen_line'][on_rs] >= 256):.2f} (진짜 {np.mean(A['real_line'][on_rs] >= 256):.2f})  [{time.time() - t0:.0f}초]", flush=True)


print(f"run={run} step={ck['step']}  뺀 레이어 {len(pool.held_layers)} 장, 한 장에 맵 하나.  양 = 만든 칸의 합 / 진짜 칸의 합 (스위치를 켠 맵)")
ema = get_model("ema")
for g in (12.0, 16.0):
    run_one(ema, g, 50, f"EMA  guidance {g:g}  50 단계")
raw = get_model("model")
for g in (1.0, 3.0, 5.0, 8.0):
    run_one(raw, g, 50, f"학습용 가중치  guidance {g:g}")
for step in (10000, 20000):
    e = torch.load(cfg.ckpt_dir(run) / f"ema_step_{step:06d}.pt", map_location="cpu", weights_only=False)
    m = build_unet(e["model_cfg"]); m.load_state_dict(e["ema"]); m = m.to(device).eval()
    run_one(m, 2.0, 50, f"EMA step {step}  guidance 2")
