"""뺀 레이어 점검 — 학습에서 뺀 사람 GT 65 장의 부품 배치 · 스위치로 맵을 만들어 진짜 맵과 견준다 (PLAN_PRETRAIN_FINETUNE §6). 이 실험의 판정 도구다.

재는 것:
    ① Spatter 의 모양  — 조각 수 · 조각의 넓이 · 큰 조각에 든 몫 · 부품 위 · 부품 가까이 · 채움 (이 실험을 시작한 까닭이 "만든 Spatter 가 이상한 모양" 이다)
    ② 결함마다의 양    — 만든 결함 칸의 합 ÷ 진짜 맵의 결함 칸의 합 (1.00 = 진짜와 같다. `all_8_defects` 의 12-04 점검과 같은 값)
    ③ 끈 결함이 나오는 비율 · 켠 결함이 나오는 비율
    ④ 암기             — 가장 닮은 학습 맵과의 결함 겹침 (그 단계의 학습 맵과 견준다)

**맵을 만드는 법은 `all_8_defects` 의 12-13 점검 (`placement_check.py`) 과 같다** — 같은 65 장 · 같은 순서 · 같은 처음 잡음 (seed 1234) · EMA 사본 · 50 단계.
그래서 그 점검이 저장해 둔 `map_c8_s512` 의 맵 (`maps_held65.npz`) 을 기준 열로 놓으면 달라진 것은 모델뿐이다 (그 파일이 있으면 알아서 읽는다).

실행 (GPU 1대, 1 – 2분. CWD = DefSeg_AM 의 부모 폴더):
    python -m DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.sampling.held_check                        # 2 단계의 모델 (finetune_gt_s512)
    … --run-name scratch_gt_s512                 견줄 실행
    … --run-name pretrain_dscnn_all_s512         1 단계의 모델 (사람 GT 를 본 적이 없다 — IS · PS 는 0 이 정상)
    … --ckpt …/ema_step_005000.pt                중간의 EMA 사본
산출물: `figures/<run>/held_check/step_NNNNNN/{held_check.md, held_check.json, maps_held65.npz, spatter.png}`
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from .. import config_pretrain_finetune as cfg
from ..data.gt_pool import GtPool
from ..data.maps import MapBatcher, make_coords, to_targets
from ..data.stage_data import load_stage
from ..models.diffusion import Diffusion, decode, sample_maps
from .draw import load_model
from .sheet import build_refs, nearest_overlap

SP = cfg.GEN_ABBRS.index("SP") + 1
EIGHT = np.ones((3, 3), bool)
BIG = 100                            # "큰 조각" 의 넓이 (칸)
NEAR = 4                             # "부품 가까이" 의 거리 (칸)
BASELINE = cfg.HERE.parent / "all_8_defects" / "figures" / "map_c8_s512" / "code" / "placement_check_2026-12-13" / "maps_held65.npz"
BASELINE_NAME = "map_c8_s512 (all_8_defects)"
SHAPE_KEYS = (("share", "판에서의 몫 (%)", "{:.3f}"), ("comps", "조각 수", "{:.0f}"), ("area_med", "조각의 넓이 (칸)", "{:.1f}"), ("big", "큰 조각 (100 칸 이상) 에 든 몫", "{:.2f}"),
              ("on_part", "부품 위에 있는 몫", "{:.3f}"), ("near_part", "부품에서 4 칸 안에 있는 몫", "{:.2f}"), ("fill", "채움 (넓이 ÷ 감싸는 네모)", "{:.2f}"))


def spatter_layer(sp: np.ndarray, part: np.ndarray) -> dict | None:
    """한 장의 Spatter 의 모양. 4 칸에 못 미치면 None."""
    n = int(sp.sum())
    if n < cfg.MIN_SWITCH_CELLS:
        return None
    lab, k = ndi.label(sp, structure=EIGHT)
    area = np.bincount(lab.ravel())[1:]
    fills = [area[i] / ((sl[0].stop - sl[0].start) * (sl[1].stop - sl[1].start)) for i, sl in enumerate(ndi.find_objects(lab)) if area[i] >= 9]
    near = ndi.binary_dilation(part, structure=EIGHT, iterations=NEAR)
    return {"share": n / sp.size * 100, "comps": float(k), "area_med": float(np.median(area)), "big": float(area[area >= BIG].sum() / n),
            "on_part": float((sp & part).sum() / n), "near_part": float((sp & near).sum() / n), "fill": float(np.mean(fills)) if fills else float("nan")}


def spatter_summary(cls: np.ndarray, part: np.ndarray, on: np.ndarray) -> dict:
    """Spatter 스위치가 켜진 레이어에서 — 레이어마다의 값의 중앙값."""
    rows = [r for i in np.flatnonzero(on) if (r := spatter_layer(cls[i] == SP, part[i])) is not None]
    out = {"layers_on": int(on.sum()), "layers_drawn": len(rows)}
    for k, _, _ in SHAPE_KEYS:
        v = np.array([r[k] for r in rows], float)
        v = v[np.isfinite(v)]
        out[k] = float(np.median(v)) if len(v) else float("nan")
    return out


def amount_summary(cls: np.ndarray, real: np.ndarray, sw: np.ndarray) -> dict:
    """결함마다: 만든 칸의 합 ÷ 진짜 칸의 합, 켠 맵에서 나온 비율, 끈 맵에서 나온 비율."""
    out = {}
    for k, a in enumerate(cfg.GEN_ABBRS):
        made = (cls == k + 1).reshape(len(cls), -1).sum(1)
        true = (real == k + 1).reshape(len(real), -1).sum(1)
        on = sw[:, k].astype(bool)
        has = made >= cfg.MIN_SWITCH_CELLS
        out[a] = {"layers_on": int(on.sum()), "ratio": float(made.sum() / true.sum()) if true.sum() else float("nan"),
                  "on_hit": float(has[on].mean()) if on.any() else float("nan"), "off_hit": float(has[~on].mean()) if (~on).any() else float("nan")}
    return out


def spatter_sheet(columns: list[tuple[str, np.ndarray]], part: np.ndarray, real: np.ndarray, path: Path, n_rows: int = 6) -> None:
    """Spatter 만 그린 그림 — 줄 = 배치 (진짜 맵에 Spatter 가 많은 것부터 고르게 여섯), 칸 = 진짜 · 모델들. 부품 = 회색, Spatter = 자홍."""
    n = (real == SP).reshape(len(real), -1).sum(1)
    cand = np.flatnonzero(n >= cfg.MIN_SWITCH_CELLS)
    cand = cand[np.argsort(-n[cand])]
    rows = cand[np.linspace(0, len(cand) - 1, min(n_rows, len(cand))).round().astype(int)] if len(cand) else []
    S = part.shape[-1]
    cols = [("REAL (human GT)", real)] + columns
    sheet = Image.new("RGB", (len(cols) * (S + 6) + 6, len(rows) * (S + 6) + 30), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    for c, (name, _) in enumerate(cols):
        d.text((8 + c * (S + 6), 8), name, fill=(0, 0, 0))
    for r, i in enumerate(rows):
        for c, (_, m) in enumerate(cols):
            img = np.full((S, S, 3), cfg.COLORS["powder"], np.uint8)
            img[part[i]] = cfg.COLORS["part"]
            img[m[i] == SP] = cfg.COLORS["SP"]
            sheet.paste(Image.fromarray(img), (6 + c * (S + 6), 30 + r * (S + 6)))
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser(description="결함 맵 모델 (DSCNN 예측 → 사람 GT) — 뺀 65 레이어의 배치로 맵을 만들어 진짜와 견준다 (Spatter 의 모양 · 결함의 양)")
    ap.add_argument("--run-name", default=cfg.STAGE_DEFAULTS[cfg.STAGE_FINETUNE]["run_name"])
    ap.add_argument("--ckpt", default=None, help=f"기본 = checkpoints/{cfg.NAME}/<run>/last.pt 의 EMA 사본")
    ap.add_argument("--guidance", type=float, nargs="+", default=[2.0, 4.0])
    ap.add_argument("--seed", type=int, default=1234, help="처음 잡음 — 1234 가 all_8_defects 의 점검과 같은 값이다")
    ap.add_argument("--steps", type=int, default=cfg.SAMPLE_STEPS)
    ap.add_argument("--no-baseline", action="store_true", help=f"{BASELINE_NAME} 의 저장해 둔 맵을 기준 열로 놓지 않는다")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(args.ckpt) if args.ckpt else cfg.ckpt_dir(args.run_name) / "last.pt"
    if not ckpt.is_file():
        raise SystemExit(f"FATAL: {ckpt} 없음")
    model, info = load_model(ckpt, device, weights="ema")
    conf = info["config"]
    if info["model_cfg"]["size"] != cfg.MAP_SIZE:
        raise SystemExit(f"FATAL: 맵의 격자가 {info['model_cfg']['size']} 인 모델이다 (스모크용) — 점검은 {cfg.MAP_SIZE}² 의 모델에서만 한다")
    if conf.get("stage") == cfg.STAGE_FINETUNE and conf.get("holdout") != "f0":
        raise SystemExit(f"FATAL: 이 모델은 뺀 65 장까지 학습했다 (holdout={conf.get('holdout')!r}) — 그 배치에서 잰 값은 본 적 없는 배치의 값이 아니다")
    t0 = time.time()

    # ── 뺀 65 장 — 부품 배치 · 스위치 · 진짜 맵 (두 단계가 같은 것을 쓴다) ──
    held = GtPool(holdout="f0")
    coords = make_coords(cfg.MAP_SIZE, device)
    hf = torch.from_numpy(held.held_frac)
    N = len(hf)
    tg = [to_targets(hf[i:i + 8].to(device).float() / 255.0, coords) for i in range(0, N, 8)]
    real = torch.cat([t["cls"] for t in tg]).cpu().numpy()
    part = torch.cat([t["part"] for t in tg]).cpu().numpy()
    sw = torch.cat([t["sw"] for t in tg]).cpu().numpy()

    # ── 맵 만들기 ──
    diff = Diffusion(cfg.T_STEPS, device)
    maps = {}
    for g in args.guidance:
        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed)
        out = []
        for t in tg:
            m = decode(sample_maps(model, diff, t["cond"], t["sw"], steps=args.steps, guidance=g, generator=gen, amp=device.type == "cuda"))
            out.append(torch.where(t["valid_b"], m, torch.zeros_like(m)).cpu().numpy().astype(np.uint8))
        maps[f"g{g:g}_s{args.seed}"] = np.concatenate(out)
    t_draw = time.time() - t0

    # ── 암기 — 그 단계의 학습 맵과 ──
    data = load_stage(conf["stage"], holdout=conf.get("holdout", cfg.DEFAULT_HOLDOUT), dscnn_classes=conf.get("dscnn_classes"), builds=conf.get("builds"))
    refs = build_refs(MapBatcher(data.train, device, seed=0), data)
    near = {}
    for key, m in maps.items():
        v, _ = nearest_overlap(torch.from_numpy(m).to(device), refs["tdef"])
        ok = np.isfinite(v)
        near[key] = {"mean": float(v[ok].mean()) if ok.any() else float("nan"), "max": float(v[ok].max()) if ok.any() else float("nan"),
                     "copy_share": float((v[ok] >= cfg.NEAR_COPY_IOU).mean()) if ok.any() else float("nan")}

    # ── 기준 열 — all_8_defects 의 모델이 같은 배치 · 같은 잡음으로 만든 맵 ──
    base = {}
    if not args.no_baseline and BASELINE.is_file():
        z = np.load(BASELINE)
        if z["real"].shape == real.shape and np.array_equal(z["real"], real) and np.array_equal(z["part"], part):
            base = {k: z[k] for k in maps if k in z.files}
        else:
            print(f"[label-pretrain] 경고: {BASELINE} 의 뺀 레이어가 지금의 것과 다르다 — 기준 열을 놓지 않는다")

    sp_on = sw[:, SP - 1].astype(bool)
    res = {"run": args.run_name, "ckpt": str(ckpt), "step": int(info["step"]), "stage": conf.get("stage"), "init": conf.get("init"), "seed": args.seed, "steps": args.steps,
           "held_layers": int(N), "real": {"spatter": spatter_summary(real, part, sp_on)}, "made": {}, "baseline": {}, "baseline_name": BASELINE_NAME if base else None}
    for key, m in maps.items():
        res["made"][key] = {"spatter": spatter_summary(m, part, sp_on), "amount": amount_summary(m, real, sw), "nearest_train": near[key]}
    for key, m in base.items():
        res["baseline"][key] = {"spatter": spatter_summary(m, part, sp_on), "amount": amount_summary(m, real, sw)}

    out_dir = cfg.fig_dir(args.run_name) / "held_check" / f"step_{info['step']:06d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "held_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(out_dir / "maps_held65.npz", real=real, part=part, sw=sw, **maps)
    key4 = next((k for k in maps if k.startswith("g4_")), next(iter(maps)))
    spatter_sheet(([(f"{BASELINE_NAME}  {key4}", base[key4])] if key4 in base else []) + [(f"{args.run_name}  {k}", m) for k, m in maps.items()], part, real, out_dir / "spatter.png")

    # ── 표 (md) ──
    cols = [("진짜 맵", res["real"]["spatter"])] + [(f"{BASELINE_NAME} · {k}", v["spatter"]) for k, v in res["baseline"].items()] \
        + [(f"**{args.run_name}** · {k}", v["spatter"]) for k, v in res["made"].items()]
    L = [f"# 뺀 레이어 점검 — {args.run_name} (step {info['step']:,})", "",
         f"학습에서 뺀 사람 GT {N} 장의 부품 배치 · 스위치로 맵을 만들어 진짜 맵과 견준 것이다 (EMA 사본 · {args.steps} 단계 · 처음 잡음 seed {args.seed}).",
         f"단계: `{conf.get('stage')}`" + (f" · 출발 가중치: `{conf['init']['run_name']}` step {conf['init']['step']:,}" if conf.get("init") else " · 출발 가중치 없음 (무작위 초기값)") + ".",
         (f"기준 열 `{BASELINE_NAME}` 은 `all_8_defects` 의 12-13 점검이 같은 배치 · 같은 잡음으로 만들어 저장해 둔 맵이다 — 달라진 것은 모델뿐이다." if base else "기준 열 없음."), "",
         f"## Spatter 의 모양 (Spatter 스위치가 켜진 {int(sp_on.sum())} 장 — 레이어마다의 값의 중앙값)", "",
         "| | " + " | ".join(n for n, _ in cols) + " |", "|---|" + "---:|" * len(cols),
         "| Spatter 를 그린 장 | " + " | ".join(str(v["layers_drawn"]) for _, v in cols) + " |"]
    for k, name, fmt in SHAPE_KEYS:
        L.append(f"| {name} | " + " | ".join(fmt.format(v[k]) for _, v in cols) + " |")
    L += ["", "진짜 맵의 값에 가까울수록 좋다. 조각 = 8 방향으로 이어진 칸의 묶음, 채움 = 둥근 점은 높고 가지를 뻗은 덩어리는 낮다.", "",
          "## 결함마다의 양 (만든 결함 칸의 합 ÷ 진짜 맵의 결함 칸의 합 — 1.00 = 진짜와 같다)", "",
          "| | " + " | ".join(cfg.GEN_ABBRS) + " |", "|---|" + "---:|" * cfg.N_GEN]
    for label, grp in ((BASELINE_NAME, res["baseline"]), (f"**{args.run_name}**", res["made"])):
        for key, v in grp.items():
            L.append(f"| {label} · {key} | " + " | ".join(f"{v['amount'][a]['ratio']:.2f}" for a in cfg.GEN_ABBRS) + " |")
    L += ["", "## 끈 결함이 나오는 비율 (그 결함의 스위치를 끈 맵 가운데 4 칸 이상 나온 것)", "", "| | " + " | ".join(cfg.GEN_ABBRS) + " |", "|---|" + "---:|" * cfg.N_GEN]
    for label, grp in ((BASELINE_NAME, res["baseline"]), (f"**{args.run_name}**", res["made"])):
        for key, v in grp.items():
            L.append(f"| {label} · {key} | " + " | ".join(f"{v['amount'][a]['off_hit']:.2f}" for a in cfg.GEN_ABBRS) + " |")
    L += ["", "## 암기 (가장 닮은 학습 맵과의 결함 겹침 — 그 단계의 학습 맵 " + f"{len(data.layers):,} 장과)", "", "| | 평균 | 최대 | 베낀 비율 (0.8 이상) |", "|---|---:|---:|---:|"]
    for key, v in near.items():
        L.append(f"| {key} | {v['mean']:.2f} | {v['max']:.2f} | {v['copy_share']:.2f} |")
    L += ["", "그림 `spatter.png` — 줄 = 배치 (진짜 맵에 Spatter 가 많은 것부터 고르게 여섯), 칸 = 진짜 · 모델. 부품 = 회색, Spatter = 자홍 (다른 결함은 그리지 않았다).",
          "만든 맵은 `maps_held65.npz` (칸별 클래스 0 = 결함 없음 · k + 1 = " + " · ".join(cfg.GEN_ABBRS) + ")."]
    (out_dir / "held_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"[label-pretrain] 뺀 레이어 점검 → {out_dir}  (그리기 {t_draw:.0f}초 · 전체 {time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
