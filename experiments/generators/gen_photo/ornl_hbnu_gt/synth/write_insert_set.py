"""그려 넣기 세트를 만든다 — 진짜 ORNL 사진에 소수 클래스의 결함만 그려 넣은 레이어들 (experiments/segmentation/v9_staged/PLAN_v9.md §3).

한 장 = ① 배경 레이어 (ORNL 빌드의 사진 두 장 + CAD 파트 자리) → ② 어디에 무엇을 넣을지 정한다 (`insert.plan_layer`)
       → ③ 그 자리와 둘레의 띠만 생성 모델이 다시 그린다 (`insert.draw_inserts`) → ④ 사진 · 라벨 · 내력을 쓴다.

`write_set.py` (레이어를 통째로 그리는 세트) 와 다른 점:
- 사진은 거의 전부 진짜다. 다시 그린 화소는 `touched/{id}.npz` 에 적는다. 그 밖은 원본과 값이 같다 (만들 때 확인한다).
- `annotations/{id}.npy` 에는 **넣은 것만** 적는다 (결함 자리 = 그 클래스, 빈 그리기의 안쪽 = 정상, 나머지 = 미레이블 -1).
  나머지 화소에 무엇을 적을지는 이 세트를 쓰는 쪽이 정한다 (v9 는 ORNL 이 배포한 DSCNN 예측으로 채운다 — `experiments/segmentation/v9_staged/data/dscnn_rest.py`).
  gen_photo/ornl_hbnu_gt 는 DSCNN 예측을 읽지 않는다.
- 배경 빌드에 생성 모델이 보지 않은 빌드 (B2) 를 쓸 수 있다 — 작은 자리만 그리기 때문이다. 빌드별 점검으로 확인한다.

실행 (CWD = DefSeg_AM 의 부모 폴더, DefSeg_AM/venv — compose 의 insert phase):
    python -m DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.synth.write_insert_set                      # ins_v1 — B2 – B5 의 배경 2,523 장 전부, 보이는 GPU 전부
    python -m DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.synth.write_insert_set --n-layers 400       # 앞의 400 장만 (빌드를 번갈아)
    python -m DefSeg_AM.experiments.generators.gen_photo.ornl_hbnu_gt.synth.write_insert_set --quick              # 스모크 — 8 장, 8 단계

- **같은 명령은 같은 세트를 만든다.** 레이어 i 의 배경 · 자리 · 잡음은 (seed, i) 로만 정해진다.
- 끊겼으면 같은 명령을 다시 준다 — 다 만든 장은 건너뛴다. 설정이 다르면 멈춘다 (`--overwrite` 로 지우고 다시 만든다).
  `--n-layers` 만 바꿔 다시 돌리면 없는 장만 더 만든다 (앞의 N 장은 장 수와 무관하게 같은 장이다).
- 결함의 모양은 생성 모델이 본 사람 GT 에서만 가져온다 (ckpt 에 적힌 holdout 을 그대로 쓴다).
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ......common.utils.log import setup_logger
from .. import config_photo_hbnu as cfg
from ..data.canvas_pool import CanvasPool
from ..data.gt_pool import GTPool
from ..sampling.fill import load_generator
from ..sampling.preview import cad_label
from .insert import BLANK, CTX_PX, INSERT_CLASSES, draw_inserts, plan_layer, plan_windows, to_annotation
from .label_map import Rules, ShapeBank
from .layer import frame_px
from .write_set import INDEX_HEADER, VALID_FOLDS, file_sha256, torch_seed

SET_NAME = "ins_v1"
SET_BUILDS = ("B2", "B3", "B4", "B5")      # B1 은 비교용으로 남긴다 (PLAN_v9 §3.2)
SET_SEED = 20261127
P_EMPTY = 0.30                             # 아무것도 넣지 않는 장의 비율
BLANK_FRAC = 0.20                          # 그리는 자리 가운데 빈 그리기의 비율
GROUP_PREFIX = "ins_"                      # index.csv 의 process_code = ins_<빌드>
LAYER_BATCH = 16                           # 한 번에 다루는 레이어 수 (GPU 당)
WINDOW_BATCH = 48                          # 한 번에 그리는 창 수 (guidance 때문에 모델에는 두 배가 들어간다)


def layer_specs(n_layers: int, builds: tuple[str, ...], canvas: CanvasPool, seed: int) -> list[dict]:
    """레이어 i → 배경. 빌드를 번갈아 쓰고 (다 쓴 빌드는 건너뛴다), 빌드 안에서는 seed 로 섞은 순서대로 한 번씩 쓴다."""
    perms = {b: np.random.default_rng([seed, 1000 + k]).permutation(canvas.n_layers[b]) for k, b in enumerate(builds)}
    used = {b: 0 for b in builds}
    total = sum(len(p) for p in perms.values())
    n = total if n_layers <= 0 else min(n_layers, total)
    specs, k = [], 0
    while len(specs) < n:
        b = builds[k % len(builds)]
        k += 1
        if used[b] >= len(perms[b]):
            continue
        row = int(perms[b][used[b]])
        used[b] += 1
        i = len(specs)
        specs.append({"index": i, "id": f"{i:07d}", "build": b, "row": row, "orig_layer": int(canvas.orig_layers[b][row])})
    return specs


def _done(root: Path, sid: str) -> bool:
    return (root / "meta" / f"{sid}.json").is_file()


def _save_layer(root: Path, spec: dict, i0: np.ndarray, i1: np.ndarray, ann: np.ndarray, touched: np.ndarray,
                items: list[dict], wins: list[dict], seed: int) -> None:
    sid = spec["id"]
    for v, img in ((0, i0), (1, i1)):
        tmp = root / "visible" / str(v) / f".{sid}.tmp.png"
        Image.fromarray(img).save(tmp)
        tmp.replace(root / "visible" / str(v) / f"{sid}.png")
    tmp = root / "annotations" / f".{sid}.tmp.npy"
    np.save(tmp, ann)
    tmp.replace(root / "annotations" / f"{sid}.npy")
    tmp = root / "touched" / f".{sid}.tmp.npz"
    np.savez_compressed(tmp, touched=np.packbits(touched), shape=np.array(touched.shape, dtype=np.int32))
    tmp.replace(root / "touched" / f"{sid}.npz")
    AB = cfg.CLASS_ABBRS
    defects = [{"cls": ("blank" if it["cls"] == BLANK else AB[it["cls"]]), "like": AB[it["kind"]], "y": int(it["y"]), "x": int(it["x"]),
                "h": int(it["mask"].shape[0]), "w": int(it["mask"].shape[1]), "px": int(it["mask"].sum()), "shape_from": it["shape_from"]}
               for it in items]
    meta = dict(spec, seed=int(seed), defects=defects,
                windows=[{"y": int(w["y"]), "x": int(w["x"]), "wave": int(w["wave"]), "members": [int(m) for m in w["members"]]} for w in wins],
                class_px=[int(v) for v in np.bincount(ann[ann >= 0].astype(np.int64), minlength=cfg.N_CLASSES)],
                touched_px=int(touched.sum()))
    tmp = root / "meta" / f".{sid}.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    tmp.replace(root / "meta" / f"{sid}.json")              # 이 파일이 "이 장은 끝났다" 는 표시다


def read_touched(root: Path, sid: str) -> np.ndarray:
    """다시 그린 화소의 마스크 (S, S) bool."""
    z = np.load(root / "touched" / f"{sid}.npz")
    h, w = (int(v) for v in z["shape"])
    return np.unpackbits(z["touched"])[:h * w].reshape(h, w).astype(bool)


def work(rank: int, n_workers: int, a: dict) -> None:
    """GPU 하나가 맡은 묶음을 만든다."""
    log = setup_logger(0, f"gen_photo_hbnu.insert.{rank}")
    tag = f"[gpu {rank}] " if n_workers > 1 else ""
    dev = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    root = Path(a["root"])
    model, diff, _ = load_generator(a["ckpt"], dev)
    gt = GTPool(holdout=a["holdout"], log=log if rank == 0 else None)
    builds = tuple(a["builds"])
    canvas = CanvasPool(builds, log=log if rank == 0 else None)
    if canvas.img_size != gt.img_size:
        raise SystemExit(f"FATAL: 배경 캐시의 크기 {canvas.img_size} 가 사람 GT 의 {gt.img_size} 와 다르다")
    rules = Rules(classes=tuple(a["classes"]), p_empty=a["p_empty"])
    bank = ShapeBank(gt, rules)
    S = canvas.img_size
    E = frame_px(S)
    specs = layer_specs(a["n_layers"], builds, canvas, a["seed"])
    B = a["layer_batch"]
    chunks = [specs[k:k + B] for k in range(0, len(specs), B)]
    mine = [c for k, c in enumerate(chunks) if k % n_workers == rank and not all(_done(root, s["id"]) for s in c)]
    n_mine = sum(len(c) for c in mine)
    log.info(f"{tag}맡은 묶음 {len(mine)} 개 ({n_mine} 장)")
    t0, n_made, n_win = time.time(), 0, 0
    for c in mine:
        jobs, cads = [], []
        for s in c:
            i0, i1, part = canvas.crop(s["build"], s["row"], 0, 0, S, S)
            rng = np.random.default_rng([a["seed"], s["index"]])
            lab_cad = cad_label(part)
            lab, items = plan_layer(part, rng, bank, rules, E, a["blank_frac"])
            wins = plan_windows(items, S)
            jobs.append({"i0": i0, "i1": i1, "lab": lab, "items": items, "wins": wins, "seed": torch_seed(a["seed"], s["index"])})
            cads.append(lab_cad)
        res = draw_inserts(model, diff, jobs, steps=a["steps"], guidance=a["guidance"], spacing=a["spacing"],
                           amp=a["amp"], batch=a["window_batch"])
        for s, j, lab_cad, (o0, o1, touched) in zip(c, jobs, cads, res):
            _save_layer(root, s, o0, o1, to_annotation(lab_cad, j["items"]), touched, j["items"], j["wins"], j["seed"])
        n_made += len(c)
        n_win += sum(len(j["wins"]) for j in jobs)
        el = time.time() - t0
        log.info(f"{tag}{n_made}/{n_mine} 장  창 {n_win} 개  ({el:.0f}초, 장당 {el / n_made:.1f}초, 창당 {el / max(n_win, 1):.2f}초, "
                 f"남은 시간 약 {el / n_made * (n_mine - n_made) / 60:.0f}분)")


def finalize(root: Path, a: dict, identity: dict, created: str, log) -> dict:
    """index.csv · classes.json · manifest.json — 모든 장이 있는지 확인한 뒤에 쓴다."""
    canvas = CanvasPool(tuple(a["builds"]))
    specs = layer_specs(a["n_layers"], tuple(a["builds"]), canvas, a["seed"])
    missing = [s["id"] for s in specs if not _done(root, s["id"])]
    if missing:
        raise SystemExit(f"FATAL: {len(missing)} 장이 없다 (예: {missing[:3]}) — 같은 명령을 다시 돌린다")
    S = canvas.img_size
    AB = cfg.CLASS_ABBRS
    names = [AB[c] for c in a["classes"]]
    layers, rows = [], []
    class_px = np.zeros(cfg.N_CLASSES, dtype=np.int64)
    touched_px = 0
    for s in specs:
        m = json.loads((root / "meta" / f"{s['id']}.json").read_text(encoding="utf-8"))
        if (m["build"], m["row"]) != (s["build"], s["row"]):
            raise SystemExit(f"FATAL: {s['id']} 의 내력이 지금 설정과 다르다 — 다른 설정으로 만든 장이 섞였다")
        for f in (root / "visible" / "0" / f"{s['id']}.png", root / "visible" / "1" / f"{s['id']}.png",
                  root / "annotations" / f"{s['id']}.npy", root / "touched" / f"{s['id']}.npz"):
            if not f.is_file():
                raise SystemExit(f"FATAL: {f} 없음")
        layers.append(m)
        class_px += np.array(m["class_px"], dtype=np.int64)
        touched_px += int(m["touched_px"])
        b = m["build"]
        rows.append(dict(
            id=m["id"], agency="ORNL+generated", mc_id="ConceptLaser_M2", pp_id=f"{GROUP_PREFIX}{b}",
            process_code=f"{GROUP_PREFIX}{b}", layer=m["index"], status="generated-insert",
            labeler=f"gen_photo_hbnu {identity['generator']['run_name']} (insert)", updated_at=created, width=S, height=S,
            unlabeled_px=int(S * S - sum(m["class_px"])), swap_sd=0, recoat_axis="horizontal", machine="ConceptLaser M2",
            material="Stainless Steel 316L", process_type="LPBF",
            orig_ann=f"real photo of {b} layer {m['orig_layer']} + inserted defects (labels: inserted pixels only)",
        ))
    with (root / "index.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=INDEX_HEADER)
        w.writeheader()
        w.writerows(rows)
    shutil.copy(cfg.GT_ROOT / "classes.json", root / "classes.json")
    n = len(layers)
    doc = dict(
        name=root.name, created=created, kind="insert",
        purpose="real ORNL photos with minority-class defects drawn in (small regions only); labels cover inserted pixels only",
        n_layers=n, valid_folds=VALID_FOLDS.get(a["holdout"], []), **identity,
        class_px={AB[c]: int(class_px[c]) for c in range(cfg.N_CLASSES)},
        class_px_per_layer={AB[c]: round(float(class_px[c]) / n, 1) for c in range(cfg.N_CLASSES)},
        layers_with={k: sum(1 for m in layers if any(d["cls"] == k for d in m["defects"])) for k in names},
        objects={k: sum(sum(1 for d in m["defects"] if d["cls"] == k) for m in layers) for k in names + ["blank"]},
        layers_without_defect=sum(1 for m in layers if not m["defects"]),
        layers_per_build={b: sum(1 for m in layers if m["build"] == b) for b in a["builds"]},
        windows=sum(len(m["windows"]) for m in layers),
        touched_px=int(touched_px), touched_frac=float(touched_px) / (n * S * S),
        layers=layers,
    )
    (root / "manifest.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    log.info(f"세트 {root.name}: {n} 장 — 결함이 든 장 {doc['layers_with']}, 아무것도 넣지 않은 장 {doc['layers_without_defect']}")
    log.info(f"  넣은 객체 {doc['objects']}   그린 창 {doc['windows']} 개   다시 그린 화소 {100 * doc['touched_frac']:.3f}%")
    log.info(f"  라벨이 적힌 화소 (넣은 것만) {doc['class_px']}")
    return doc


def main():
    ap = argparse.ArgumentParser(description="gen_photo_hbnu — 그려 넣기 세트 (진짜 사진 + 그려 넣은 결함)")
    ap.add_argument("--name", default=None, help=f"세트 이름 (기본 {SET_NAME}) — cache/gen_photo_hbnu/sets/<이름>/")
    ap.add_argument("--n-layers", type=int, default=0, help="만들 장 수 (0 = 배경 레이어 전부)")
    ap.add_argument("--builds", nargs="+", default=list(SET_BUILDS), help="배경으로 쓸 빌드")
    ap.add_argument("--classes", nargs="+", default=[cfg.CLASS_ABBRS[c] for c in INSERT_CLASSES], help="넣을 결함 (RH SE DB 가운데)")
    ap.add_argument("--p-empty", type=float, default=P_EMPTY, help="아무것도 넣지 않는 장의 비율")
    ap.add_argument("--blank-frac", type=float, default=BLANK_FRAC, help="그리는 자리 가운데 빈 그리기의 비율")
    ap.add_argument("--run-name", default=cfg.RUN_NAME, help="생성 모델의 run")
    ap.add_argument("--ckpt", type=Path, default=None, help="기본: checkpoints/gen_photo_hbnu/<run>/last.pt (EMA 사본으로 그린다)")
    ap.add_argument("--seed", type=int, default=SET_SEED)
    ap.add_argument("--steps", type=int, default=cfg.SAMPLE_STEPS)
    ap.add_argument("--spacing", default=cfg.SET_SPACING, choices=("uniform", "quad"))
    ap.add_argument("--guidance", type=float, default=cfg.SAMPLE_CFG)
    ap.add_argument("--layer-batch", type=int, default=LAYER_BATCH)
    ap.add_argument("--window-batch", type=int, default=WINDOW_BATCH)
    ap.add_argument("--gpus", type=int, default=0, help="쓸 GPU 수 (0 = 보이는 것 전부)")
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=cfg.USE_AMP)
    ap.add_argument("--quick", action="store_true", help="스모크 — 8 장, 8 단계, 이름에 _quick")
    ap.add_argument("--overwrite", action="store_true", help="같은 이름의 세트를 지우고 다시 만든다")
    args = ap.parse_args()
    log = setup_logger(0, "gen_photo_hbnu.insert")

    name = args.name or (SET_NAME + ("_quick" if args.quick else ""))
    if args.quick:
        args.n_layers, args.steps = (8 if args.n_layers <= 0 else min(args.n_layers, 8)), min(args.steps, 8)
    root = cfg.set_dir(name)
    ckpt = args.ckpt or (cfg.ckpt_dir(args.run_name) / "last.pt")
    if not ckpt.is_file():
        raise SystemExit(f"FATAL: {ckpt} 없음 — 생성 모델을 먼저 학습한다 (compose 의 train phase)")
    ok_names = [cfg.CLASS_ABBRS[c] for c in INSERT_CLASSES]
    bad = [c for c in args.classes if c not in ok_names]
    if bad:
        raise SystemExit(f"FATAL: 넣을 수 있는 결함은 {ok_names} 다: {bad}")
    classes = [cfg.CLASS_ABBRS.index(c) for c in args.classes]

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    gc, gen_step = ck["config"], int(ck["step"])
    del ck
    holdout = gc["holdout"]
    S = cfg.IMG_SIZE
    rules = Rules(classes=tuple(classes), p_empty=float(args.p_empty))
    identity = dict(
        generator=dict(run_name=gc["run_name"], ckpt=str(ckpt.relative_to(cfg.CHECKPOINT_DIR.parent)) if ckpt.is_relative_to(cfg.CHECKPOINT_DIR.parent) else str(ckpt),
                       step=gen_step, sha256=file_sha256(ckpt), weights="ema",
                       train_builds=list(gc["train_builds"]), normal_builds=list(gc["normal_builds"])),
        gt_holdout=holdout, seed=int(args.seed), builds=list(args.builds), classes=list(args.classes),
        builds_not_seen_by_generator=[b for b in args.builds if b not in gc["train_builds"]],
        rules=rules.to_dict(), blank_frac=float(args.blank_frac),
        sampler=dict(steps=int(args.steps), spacing=args.spacing, guidance=float(args.guidance), amp=bool(args.amp),
                     win=cfg.WIN, ring_px=cfg.RING_PX, ctx_px=CTX_PX, edge_px=frame_px(S)),
        img_size=S, quick=bool(args.quick),          # 장 수는 넣지 않는다 — 같은 설정으로 장 수만 늘려 이어 만들 수 있게
    )
    identity = json.loads(json.dumps(identity))               # 파일에 썼다 읽은 것과 같은 꼴로 (tuple → list)

    if root.exists() and args.overwrite:
        if not ((root / "set_config.json").is_file() or (root / "manifest.json").is_file()):
            raise SystemExit(f"FATAL: {root} 는 세트 폴더로 보이지 않는다 — 지우지 않는다")
        log.info(f"--overwrite: {root} 를 지운다")
        shutil.rmtree(root)
    conf = root / "set_config.json"
    if conf.is_file():
        old = json.loads(conf.read_text(encoding="utf-8"))
        if old["identity"] != identity:
            diff_keys = [k for k in identity if old["identity"].get(k) != identity[k]]
            raise SystemExit(f"FATAL: {root} 는 다른 설정으로 만든 세트다 (다른 항목: {diff_keys}) — 이름을 바꾸거나 --overwrite")
        created = old["created"]
    else:
        if root.exists() and any(root.iterdir()):
            raise SystemExit(f"FATAL: {root} 가 이미 있는데 set_config.json 이 없다 — 이 스크립트가 만든 폴더가 아니다")
        created = time.strftime("%Y-%m-%dT%H:%M:%S+09:00", time.gmtime(time.time() + 9 * 3600))
        for sub in ("visible/0", "visible/1", "annotations", "touched", "meta"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        conf.write_text(json.dumps({"created": created, "identity": identity}, indent=1, ensure_ascii=False), encoding="utf-8")

    n_gpu = torch.cuda.device_count()
    n_workers = max(1, min(n_gpu, args.gpus) if args.gpus > 0 else n_gpu)
    a = dict(root=str(root), ckpt=str(ckpt), holdout=holdout, builds=list(args.builds), classes=classes, n_layers=int(args.n_layers),
             seed=int(args.seed), layer_batch=int(args.layer_batch), window_batch=int(args.window_batch), steps=int(args.steps),
             guidance=float(args.guidance), spacing=args.spacing, amp=bool(args.amp), p_empty=float(args.p_empty),
             blank_frac=float(args.blank_frac))
    log.info(f"그려 넣기 세트 {name}: 배경 {', '.join(args.builds)} ({'전부' if args.n_layers <= 0 else str(args.n_layers) + ' 장'}), "
             f"결함 {args.classes}, 넣지 않는 장 {args.p_empty:.0%}, 빈 그리기 {args.blank_frac:.0%}, seed {args.seed}")
    log.info(f"  생성 모델 {identity['generator']['ckpt']} (holdout={holdout}) — {args.steps} 단계 ({args.spacing}), guidance {args.guidance}, "
             f"창 {cfg.WIN} · 띠 {cfg.RING_PX} px, GPU {n_gpu} 대 가운데 {n_workers} 대")
    if identity["builds_not_seen_by_generator"]:
        log.info(f"  생성 모델이 보지 않은 빌드: {identity['builds_not_seen_by_generator']} — 작은 자리만 그리므로 쓴다 (빌드별 점검으로 확인한다)")
    if n_gpu == 0:
        log.info("  주의: GPU 가 없다 — CPU 로 그린다 (아주 느리다)")
    t0 = time.time()
    if n_workers == 1:
        work(0, 1, a)
    else:
        ctx = torch.multiprocessing.get_context("spawn")
        procs = [ctx.Process(target=work, args=(r, n_workers, a)) for r in range(n_workers)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        if any(p.exitcode != 0 for p in procs):
            raise SystemExit(f"FATAL: 작업 프로세스가 실패했다 (exit code {[p.exitcode for p in procs]}) — 같은 명령을 다시 돌리면 남은 장부터 만든다")
    finalize(root, a, identity, created, log)
    log.info(f"끝 — {root}  ({(time.time() - t0) / 60:.1f}분)")


if __name__ == "__main__":
    main()
