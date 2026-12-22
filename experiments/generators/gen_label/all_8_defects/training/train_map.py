"""결함 맵 생성 모델 (8 클래스판) 의 학습 (PLAN_LABELMAP_C8 §3). `experiments/generators/gen_label/only_se_rs/training/train_map.py` 를 복사해 결함 여덟 종류로 넓혔다.

실행 (CWD = DefSeg_AM 의 부모 폴더, DefSeg_AM/venv) — 풀런은 compose 로 돌린다 (docker/README.md):
    python -m DefSeg_AM.experiments.generators.gen_label.all_8_defects.training.train_map --quick                       # 스모크 (CPU 도 된다)
    torchrun --nproc_per_node=2 -m DefSeg_AM.experiments.generators.gen_label.all_8_defects.training.train_map          # GPU 2대

학습 자료는 라벨 맵뿐이다 (사진은 읽지 않는다) — 출처가 셋이고 **한 풀에 섞어** 학습한다 (단계를 나누지 않고, 묶음마다 풀 전체에서 무작위로 뽑는다):
    legacy · hbnu   사람 GT (기존 GT + HBNU) — 결함 여덟 종류
    dscnn           ORNL 빌드의 DSCNN 예측 가운데 SE 가 나온 층 (사람이 칠한 것이 아니다 — `data/dscnn_se.py`). `--sources legacy hbnu` 로 뺄 수 있다.
                    이 층에서 받아들일 결함은 `--dscnn-classes` 로 고른다 (기본: Spatter 를 뺀 RS · RH · SE · OM · DB)
먼저 라벨 풀이 있어야 한다 (`data/label_pool.py`).

산출물:
    checkpoints/gen_labelmap_c8/<run>/last.pt             이어 돌리기용 (학습용 가중치 · EMA 사본 · optimizer · step)
    checkpoints/gen_labelmap_c8/<run>/ema_step_NNNNNN.pt  EMA 사본만 (KEEP_EVERY 마다, 지우지 않는다 — 암기가 시작되면 그 앞의 것을 쓴다)
    experiments/generators/gen_label/all_8_defects/figures/<run>/samples/step_NNNNNN.png 표본 시트 (sampling/sheet.py)
    experiments/generators/gen_label/all_8_defects/figures/<run>/{run.json, curve.csv, samples.csv}

용어: step = 맵 한 묶음 (GPU 수 × batch) 을 보고 가중치를 한 번 고치는 것.
      EMA = 학습용 가중치와 따로 들고 가는 평균 사본. 맵을 그릴 때는 이 사본을 쓴다.
      암기 = 새 맵을 만드는 대신 학습에서 본 맵을 그대로 내놓는 것. 표본 시트를 낼 때마다 "가장 닮은 학습 맵과의 겹침" 으로 잰다.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import subprocess
import time
from pathlib import Path

import torch

from ......common.training.dist_utils import init_distributed, is_main, unwrap
from ......common.utils.log import setup_logger
from .. import config_labelmap_c8 as cfg
from ..data.label_pool import LabelPool, norm_dscnn_classes
from ..data.maps import MapBatcher
from ..models.diffusion import Diffusion, training_loss
from ..models.unet import build_unet, count_params
from ..sampling.sheet import build_preview, write_preview


def parse_args():
    ap = argparse.ArgumentParser(description="결함 맵 생성 모델 (8 클래스판) 학습 (부품 배치 → 결함 여덟 종류의 맵)")
    ap.add_argument("--run-name", default=cfg.RUN_NAME)
    ap.add_argument("--holdout", choices=list(cfg.HOLDOUTS), default=cfg.DEFAULT_HOLDOUT,
                    help="보지 않을 사람 GT. f0 = v9 의 fold 0 의 검증 몫 65 장을 뺀다 (기본), none = 아무것도 빼지 않는다 (배포용)")
    ap.add_argument("--sources", nargs="+", choices=list(cfg.DATA_NAMES), default=list(cfg.DATA_NAMES),
                    help="학습 자료의 출처 — 한 풀에 섞는다. 기본은 셋 다 (사람 GT 둘 + DSCNN 예측의 SE 층). 사람 GT 만: --sources legacy hbnu")
    ap.add_argument("--dscnn-classes", nargs="*", default=[cfg.CLASS_ABBRS[c] for c in cfg.DSCNN_CLASSES_DEFAULT],
                    choices=[cfg.CLASS_ABBRS[c] for c in cfg.DSCNN_MAPPED],
                    help="DSCNN 예측의 층에서 받아들일 결함 (나머지는 그 층에서 '결함 없음'). 기본은 Spatter 를 뺀 것 — DSCNN 의 Spatter 까지: --dscnn-classes RS RH SE SP OM DB, "
                         "gen_label/only_se_rs 처럼 RS · SE 만: --dscnn-classes RS SE")
    ap.add_argument("--steps", type=int, default=cfg.TOTAL_STEPS)
    ap.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE, help="GPU 당")
    ap.add_argument("--lr", type=float, default=cfg.LR)
    ap.add_argument("--warmup", type=int, default=cfg.WARMUP_STEPS)
    ap.add_argument("--ema-decay", type=float, default=cfg.EMA_DECAY)
    ap.add_argument("--size", type=int, default=cfg.MAP_SIZE, help="맵의 격자. 풀의 격자 (512) 를 나누는 값")
    ap.add_argument("--base-ch", type=int, default=cfg.BASE_CH)
    ap.add_argument("--ch-mult", type=int, nargs="+", default=list(cfg.CH_MULT))
    ap.add_argument("--n-res", type=int, default=cfg.N_RES_BLOCKS)
    ap.add_argument("--attn-res", type=int, nargs="+", default=list(cfg.ATTN_RESOLUTIONS))
    ap.add_argument("--dropout", type=float, default=cfg.DROPOUT)
    ap.add_argument("--no-amp", dest="amp", action="store_false", default=cfg.USE_AMP, help="bfloat16 autocast 를 끈다 (fp32)")
    ap.add_argument("--no-augment", dest="augment", action="store_false", default=True)
    ap.add_argument("--seed", type=int, default=cfg.SEED)
    ap.add_argument("--log-every", type=int, default=cfg.LOG_EVERY)
    ap.add_argument("--sample-every", type=int, default=cfg.SAMPLE_EVERY)
    ap.add_argument("--save-every", type=int, default=cfg.SAVE_EVERY)
    ap.add_argument("--keep-every", type=int, default=cfg.KEEP_EVERY)
    ap.add_argument("--sample-steps", type=int, default=cfg.SAMPLE_STEPS)
    ap.add_argument("--guidance", type=float, default=cfg.SAMPLE_CFG)
    ap.add_argument("--resume", action="store_true", help=f"checkpoints/{cfg.NAME}/<run>/last.pt 에서 이어 돌린다")
    ap.add_argument("--quick", action="store_true", help="스모크 — 작은 모델 · 128² · 30 step. run-name 에 _quick 이 붙는다")
    args = ap.parse_args()
    args.sources = [n for n in cfg.DATA_NAMES if n in set(args.sources)]      # 순서를 고정한다 (이어 돌릴 때 견준다)
    args.dscnn_classes = list(norm_dscnn_classes(args.dscnn_classes))
    if args.quick:
        args.run_name += "_quick"
        args.size, args.base_ch, args.ch_mult, args.n_res, args.attn_res = 128, 16, [1, 2, 2, 4], 1, [16]
        args.steps, args.batch_size, args.warmup = min(args.steps, 30), min(args.batch_size, 4), 5
        args.log_every, args.sample_every, args.save_every, args.keep_every = 5, 15, 15, 30
        args.sample_steps = 8
    return args


def git_rev() -> str:
    try:
        root = Path(__file__).resolve().parents[5]
        rev = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", f"experiments/generators/{cfg.NAME}", "common",
                                f":(exclude)experiments/generators/{cfg.NAME}/figures"],       # 그림 · 점검 기록은 코드가 아니다
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    args = parse_args()
    rank, world, local_rank = init_distributed()
    log = setup_logger(rank=rank, name="labelmap-c8")
    main_proc = is_main(rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpt_dir, fig_dir = cfg.ckpt_dir(args.run_name), cfg.fig_dir(args.run_name)
    if main_proc:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (fig_dir / "samples").mkdir(parents=True, exist_ok=True)

    # ── 자료 ──────────────────────────────────────────────────────────────
    pool = LabelPool(holdout=args.holdout, log=log if main_proc else None, limit=24 if args.quick else 0, sources=args.sources,
                     dscnn_classes=args.dscnn_classes)
    batcher = MapBatcher(pool.frac, device, seed=args.seed * 1000 + rank, size=args.size)

    # ── 모델 ──────────────────────────────────────────────────────────────
    model_cfg = dict(in_ch=cfg.MODEL_IN_CH, out_ch=cfg.N_MAP_CH, base=args.base_ch, mult=tuple(args.ch_mult), n_res=args.n_res,
                     attn_res=tuple(args.attn_res), heads=cfg.ATTN_HEADS, dropout=args.dropout, size=args.size, n_switch=cfg.N_GEN)
    model = build_unet(model_cfg).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval() if main_proc else None
    if ema is not None:
        for p in ema.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=cfg.WEIGHT_DECAY)
    diff = Diffusion(cfg.T_STEPS, device)

    step = 0
    last_path = ckpt_dir / "last.pt"
    if args.resume:
        if not last_path.is_file():
            raise SystemExit(f"FATAL: --resume 인데 {last_path} 가 없다")
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        if ck["model_cfg"] != model_cfg:
            raise SystemExit(f"FATAL: 이어 돌릴 ckpt 의 모델 구성이 다르다: {ck['model_cfg']} != {model_cfg}")
        if ck["config"].get("holdout") != args.holdout:
            raise SystemExit(f"FATAL: 이어 돌릴 ckpt 의 holdout ({ck['config'].get('holdout')}) 이 지금 ({args.holdout}) 과 다르다")
        if ck["config"].get("dscnn_classes") != args.dscnn_classes:
            raise SystemExit(f"FATAL: 이어 돌릴 ckpt 의 --dscnn-classes ({ck['config'].get('dscnn_classes')}) 가 지금 ({args.dscnn_classes}) 과 다르다")
        if ck["config"].get("train_keys") != [m["key"] for m in pool.layers]:
            raise SystemExit("FATAL: 이어 돌릴 ckpt 의 학습 레이어가 지금과 다르다 (출처 --sources 나 라벨 풀이 바뀌었다) — 새 run 이름으로 처음부터 돌릴 것")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if ema is not None:
            ema.load_state_dict(ck["ema"])
        step = int(ck["step"])
        if main_proc:
            log.info(f"이어 돌리기: step {step} 부터 ({last_path})")
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    net = unwrap(model)

    config = dict(vars(args), T=cfg.T_STEPS, world_size=world, effective_batch=world * args.batch_size, schema=cfg.SCHEMA_VERSION,
                  gen_classes=list(cfg.GEN_ABBRS), part_classes=[cfg.CLASS_ABBRS[c] for c in cfg.PART_CLASSES],
                  gap_rules={cfg.CLASS_ABBRS[c]: r for c, r in cfg.GAP_RULES.items()}, cell_frac=cfg.CELL_FRAC, cond_drop=cfg.COND_DROP, defect_loss_weight=cfg.DEFECT_LOSS_WEIGHT,
                  aug={"flip_lr": cfg.AUG_FLIP_LR, "flip_ud": cfg.AUG_FLIP_UD, "shift": cfg.AUG_SHIFT, "scale": list(cfg.AUG_SCALE)},
                  train_keys=[m["key"] for m in pool.layers], git=git_rev())

    preview, train_cls = None, None
    if main_proc:
        n_par = count_params(net)
        st = pool.stats()
        log.info(f"run={args.run_name}  device={device}  GPU {world}대 × batch {args.batch_size} = {world * args.batch_size}  "
                 f"맵 {args.size}²  모델 {n_par / 1e6:.1f} M (base {args.base_ch}, mult {tuple(args.ch_mult)})  amp={args.amp}  증강={args.augment}")
        by = st["train"]["by_data"]
        log.info(f"그리는 클래스: {list(cfg.GEN_ABBRS)} (+ 부품 배치에서 오는 Powder · Printed)  학습 맵 {st['train']['layers']} 장")
        log.info("그 결함이 있는 학습 맵 (30 px 이상): " + " · ".join(f"{a} {n}" for a, n in st["train"]["with"].items()))
        log.info("출처 (한 풀에 섞어 무작위로 뽑는다): " + " · ".join(
            f"{name} {by[n]} 장 ({by[n] / max(st['train']['layers'], 1):.0%})" for n, name in
            (("legacy", "기존 GT"), ("hbnu", "HBNU GT"), ("dscnn", "DSCNN 예측의 SE 층")) if by[n])
            + (f"  — DSCNN 층에서 받는 결함: {' · '.join(args.dscnn_classes) or '없음'}" if by["dscnn"] else ""))
        log.info(f"step {step} → {args.steps}  lr {args.lr:g} (warmup {args.warmup})  EMA {args.ema_decay}")
        train_cls = batcher.all_classes()
        preview = build_preview(pool, device, size=args.size, seed=args.seed)
        log.info(f"표본 시트: {len(preview)} 줄 → {fig_dir / 'samples'}")
        (fig_dir / "run.json").write_text(json.dumps(dict(config, params=n_par, pool=st, model_cfg=model_cfg,
                                                          started=time.strftime("%Y-%m-%dT%H:%M:%S+09:00", time.gmtime(time.time() + 9 * 3600))),
                                                     indent=1, ensure_ascii=False), encoding="utf-8")
        if not (args.resume and (fig_dir / "curve.csv").is_file()):
            with (fig_dir / "curve.csv").open("w", newline="") as fh:
                csv.writer(fh).writerow(["step", "loss", "v_err", "lr", "steps_per_s", "gpu_gb"])
            with (fig_dir / "samples.csv").open("w", newline="") as fh:
                csv.writer(fh).writerow(["step", "maps", "near_mean", "near_max", "copy_share", "on_hit", "off_hit"] + [f"cells_{a}" for a in cfg.GEN_ABBRS])

    def save(tag_keep: bool) -> None:
        state = {"model": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                 "model_cfg": model_cfg, "config": config}
        atomic_save(state, last_path)
        if tag_keep:
            atomic_save({"ema": ema.state_dict(), "step": step, "model_cfg": model_cfg, "config": config},
                        ckpt_dir / f"ema_step_{step:06d}.pt")

    def sample_sheet() -> None:
        t = time.time()
        path = fig_dir / "samples" / f"step_{step:06d}.png"
        s = write_preview(ema, diff, preview, pool, train_cls, path,
                          header=f"{args.run_name}  step {step}  EMA  steps {args.sample_steps}  guidance {args.guidance}",
                          steps=args.sample_steps, guidance=args.guidance, seed=args.seed, amp=args.amp)
        log.info(f"표본 시트 {path.name} ({time.time() - t:.0f}초) — 가장 닮은 학습 맵과의 겹침: 평균 {s['near_mean']:.2f} · 최대 {s['near_max']:.2f} · "
                 f"베낀 비율 ({cfg.NEAR_COPY_IOU} 이상) {s['copy_share']:.2f}  켠 종류가 나온 비율 {s['on_hit']:.2f} · 끈 종류가 나온 비율 {s['off_hit']:.2f}")
        log.info("  종류마다 (켠 맵 → 그 가운데 나온 맵): " + " · ".join(f"{a} {v[0]} → {v[1]}" for a, v in s["by_class"].items()))
        with (fig_dir / "samples.csv").open("a", newline="") as fh:
            csv.writer(fh).writerow([step, s["maps"], f"{s['near_mean']:.4f}", f"{s['near_max']:.4f}", f"{s['copy_share']:.4f}",
                                     f"{s['on_hit']:.4f}", f"{s['off_hit']:.4f}"] + [f"{s['cells'][a]:.6f}" for a in cfg.GEN_ABBRS])

    # ── 학습 ──────────────────────────────────────────────────────────────
    model.train()
    loss_sum, verr_sum, loss_n = 0.0, 0.0, 0
    t_log = time.time()
    t0, step0 = time.time(), step
    while step < args.steps:
        if device.type == "cuda" and step == step0 + 20:       # 처음 몇 step 의 cudnn 탐색이 쓰는 메모리를 빼고 잰다
            torch.cuda.reset_peak_memory_stats(device)
        batch = batcher.sample(args.batch_size, augment=args.augment)
        x0, cond, valid = batch["x0"], batch["cond"], batch["valid"]
        if device.type == "cuda":
            x0, cond = x0.contiguous(memory_format=torch.channels_last), cond.contiguous(memory_format=torch.channels_last)
        lr = args.lr * min(1.0, (step + 1) / max(args.warmup, 1))
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp and device.type == "cuda"):
            loss, per, _ = training_loss(model, diff, x0, cond, batch["sw"], valid)
        if not torch.isfinite(loss):
            raise RuntimeError(f"FATAL: step {step} 에서 손실이 유한하지 않다 ({loss.item()})")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP_NORM)
        opt.step()
        step += 1

        if main_proc:
            d = min(args.ema_decay, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), net.parameters()):
                    pe.mul_(d).add_(pm.detach(), alpha=1 - d)
            loss_sum += loss.item()
            verr_sum += float(per.float().mean())
            loss_n += 1

            if step % args.log_every == 0 or step == args.steps:
                dt = time.time() - t_log
                sps = loss_n / max(dt, 1e-6)
                eta = (args.steps - step) / max((step - step0) / max(time.time() - t0, 1e-6), 1e-9)
                mem = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
                log.info(f"step [{step:6d}/{args.steps}] loss={loss_sum / max(loss_n, 1):.4f}  (v 오차 {verr_sum / max(loss_n, 1):.4f})  "
                         f"lr={lr:.2e}  {sps:.2f} step/s  GPU {mem:.1f} GB  남은 시간 {eta / 60:.0f}분")
                with (fig_dir / "curve.csv").open("a", newline="") as fh:
                    csv.writer(fh).writerow([step, f"{loss_sum / max(loss_n, 1):.6f}", f"{verr_sum / max(loss_n, 1):.6f}", f"{lr:.3e}", f"{sps:.3f}", f"{mem:.2f}"])
                loss_sum, verr_sum, loss_n = 0.0, 0.0, 0
                t_log = time.time()
            if step % args.save_every == 0 or step == args.steps:
                save(tag_keep=(step % args.keep_every == 0 or step == args.steps))
            if step % args.sample_every == 0 or step == args.steps:
                sample_sheet()
                t_log = time.time()

    if main_proc:
        log.info(f"끝: step {step}, {(time.time() - t0) / 60:.1f}분 — {last_path}")


if __name__ == "__main__":
    main()
