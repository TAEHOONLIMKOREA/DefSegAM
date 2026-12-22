"""결함 맵 생성 모델의 **두 단계 학습** (PLAN_PRETRAIN_FINETUNE §4). `experiments/generators/gen_label/all_8_defects/training/train_map.py` 를 복사해 단계를 나눴다.

    --stage pretrain   1 단계 — ORNL 빌드의 **DSCNN 예측 (pseudo label — 사람이 칠한 것이 아니다) 을 모든 층** 학습한다. 사람 GT 는 학습하지 않는다
    --stage finetune   2 단계 — **사람 GT** (기존 GT + HBNU) 를 추가로 학습한다. 출발 가중치 = 1 단계의 `last.pt` (`--init auto` — 기본). DSCNN 예측은 학습하지 않는다
    --stage finetune --init none    견줄 실행 — 2 단계와 같은 자료 · 설정으로 1 단계의 가중치 없이 처음부터 (run 이름의 기본이 `scratch_gt_s512` 로 바뀐다)

두 단계 모두 라벨 맵만 학습한다 (사진 · 생성 데이터는 읽지 않는다).

실행 (CWD = DefSeg_AM 의 부모 폴더, DefSeg_AM/venv) — 풀런은 compose 로 돌린다 (docker/README.md):
    python -m DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.training.train_map --stage pretrain --quick        # 스모크 (CPU 도 된다)
    python -m DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.training.train_map --stage finetune --quick        # 위의 스모크 모델에서 이어받는다
    torchrun --nproc_per_node=2 -m DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.training.train_map --stage pretrain   # GPU 2대
먼저 풀이 있어야 한다 (`data/dscnn_pool.py` · `data/gt_pool.py`).

같은 이름의 실행이 이미 있으면 (`last.pt`) **묻지 않고 덮어쓰지 않는다** — 멈춘다. `--resume` = 이어 돌린다, `--auto` = 없으면 처음부터 · 끊겼으면 이어서 · 끝났으면 건너뛴다
(compose 의 `all` 이 쓴다 — 같은 명령을 다시 주면 이어진다), 새로 학습하려면 `--run-name` 을 달리 준다 (`--quick` 은 덮어쓴다).

산출물:
    checkpoints/gen_label_dscnn_pretrain_gt_finetune/<run>/last.pt             이어 돌리기용 (학습용 가중치 · EMA 사본 · optimizer · step) — 2 단계의 출발 가중치도 1 단계의 이 파일이다
    checkpoints/gen_label_dscnn_pretrain_gt_finetune/<run>/ema_step_NNNNNN.pt  EMA 사본만 (--keep-every 마다, 지우지 않는다 — 2 단계가 1 단계에서 배운 것을 잊기 시작하면 그 앞의 것을 쓴다)
    experiments/generators/gen_label/dscnn_pretrain_gt_finetune/figures/<run>/samples/step_NNNNNN.png   표본 시트 (sampling/sheet.py)
    experiments/generators/gen_label/dscnn_pretrain_gt_finetune/figures/<run>/{run.json, curve.csv, samples.csv}

용어: step = 맵 한 묶음 (GPU 수 × batch) 을 보고 가중치를 한 번 고치는 것.
      EMA = 학습용 가중치와 따로 들고 가는 평균 사본. 맵을 그릴 때는 이 사본을 쓴다.
      pseudo label = 사람이 칠한 정답이 아니라 다른 모델 (여기서는 ORNL 의 DSCNN) 이 낸 예측을 정답처럼 쓰는 것.
      암기 = 새 맵을 만드는 대신 학습에서 본 맵을 그대로 내놓는 것. 표본 시트를 낼 때마다 "가장 닮은 학습 맵과의 겹침" 으로 잰다.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import torch

from ......common.training.dist_utils import init_distributed, is_main, unwrap
from ......common.utils.log import setup_logger
from .. import config_pretrain_finetune as cfg
from ..data.dscnn_pool import norm_builds, norm_classes
from ..data.maps import MapBatcher
from ..data.stage_data import load_stage
from ..models.diffusion import Diffusion, training_loss
from ..models.unet import build_unet, count_params
from ..sampling.sheet import build_preview, build_refs, write_preview

STAGE_KO = {cfg.STAGE_PRETRAIN: "1 단계 — DSCNN 예측 (pseudo label) 의 모든 층", cfg.STAGE_FINETUNE: "2 단계 — 사람 GT"}
KEYS_IN_CONFIG_MAX = 2000            # 학습 레이어의 key 목록을 기록에 그대로 적는 한도 (1 단계는 만 층을 넘어 해시만 적는다)


def parse_args():
    ap = argparse.ArgumentParser(description="결함 맵 생성 모델의 두 단계 학습 — DSCNN 예측 (pseudo label) 을 먼저, 사람 GT 를 추가로 (부품 배치 → 결함 여덟 종류의 맵)")
    ap.add_argument("--stage", choices=list(cfg.STAGES), required=True,
                    help="pretrain = 1 단계 (DSCNN 예측의 모든 층), finetune = 2 단계 (사람 GT — 1 단계의 가중치에서 이어받는다)")
    ap.add_argument("--run-name", default=None,
                    help=f"기본: pretrain → {cfg.STAGE_DEFAULTS[cfg.STAGE_PRETRAIN]['run_name']}, finetune → {cfg.STAGE_DEFAULTS[cfg.STAGE_FINETUNE]['run_name']}, "
                         f"finetune --init none → {cfg.SCRATCH_RUN_NAME}")
    ap.add_argument("--init", default=None,
                    help="출발 가중치: none = 무작위 초기값, auto = 1 단계의 기본 실행의 last.pt (끝난 것이어야 한다), <경로> = 그 ckpt (last.pt 나 ema_step_*.pt). "
                         "기본 — pretrain: none, finetune: auto")
    ap.add_argument("--holdout", choices=list(cfg.HOLDOUTS), default=cfg.DEFAULT_HOLDOUT,
                    help="(2 단계) 보지 않을 사람 GT. f0 = v9 의 fold 0 의 검증 몫 65 장을 뺀다 (기본), none = 아무것도 빼지 않는다 (배포용)")
    ap.add_argument("--builds", nargs="+", default=list(cfg.DSCNN_BUILDS_DEFAULT), choices=list(cfg.DSCNN_POOL_BUILDS),
                    help="(1 단계) 학습할 빌드. 기본은 B1 을 뺀 넷 (B1 은 이 저장소의 비교용 빌드다). 다섯 다: --builds B1 B2 B3 B4 B5")
    ap.add_argument("--dscnn-classes", nargs="*", default=[cfg.CLASS_ABBRS[c] for c in cfg.DSCNN_CLASSES_DEFAULT],
                    choices=[cfg.CLASS_ABBRS[c] for c in cfg.DSCNN_MAPPED],
                    help="(1 단계) DSCNN 예측에서 받아들일 결함 (나머지는 '결함 없음'). 기본은 대응되는 것 전부 — RS · RH · SE · SP · OM · DB")
    ap.add_argument("--steps", type=int, default=None, help="기본은 단계마다 config 의 STAGE_DEFAULTS")
    ap.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE, help="GPU 당")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=None)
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
    ap.add_argument("--sample-every", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=cfg.SAVE_EVERY)
    ap.add_argument("--keep-every", type=int, default=None)
    ap.add_argument("--sample-steps", type=int, default=cfg.SAMPLE_STEPS)
    ap.add_argument("--guidance", type=float, default=cfg.SAMPLE_CFG)
    ap.add_argument("--resume", action="store_true", help=f"checkpoints/{cfg.NAME}/<run>/last.pt 에서 이어 돌린다")
    ap.add_argument("--auto", action="store_true", help="last.pt 가 없으면 처음부터 · 있으면 이어서 · 이미 끝났으면 건너뛴다 (같은 명령을 다시 주면 이어지게 — compose 의 all 이 쓴다)")
    ap.add_argument("--quick", action="store_true", help="스모크 — 작은 모델 · 128² · 30 step. run-name 에 _quick 이 붙는다 (덮어쓴다)")
    args = ap.parse_args()

    d = cfg.STAGE_DEFAULTS[args.stage]
    if args.init is None:
        args.init = "auto" if args.stage == cfg.STAGE_FINETUNE else "none"
    if args.run_name is None:
        args.run_name = cfg.SCRATCH_RUN_NAME if (args.stage == cfg.STAGE_FINETUNE and args.init == "none") else d["run_name"]
    for k in ("steps", "lr", "warmup", "sample_every", "keep_every"):
        if getattr(args, k) is None:
            setattr(args, k, d[k])
    args.builds = list(norm_builds(args.builds))                    # 순서를 고정한다 (이어 돌릴 때 견준다)
    args.dscnn_classes = list(norm_classes(args.dscnn_classes))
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
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", cfg.FOLDER, "experiments/generators/gen_label/rules", "common",
                                f":(exclude){cfg.FOLDER}/figures"],       # 그림 · 점검 기록은 코드가 아니다
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def keys_hash(keys: list[str]) -> str:
    return hashlib.sha1("\n".join(keys).encode("utf-8")).hexdigest()


def resolve_init(args) -> Path | None:
    """--init 을 ckpt 의 경로로 (none 이면 None)."""
    if args.init == "none":
        return None
    if args.init != "auto":
        return Path(args.init)
    if args.stage != cfg.STAGE_FINETUNE:
        raise SystemExit("FATAL: --init auto 는 2 단계 (finetune) 에서만 쓴다 — 1 단계의 출발 가중치는 none 이거나 ckpt 의 경로다")
    pre = cfg.STAGE_DEFAULTS[cfg.STAGE_PRETRAIN]["run_name"] + ("_quick" if args.quick else "")
    return cfg.ckpt_dir(pre) / "last.pt"


def load_init(path: Path, model_cfg: dict, auto: bool) -> tuple[dict, dict, dict]:
    """출발 가중치를 읽는다 → (학습용 가중치, EMA 사본, 기록). EMA 사본만 든 ckpt (ema_step_*.pt) 면 둘 다 그 사본으로 채운다."""
    if not path.is_file():
        hint = " — 1 단계를 먼저 돌릴 것 (--stage pretrain. compose 의 pretrain phase)" if auto else ""
        raise SystemExit(f"FATAL: 출발 가중치 {path} 없음{hint}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["model_cfg"] != model_cfg:
        raise SystemExit(f"FATAL: 출발 가중치의 모델 구성이 다르다: {ck['model_cfg']} != {model_cfg}")
    conf = ck.get("config", {})
    if auto:
        if conf.get("stage") != cfg.STAGE_PRETRAIN:
            raise SystemExit(f"FATAL: {path} 는 1 단계의 ckpt 가 아니다 (stage={conf.get('stage')!r})")
        if int(ck["step"]) < int(conf.get("steps", 0)):
            raise SystemExit(f"FATAL: 1 단계가 끝나지 않았다 (step {ck['step']} / {conf.get('steps')}) — 1 단계를 이어 돌린 뒤에 (--stage pretrain --resume), "
                             f"또는 지금의 가중치에서 그대로 시작하려면 --init {path}")
    has_train = "model" in ck
    rec = {"path": str(path), "run_name": conf.get("run_name"), "stage": conf.get("stage"), "step": int(ck["step"]), "git": conf.get("git"),
           "weights": "train + EMA" if has_train else "EMA only (학습용 가중치도 EMA 사본에서)",
           "data": {"builds": conf.get("builds"), "dscnn_classes": conf.get("dscnn_classes"), "train_n": conf.get("train_n"), "holdout": conf.get("holdout")}}
    return (ck["model"] if has_train else ck["ema"]), ck["ema"], rec


def main():
    args = parse_args()
    rank, world, local_rank = init_distributed()
    log = setup_logger(rank=rank, name="label-pretrain")
    main_proc = is_main(rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpt_dir, fig_dir = cfg.ckpt_dir(args.run_name), cfg.fig_dir(args.run_name)
    last_path = ckpt_dir / "last.pt"

    # ── 같은 이름의 실행이 이미 있는가 (자료를 읽기 전에 본다) ───────────
    resume = args.resume
    if args.auto and last_path.is_file():
        done = int(torch.load(last_path, map_location="cpu", weights_only=False)["step"])
        if done >= args.steps:
            if main_proc:
                log.info(f"[{args.stage}] {args.run_name}: 이미 끝났다 (step {done} / {args.steps}, {last_path}) — 건너뛴다")
            return
        resume = True
    if last_path.is_file() and not resume and not args.quick:
        raise SystemExit(f"FATAL: {last_path} 가 이미 있다 — 덮어쓰지 않는다. 이어 돌리려면 --resume (또는 --auto), 새로 학습하려면 --run-name 을 달리 줄 것")
    if args.resume and not last_path.is_file():
        raise SystemExit(f"FATAL: --resume 인데 {last_path} 가 없다")

    model_cfg = dict(in_ch=cfg.MODEL_IN_CH, out_ch=cfg.N_MAP_CH, base=args.base_ch, mult=tuple(args.ch_mult), n_res=args.n_res,
                     attn_res=tuple(args.attn_res), heads=cfg.ATTN_HEADS, dropout=args.dropout, size=args.size, n_switch=cfg.N_GEN)
    # 출발 가중치 — 폴더를 만들고 자료를 읽기 전에 읽어 본다 (없거나 맞지 않으면 빈 run 폴더를 남기지 않고 멈춘다)
    init_path = None if resume else resolve_init(args)
    init_w = load_init(init_path, model_cfg, auto=args.init == "auto") if init_path is not None else None
    if main_proc:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (fig_dir / "samples").mkdir(parents=True, exist_ok=True)

    # ── 자료 ──────────────────────────────────────────────────────────────
    data = load_stage(args.stage, holdout=args.holdout, log=log if main_proc else None, quick=args.quick,
                      dscnn_classes=args.dscnn_classes, builds=args.builds)
    batcher = MapBatcher(data.train, device, seed=args.seed * 1000 + rank, size=args.size)
    train_keys = [m["key"] for m in data.layers]
    train_hash = keys_hash(train_keys)

    # ── 모델 ──────────────────────────────────────────────────────────────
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
    init_rec = None
    if resume:
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        if ck["model_cfg"] != model_cfg:
            raise SystemExit(f"FATAL: 이어 돌릴 ckpt 의 모델 구성이 다르다: {ck['model_cfg']} != {model_cfg}")
        for k, now in (("stage", args.stage), ("holdout", args.holdout), ("builds", args.builds), ("dscnn_classes", args.dscnn_classes)):
            if ck["config"].get(k) != now:
                raise SystemExit(f"FATAL: 이어 돌릴 ckpt 의 {k} ({ck['config'].get(k)}) 가 지금 ({now}) 과 다르다 — 새 run 이름으로 처음부터 돌릴 것")
        if ck["config"].get("train_keys_sha1") != train_hash:
            raise SystemExit("FATAL: 이어 돌릴 ckpt 의 학습 레이어가 지금과 다르다 (풀이 바뀌었다) — 새 run 이름으로 처음부터 돌릴 것")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        if ema is not None:
            ema.load_state_dict(ck["ema"])
        step = int(ck["step"])
        init_rec = ck["config"].get("init")                         # 처음 시작할 때의 출발 가중치 — 기록을 그대로 들고 간다
        if main_proc:
            log.info(f"이어 돌리기: step {step} 부터 ({last_path})")
    elif init_w is not None:                                        # 출발 가중치 — optimizer 와 step 은 새로 시작한다
        w_train, w_ema, init_rec = init_w
        model.load_state_dict(w_train)
        if ema is not None:
            ema.load_state_dict(w_ema)
        if main_proc:
            log.info(f"출발 가중치: {init_path}  (run {init_rec['run_name']} · {init_rec['stage']} · step {init_rec['step']} · {init_rec['weights']}) — optimizer 와 step 은 새로 시작한다")
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    net = unwrap(model)

    config = dict(vars(args), T=cfg.T_STEPS, world_size=world, effective_batch=world * args.batch_size, schema=cfg.SCHEMA_VERSION,
                  gen_classes=list(cfg.GEN_ABBRS), part_classes=[cfg.CLASS_ABBRS[c] for c in cfg.PART_CLASSES],
                  gap_rules={cfg.CLASS_ABBRS[c]: r for c, r in cfg.GAP_RULES.items()}, cell_frac=cfg.CELL_FRAC, cond_drop=cfg.COND_DROP, defect_loss_weight=cfg.DEFECT_LOSS_WEIGHT,
                  aug={"flip_lr": cfg.AUG_FLIP_LR, "flip_ud": cfg.AUG_FLIP_UD, "shift": cfg.AUG_SHIFT, "scale": list(cfg.AUG_SCALE)},
                  train_data="dscnn_pseudo_label" if args.stage == cfg.STAGE_PRETRAIN else "human_gt",
                  train_n=len(train_keys), train_keys_sha1=train_hash, train_keys=train_keys if len(train_keys) <= KEYS_IN_CONFIG_MAX else None,
                  init=init_rec, git=git_rev())

    preview, refs = None, None
    if main_proc:
        n_par = count_params(net)
        log.info(f"run={args.run_name}  [{STAGE_KO[args.stage]}]  device={device}  GPU {world}대 × batch {args.batch_size} = {world * args.batch_size}  "
                 f"맵 {args.size}²  모델 {n_par / 1e6:.1f} M (base {args.base_ch}, mult {tuple(args.ch_mult)})  amp={args.amp}  증강={args.augment}")
        log.info(f"그리는 클래스: {list(cfg.GEN_ABBRS)} (+ 부품 배치에서 오는 Powder · Printed)  학습 맵 {len(train_keys):,} 장")
        if args.stage == cfg.STAGE_PRETRAIN:
            st = data.info["train"]
            log.info("학습 자료 = DSCNN 예측 (pseudo label — 사람이 칠한 것이 아니다). 빌드: " + " · ".join(f"{b} {n:,} 층" for b, n in st["by_build"].items())
                     + f"  받는 결함: {' · '.join(args.dscnn_classes) or '없음'}  (IS · PS 는 DSCNN 예측에 없다 — 2 단계에서 처음 배운다)")
            log.info("그 결함이 있는 층: " + " · ".join(f"{a} {n:,}" for a, n in st["with"].items()) + "  |  판에서의 몫 (%): "
                     + " · ".join(f"{a} {s:g}" for a, s in st["cell_share_pct"].items() if s))
            log.info(f"사람 GT 는 학습하지 않는다 — 뺀 사람 GT {data.info['held_for_sheet']} 장은 표본 시트의 줄 (부품 배치 · 진짜 맵) 로만 쓴다")
        else:
            st = data.info["train"]
            log.info("학습 자료 = 사람 GT (한 풀에 섞어 무작위로 뽑는다): " + " · ".join(f"{name} {st['by_data'][n]} 장" for n, name in (("legacy", "기존 GT"), ("hbnu", "HBNU GT")))
                     + f"  뺀 것 {data.info['held']['layers']} 장 [holdout {args.holdout}]  — DSCNN 예측은 이 단계에서 학습하지 않는다")
            log.info("그 결함이 있는 학습 맵 (30 px 이상): " + " · ".join(f"{a} {n}" for a, n in st["with"].items()))
            if init_rec is None:
                log.info("출발 가중치 없음 — 무작위 초기값에서 시작한다 (1 단계를 거치지 않는 견줄 실행)")
        log.info(f"step {step} → {args.steps}  lr {args.lr:g} (warmup {args.warmup})  EMA {args.ema_decay}")
        refs = build_refs(batcher, data)
        preview = build_preview(data, device, size=args.size, seed=args.seed)
        log.info(f"표본 시트: {len(preview)} 줄 (앞의 {sum(1 for r in preview if not r['extra'])} 줄은 all_8_defects 의 시트와 같은 배치 · 같은 처음 잡음) → {fig_dir / 'samples'}")
        (fig_dir / "run.json").write_text(json.dumps(dict(config, params=n_par, data=data.info, model_cfg=model_cfg,
                                                          started=time.strftime("%Y-%m-%dT%H:%M:%S+09:00", time.gmtime(time.time() + 9 * 3600))),
                                                     indent=1, ensure_ascii=False), encoding="utf-8")
        if not (resume and (fig_dir / "curve.csv").is_file()):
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
        s = write_preview(ema, diff, preview, refs, path,
                          header=f"{args.run_name}  [{args.stage}]  step {step}  EMA  steps {args.sample_steps}  guidance {args.guidance}",
                          steps=args.sample_steps, guidance=args.guidance, seed=args.seed, amp=args.amp)
        log.info(f"표본 시트 {path.name} ({time.time() - t:.0f}초) — 가장 닮은 학습 맵과의 겹침: 평균 {s['near_mean']:.2f} · 최대 {s['near_max']:.2f} · "
                 f"베낀 비율 ({cfg.NEAR_COPY_IOU} 이상) {s['copy_share']:.2f}  켠 종류가 나온 비율 {s['on_hit']:.2f} · 끈 종류가 나온 비율 {s['off_hit']:.2f}")
        log.info("  종류마다 (켠 맵 → 그 가운데 나온 맵): " + " · ".join(f"{a} {v[0]} → {v[1]}" for a, v in s["by_class"].items()))
        with (fig_dir / "samples.csv").open("a", newline="") as fh:
            csv.writer(fh).writerow([step, s["maps"], f"{s['near_mean']:.4f}", f"{s['near_max']:.4f}", f"{s['copy_share']:.4f}",
                                     f"{s['on_hit']:.4f}", f"{s['off_hit']:.4f}"] + [f"{s['cells'][a]:.6f}" for a in cfg.GEN_ABBRS])

    # 2 단계의 시작점 — 1 단계의 모델이 사람 GT 의 배치에서 무엇을 그리는가 (학습 전의 시트. 뒤의 시트와 줄끼리 견준다)
    if main_proc and step == 0 and init_rec is not None:
        sample_sheet()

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
        log.info(f"끝: [{args.stage}] step {step}, {(time.time() - t0) / 60:.1f}분 — {last_path}")


if __name__ == "__main__":
    main()
