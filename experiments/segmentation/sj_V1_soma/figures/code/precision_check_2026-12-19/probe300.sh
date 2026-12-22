#!/bin/bash
# 1036² · 배치 4 · GPU 한 대 · 300 step 짜리 짧은 시험 셋 (같은 seed · 같은 데이터 순서): 얼린 백본 / SoMA fp32 / SoMA bf16
cd /home/taehoon && export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=3
L=DefSeg_AM/logs/sj_V1
COMMON="--data joint --fold f0 --total-steps 300 --eval-every 100 --warmup-steps 30 --ema-decay 0.97 --log-every 10"
run() { # 이름, 나머지 인자
  DefSeg_AM/venv/bin/python -B -m torch.distributed.run --nproc_per_node=1 --standalone -m DefSeg_AM.experiments.segmentation.sj_V1_soma.training.train $COMMON --variant "$1" "${@:2}" > $L/probe300_$1_2026-12-19.log 2>&1
  echo "$1 exit $? $(date +%H:%M:%S)"
}
run probe300-soma-bf16 --backbone-precision bf16
run probe300-frozen --no-soma
run probe300-soma-fp32 --backbone-precision fp32
