#!/bin/bash
# 손실 후보의 짧은 시험 (풀런이 아니다): 1036² · 배치 4 · GPU 한 대 · 1,000 step · 얼린 백본 · 같은 seed · 같은 데이터 순서 (기존 GT + HBNU, fold 0).
# 풀런 (GPU 4대 × 4 장 × 10,000 step) 의 1/40 분량이다 — 손실이 실제 크기에서 도는지와, 칠하는 양 · 재현율이 어느 쪽으로 움직이는지만 본다.
# 넷: 기준선의 가중 CE (상한 10) / + Lovász / + Tversky (FP 0.3 · FN 0.7) / 가중치 상한 3.  끝나면 넷을 recall 쪽 채점 (τ 곡선) 까지 한다.
cd /home/taehoon && export PYTHONPATH=$PWD
L=DefSeg_AM/logs/sj_V2
COMMON="--data joint --fold f0 --total-steps 1000 --eval-every 250 --warmup-steps 100 --ema-decay 0.99 --log-every 25"
run() { # GPU, 이름, 나머지 인자
  CUDA_VISIBLE_DEVICES=$1 DefSeg_AM/venv/bin/python -B -m torch.distributed.run --nproc_per_node=1 --standalone \
    -m DefSeg_AM.experiments.segmentation.sj_V2_imbalance.training.train $COMMON --variant "$2" "${@:3}" > $L/$2_2026-12-19.log 2>&1
  echo "$2 train exit $? $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$1 DefSeg_AM/venv/bin/python -B -m DefSeg_AM.experiments.segmentation.sj_V2_imbalance.inference.recall_report \
    --run-name vitb14_reg_dpt_dual_sz1036_10cls_sjV2-$2-s42 --fold f0 --taus -1 -0.5 0 0.5 1 > $L/$2_recall_2026-12-19.log 2>&1
  echo "$2 recall exit $? $(date +%H:%M:%S)"
}
( run 3 pilot1k-ce-w10 --loss ce;  run 3 pilot1k-lov --loss ce+lovasz ) &
( run 2 pilot1k-tv0.7 --loss ce+tversky;  run 2 pilot1k-w3 --loss ce --weight-clip 3 ) &
wait
echo "all done $(date +%H:%M:%S)"
