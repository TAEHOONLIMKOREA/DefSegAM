# syntax=docker/dockerfile:1.6
#
# DefSeg-AM sj_V3 — 기준선 J 에서 백본 (ViT-L) 또는 fold (공정 보정) 하나를 바꾼 것. v6 · v7 · v9 의 코드를 불러 쓴다 (4-GPU DDP).
# 호스트의 DefSeg_AM/venv 를 bind mount 하여 사용 (이미지에 pip install 안 함).
#
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HDF5_USE_FILE_LOCKING=FALSE \
    OMP_NUM_THREADS=8

# 최소 system dependency — python3 (venv 의 interpreter 호출용)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# 소스 코드 · host venv 는 bind mount 로 들어온다. 이미지에는 COPY 안 함.

CMD ["/workspace/DefSeg_AM/venv/bin/python", "-c", "import torch; print(torch.__version__)"]
