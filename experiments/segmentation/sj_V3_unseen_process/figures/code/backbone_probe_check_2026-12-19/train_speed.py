"""후보 B (얼린 ViT-L/14) 의 학습 속도 — 정식 실행의 시간을 어림하려는 짧은 재기 (2026-12-19, 학습이 아니다).

기준선 J 와 같은 모델 (`DefSegModel` — 얼린 백본 + DPT decoder) 을 백본만 바꿔 만들고, 무작위 입력 (4 장 × 1036² × 두 사진) 으로
decoder 의 학습 step (순전파 · 역전파 · AdamW) 을 몇 번 돌려 step 당 시간과 GPU 메모리를 잰다. 데이터도 가중치 저장도 없다.
ViT-L 은 block 이 24 개라 꺼내는 층을 (5, 11, 17, 23) 으로 준다 (ViT-B 의 (2, 5, 8, 11) 과 같은 간격).

    cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B \
      DefSeg_AM/experiments/segmentation/sj_V3_unseen_process/figures/code/backbone_probe_check_2026-12-19/train_speed.py

내는 것 (이 폴더): train_speed.json
"""
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from DefSeg_AM.common.models.model import DefSegModel
from DefSeg_AM.experiments.segmentation.v6_diva import config_v6 as v6cfg

HERE = Path(__file__).resolve().parent
CASES = [("ViT-B/14 + register (지금의 백본)", "dinov2_vitb14_reg", (2, 5, 8, 11)), ("ViT-L/14", "dinov2_vitl14", (5, 11, 17, 23))]
BATCH, S, WARM, STEPS = 4, v6cfg.IMG_SIZE, 3, 12


def main():
    dev = torch.device("cuda")
    out = {"batch": BATCH, "img_size": S, "steps": STEPS, "cases": []}
    for name, bb, layers in CASES:
        torch.manual_seed(0)
        model = DefSegModel(backbone_name=bb, n_classes=v6cfg.N_CLASSES_V6, intermediate_layers=layers).to(dev)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-4)
        a = torch.randn(BATCH, 3, S, S, device=dev)
        b = torch.randn(BATCH, 3, S, S, device=dev)
        y = torch.randint(0, v6cfg.N_CLASSES_V6, (BATCH, S, S), device=dev)
        model.train()
        model.backbone.eval()
        torch.cuda.reset_peak_memory_stats(dev)
        for i in range(WARM + STEPS):
            if i == WARM:
                torch.cuda.synchronize(dev)
                t0 = time.time()
            z = model(a, b)
            if z.shape[-2:] != y.shape[-2:]:
                z = F.interpolate(z, size=y.shape[-2:], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(z.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        torch.cuda.synchronize(dev)
        dt = (time.time() - t0) / STEPS
        row = {"name": name, "backbone": bb, "intermediate_layers": list(layers), "sec_per_step": dt, "steps_per_sec": 1 / dt,
               "peak_gb": torch.cuda.max_memory_allocated(dev) / 2 ** 30, "trainable_params_m": sum(p.numel() for p in params) / 1e6,
               "backbone_params_m": sum(p.numel() for p in model.backbone.parameters()) / 1e6}
        out["cases"].append(row)
        print(f"{name:36s} {dt:.3f} s/step ({1 / dt:.2f} step/s) · 최대 {row['peak_gb']:.1f} GB · 학습하는 가중치 {row['trainable_params_m']:.2f} M · 백본 {row['backbone_params_m']:.0f} M", flush=True)
        del model, opt, a, b, y, z, loss
        torch.cuda.empty_cache()
    r = out["cases"][1]["sec_per_step"] / out["cases"][0]["sec_per_step"]
    out["ratio_L_over_B"] = r
    print(f"ViT-L / ViT-B = {r:.2f} 배 (GPU 한 대 · 4 장의 step 시간)")
    (HERE / "train_speed.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
