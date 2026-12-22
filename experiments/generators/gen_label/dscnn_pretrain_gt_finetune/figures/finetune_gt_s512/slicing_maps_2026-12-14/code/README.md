# code — 이 그림을 만든 스크립트

`slicing_maps.py` — 12-13 의 슬라이싱 파이프라인 (`experiments/generators/figures/slicing_pipeline_c8_2026-12-13/generated.npz`) 에서 다섯 층과 스위치를 읽어,
같은 처음 잡음 (seed 42) · guidance 4 로 `map_c8_s512` · `finetune_gt_s512` · `pretrain_dscnn_all_s512` 의 맵을 그리고 나란히 놓는다 (GPU 한 대, 1분 안).
결과 (`sheet_slicing_maps.png` · `maps.npz` · `slicing_maps.{json,log}`) 는 위의 폴더에 쓴다. 읽는 법은 [run 폴더의 README](../../README.md) 의 "HBNU 슬라이싱 단면".
