"""밤사이 실행 (2026-12-19) 의 run 폴더마다 README.md 를 쓰고, figures/README.md 의 실행 표를 다시 만든다 — 채점 파일만 읽는다 (학습 · 추론 없음).

  cd /home/taehoon && DefSeg_AM/venv/bin/python -B DefSeg_AM/experiments/segmentation/sj_V2_imbalance/figures/code/overnight_check_2026-12-19/write_run_readmes.py

읽는 것: sj_discussion_page/launch_plan.json, run 마다 v6/cv/f0/{run.json, result.json, val-f0-*_{native,resized}_last/metrics.json}, figures/recall_report/<run>__f0/recall_report.json.
쓰는 것: figures/<run>/README.md (끝난 실행만), figures/README.md 의 `<!-- runs:begin -->` … `<!-- runs:end -->` 사이,
        sj_V2_imbalance/README.md · sj_V1_soma/README.md · sj_V1_soma/figures/README.md 의 `<!-- overnight-key:begin -->` … `<!-- overnight-key:end -->` 사이 (핵심 표 — breakdown.json 이 있어야 한다: soma_breakdown.py 를 먼저 돌린다).
값은 채점 파일에서 옮겨 적은 것이다 — 정본은 metrics.json · recall_report.json.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1]
SEG = FIG.parents[1]
PLAN = SEG / "sj_discussion_page" / "launch_plan.json"
PREFIX = "vitb14_reg_dpt_dual_sz1036_10cls_sjV2-"
DEFECTS = ["IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
DATA = {"hbnu": "HBNU 43 장", "legacy": "기존 GT 22 장"}
BEGIN, END = "<!-- runs:begin -->", "<!-- runs:end -->"


def load(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


KEY_BEGIN, KEY_END = "<!-- overnight-key:begin -->", "<!-- overnight-key:end -->"
KEY_FILES = [SEG / "sj_V2_imbalance" / "README.md", SEG / "sj_V1_soma" / "README.md", SEG / "sj_V1_soma" / "figures" / "README.md"]
BREAK_KEY = {"control": "ctl42", "control_s43": "ctl43", "loss": "tv42", "loss_s43": "tv43", "loss2": "lov42", "soma": "soma", "soma+loss": "somatv"}
ORDER = ["control", "control_s43", "loss", "loss_s43", "loss2", "soma", "soma+loss"]


def key_table(info: dict) -> str:
    """일곱 실행의 핵심 표 (markdown) — breakdown.json (soma_breakdown.py) · 재현율 보고서 · result.json 에서."""
    bd = load(HERE / "breakdown.json") or {}
    L = ["| 실행 | 꼬리표 | HBNU 43 — 결함 mIoU | HBNU 43 — IS · PS 를 합쳐 센 값 | 기존 GT 22 — 결함 mIoU | 기존 GT 22 — 1036² | 재현율 (HBNU · 기존 GT) | 헛짚은 객체 / 장 (HBNU · 기존 GT) | 학습 시간 |",
         "|---|---|---|---|---|---|---|---|---|"]
    xs = sorted(info.values(), key=lambda x: ORDER.index(x["plan"]["role"]))
    for x in xs:
        r = x["plan"]
        tag = f"`{r['variant']}` s{r['seed']}"
        k = BREAK_KEY[r["role"]]
        if not x["done"] or k not in bd.get("hbnu", {}):
            L.append(f"| {r['label']} | {tag} | (끝나지 않았다) | | | | | | |")
            continue
        t = {d: x["rr"]["data"][d]["taus"]["0"]["mean"] for d in DATA}
        wm = x["result"].get("wall_minutes") or 0
        L.append(f"| {r['label']} | {tag} | {bd['hbnu'][k]['defect_miou']:.3f} | {bd['hbnu'][k]['merged_miou']:.3f} | {bd['legacy'][k]['defect_miou']:.3f} | "
                 f"{x['res']['legacy']['defect_miou']:.3f} | {t['hbnu']['recall']:.2f} · {t['legacy']['recall']:.2f} | "
                 f"{t['hbnu']['false_alarm_obj20_per_layer']:.0f} · {t['legacy']['false_alarm_obj20_per_layer']:.0f} | {int(wm // 60)}시간 {int(wm % 60):02d}분 |")
    L += ["", "원본 해상도 · 본 적 없는 레이어 · fold 0 · τ = 0 · `last.pt` (EMA). **동시 방식 (GPU 한 대 × 4 장) 의 값이라 기준선 J (0.218 · 0.471) 와 바로 견줄 수 없다 — 대조군의 두 줄과 견준다** "
          "(두 줄 사이의 차이가 seed 의 흔들림이다). \"IS · PS 를 합쳐 센 값\" = 두 클래스를 하나로 보고 다시 센 결함 mIoU (HBNU 의 DB 39 화소는 뺐다). "
          "이 표는 `sj_V2_imbalance/figures/code/overnight_check_2026-12-19/write_run_readmes.py` 가 채점 파일에서 옮겨 쓴다 (정본은 `metrics.json` · `recall_report.json`)."]
    return "\n".join(L)


def write_key_tables(info: dict):
    block = KEY_BEGIN + "\n" + key_table(info) + "\n" + KEY_END
    for p in KEY_FILES:
        if not p.exists():
            continue
        s = p.read_text(encoding="utf-8")
        if KEY_BEGIN in s and KEY_END in s:
            s = s[:s.index(KEY_BEGIN)] + block + s[s.index(KEY_END) + len(KEY_END):]
            p.write_text(s, encoding="utf-8")
            print(f"핵심 표를 다시 썼다: {p.relative_to(SEG)}")
        else:
            print(f"표시가 없다 (건너뜀): {p.relative_to(SEG)}")


def main():
    plan = load(PLAN)
    runs = plan["runs"]
    ctrl = next(r for r in runs if r["role"] == "control")
    info = {}
    for r in runs:
        name = f"{PREFIX}{r['variant']}-s{r['seed']}"
        d = FIG / name / "v6" / "cv" / "f0"
        x = {"name": name, "plan": r, "dir": d, "run": load(d / "run.json"), "result": load(d / "result.json"),
             "rr": load(FIG / "recall_report" / f"{name}__f0" / "recall_report.json"), "nat": {}, "res": {}}
        for k in DATA:
            a, b = load(d / f"val-f0-{k}_native_last" / "metrics.json"), load(d / f"val-f0-{k}_resized_last" / "metrics.json")
            x["nat"][k], x["res"][k] = (a or {}).get("overall"), (b or {}).get("overall")
        x["done"] = bool(x["result"] and x["rr"] and all(x["nat"].values()))
        info[name] = x
    cname = f"{PREFIX}{ctrl['variant']}-s{ctrl['seed']}"
    c = info[cname]
    rows = []
    for name, x in info.items():
        r = x["plan"]
        if not x["done"]:
            rows.append(f"| `{name}/` | {r['label']} | (끝나지 않았다) | | | |")
            continue
        res, cfg = x["result"], (x["run"] or {}).get("config", {})
        soma = cfg.get("soma")
        L = [f"# `{name}`", "",
             f"밤사이 실행 (2026-12-19 04:52 – , 사용자의 요청으로 Claude 가 띄운 일곱 가운데 하나) — **{r['label']}**.", "",
             "- **학습 데이터**: 사람 GT 만 — 기존 GT 103 + HBNU 156 장 (fold 0 의 학습 몫). 생성 데이터와 DSCNN 예측은 쓰지 않았다.",
             f"- **백본**: {r['backbone']}" + (f" — 더 학습한 가중치 {soma['params']['soma_total']:,} 개, lr {soma['lr']:g} (decoder 의 {soma['lr_mult']} 배), weight decay {soma['weight_decay_start']:g} 고정" if soma else " (DINOv2 ViT-B/14 reg, 전부 얼림)"),
             f"- **손실**: {r['loss']}",
             f"- **조건**: GPU 한 대 × {cfg.get('batch_size', 4)} 장 × {res['steps']:,} step (\"동시 방식\"), seed {r['seed']}, {res['wall_minutes']:.0f}분 ({res['train_it_per_s']:.2f} step/s). "
             "**기준선 J (GPU 4대 × 4 장) 의 0.218 · 0.471 과 바로 견줄 수 없다** — 한 step 에 사진을 1/4 만 본다. 같은 조건의 대조군 (" + (f"이 실행이다" if name == cname else f"`{cname}`") + ") 과 견준다.",
             "", "## 채점 — fold 0 의 본 적 없는 레이어, `last.pt` (EMA 사본)", "",
             "| 데이터 | 결함 mIoU (원본 해상도) | Δ 대조군 | 결함 mIoU (1036²) | 정밀도 | 재현율 | F2 | 객체 재현율 · 아무 결함 | 헛짚은 객체 / 장 | 칠한 결함 화소 ÷ 정답 |", "|---|---|---|---|---|---|---|---|---|---|"]
        cells = []
        for k, dn in DATA.items():
            m, t = x["nat"][k], x["rr"]["data"][k]["taus"]["0"]["mean"]
            pc = x["rr"]["data"][k]["taus"]["0"]["per_class"]
            ratio = sum(pc[q]["pred_px"] for q in DEFECTS) / max(sum(pc[q]["gt_px"] for q in DEFECTS), 1)
            d = "" if name == cname or not c["done"] else f"{m['defect_miou'] - c['nat'][k]['defect_miou']:+.3f}"
            rz = x["res"][k]["defect_miou"] if x["res"][k] else None
            L.append(f"| {dn} | {m['defect_miou']:.3f} | {d} | " + ("—" if rz is None else f"{rz:.3f}") + f" | {t['precision']:.3f} | {t['recall']:.3f} | {t['f2']:.3f} | "
                     f"{t['obj_recall']:.3f} · {t['obj_recall_any']:.3f} | {t['false_alarm_obj20_per_layer']:.1f} | {ratio:.2f} |")
            cells.append(f"{m['defect_miou']:.3f}" + (f" ({d})" if d else "") + f" · R {t['recall']:.2f} · 헛짚음 {t['false_alarm_obj20_per_layer']:.0f}")
        L += ["", "클래스별 IoU (원본 해상도):", "", "| 데이터 | " + " | ".join(DEFECTS) + " |", "|---|" + "---|" * len(DEFECTS)]
        for k, dn in DATA.items():
            m = x["nat"][k]
            L.append(f"| {dn} | " + " | ".join("—" if (2 + i) not in m["defect_classes"] or m["iou"][2 + i] is None else f"{m['iou'][2 + i]:.3f}" for i in range(8)) + " |")
        L += ["", f"학습 중 검증 (1036², 두 데이터를 합친 65 장, EMA) 의 마지막 값: 결함 mIoU {res['final_val_ema']['defect_miou']:.3f} — 위의 데이터별 · 원본 해상도 채점과 다른 값이다 (판정에는 위의 표를 쓴다)."]
        dr = res.get("soma_drift_final")
        if dr:
            L.append(f"백본이 움직인 정도 (‖ΔW‖ / ‖W‖, SoMA 를 건 층의 평균 · 최대): {dr.get('mean'):.4f} · {dr.get('max'):.4f}.")
        L += ["", "## 들어 있는 파일", "",
              "- `v6/cv/f0/run.json` — 설정 · 학습 / 검증 목록 · 클래스 가중치, `curve.csv` — 250 step 마다의 학습 중 검증, `result.json` — 끝난 실행의 요약" + (", `soma_curve.csv` — 백본이 움직인 정도" if soma else ""),
              "- `v6/cv/f0/val-f0-{hbnu,legacy}_{native,resized}_last/` — 채점 (`metrics.json` · `per_class_metrics.csv` · 혼동 행렬)",
              f"- 재현율 보고서는 `../recall_report/{name}__f0/` (τ 를 옮긴 정밀도 · 재현율 · F2 · 객체 재현율 · 헛짚은 객체)",
              f"- 가중치: `checkpoints/{name}/cv/f0/{{last, best, last_raw}}.pt` — **sj 의 채점 스크립트로만 읽는다** (`sj_V1_soma.inference.evaluate`)",
              "", "## 알아 둘 것", "",
              "- fold 하나 · seed 하나다. 같은 대조군을 seed 만 바꿔 다시 돌리면 결함 mIoU 가 HBNU 에서 0.027 · 기존 GT 에서 0.010 움직였다 — 그 안쪽의 차이는 효과로 읽지 않는다.",
              "- HBNU 의 결함 mIoU 는 IS 와 PS 가 서로 바뀌는 정도에 크게 끌린다 (실행마다 다르다) — 두 클래스를 합쳐 센 값은 `../code/overnight_check_2026-12-19/breakdown.md` 에 있다.",
              "- 일곱 실행을 함께 읽은 것: `../code/overnight_check_2026-12-19/summary.md` 와 논의 페이지의 \"결과\".",
              "- 이 표의 값은 채점 파일에서 옮겨 적은 것이다 (정본은 `metrics.json` · `recall_report.json`). 이 파일은 `../code/overnight_check_2026-12-19/write_run_readmes.py` 가 쓴다."]
        (FIG / name / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        rows.append(f"| [`{name.replace(PREFIX, '…sjV2-')}/`]({name}/) | {r['label']} | {r['backbone'].split(' (')[0]} | {r['loss'].split(' — ')[0]} | {cells[0]} | {cells[1]} |")
    block = "\n".join([BEGIN, "| run 폴더 | 무엇 | 백본 | 손실 | HBNU 43 장 — 결함 mIoU (Δ 대조군) · 재현율 · 헛짚은 객체 / 장 | 기존 GT 22 장 — 〃 |", "|---|---|---|---|---|---|"] + rows + [END])
    p = FIG / "README.md"
    s = p.read_text(encoding="utf-8")
    if BEGIN in s and END in s:
        s = s[:s.index(BEGIN)] + block + s[s.index(END) + len(END):]
        p.write_text(s, encoding="utf-8")
        print("figures/README.md 의 실행 표를 다시 썼다")
    else:
        print("figures/README.md 에 표시가 없다 — 표만 출력한다\n" + block)
    write_key_tables(info)
    print(f"README 를 쓴 run 폴더: {sum(1 for x in info.values() if x['done'])} / {len(info)}")


if __name__ == "__main__":
    main()
