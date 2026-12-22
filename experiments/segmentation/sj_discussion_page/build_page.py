"""sj 실험의 논의 페이지를 만든다 — `site/index.html` 한 장 (바깥 자원 없이 스스로 다 갖는다).

글은 `sections/NN_<id>.html` (첫 줄 `<!-- title: … -->`) 에 있고, 그 안의 `{{이름}}` 자리에 이 스크립트가 만든 표 · 그림 (inline SVG) 을 끼운다.
수치는 저장소의 채점 파일에서 읽는다 — 실행이 끝날 때마다 다시 돌리면 결과 표 · 진행 상황 · 판정 문장이 채워진다
(`sj_V2_imbalance/scripts/run_chain_1gpu.sh` 와 `watch_rebuild.sh` 가 부른다).

    python experiments/segmentation/sj_discussion_page/build_page.py        # 어디서 불러도 된다. GPU · torch 를 쓰지 않는다 (표준 라이브러리만)

읽는 것:
    sj_V2_imbalance/figures/recall_report/<run>__f0/recall_report.json     재현율 보고서 (기준선 J · sj 의 실행)
    sj_V2_imbalance/figures/<run>/v6/cv/f0/{run.json, result.json, curve.csv, val-f0-<data>_native_last/metrics.json}
    sj_V2_imbalance/figures/code/loss_pilot_check_2026-12-19/results/<이름>/{recall_report.json, curve.csv}     1,000 step 짧은 시험
    launch_plan.json (이 폴더)                                              띄운 실행의 목록 — 진행 상황 표
    logs/sj_V2/<꼬리표>-s<seed>_<날짜>.log                                   학습 중인 실행의 step
"""
from __future__ import annotations

import csv
import html
import json
import math
import re
import traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SEG = REPO / "experiments" / "segmentation"
SJ2_FIG = SEG / "sj_V2_imbalance" / "figures"
RR_DIR = SJ2_FIG / "recall_report"
PILOT_DIR = SJ2_FIG / "code" / "loss_pilot_check_2026-12-19" / "results"
LOG_DIR = REPO / "logs" / "sj_V2"
BASELINE_RUN = "vitb14_reg_dpt_dual_sz1036_10cls_v9-J-s42-J"
RUN_PREFIX = "vitb14_reg_dpt_dual_sz1036_10cls_sjV2-"
DEFECTS = ["IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]
DATA_TITLE = {"hbnu": "HBNU 검증 43 장 (본 적 없는 공정)", "legacy": "기존 GT 검증 22 장"}
DATA_SHORT = {"hbnu": "HBNU 43", "legacy": "기존 GT 22"}
THRESHOLD = 0.02


# ───────────────────────── 작은 도구 ─────────────────────────
def esc(s) -> str:
    return html.escape(str(s), quote=True)


def load_json(p: Path):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def f3(v, nd=3):
    return "—" if v is None or (isinstance(v, float) and v != v) else f"{v:.{nd}f}"


def signed(v, nd=3):
    return "—" if v is None else f"{v:+.{nd}f}"


def tau_label(t: str) -> str:
    v = float(t)
    return "0" if v == 0 else f"{v:+g}".replace("-", "−")


def tip(h: str, rows: list) -> str:
    return esc(json.dumps({"h": h, "rows": rows}, ensure_ascii=False))


def table(headers: list, rows: list, num: set | None = None, row_class: dict | None = None, runs: bool = False) -> str:
    """runs 를 켜면 첫 열이 실행 · 손실의 이름인 넓은 표로 그린다 (첫 열이 좁게 접히지 않게)."""
    num = num or set()
    out = [f'<div class="tablewrap{" runs" if runs else ""}"><table><thead><tr>']
    for i, h in enumerate(headers):
        out.append(f'<th class="num">{h}</th>' if i in num else f"<th>{h}</th>")
    out.append("</tr></thead><tbody>")
    for ri, r in enumerate(rows):
        cls = (row_class or {}).get(ri)
        out.append(f'<tr class="{cls}">' if cls else "<tr>")
        for i, c in enumerate(r):
            out.append(f'<td class="num">{c}</td>' if i in num else f"<td>{c}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def figure(caption: str, sub: str, legend: list, svg: str, table_html: str = "") -> str:
    """legend = [(class, 모양, 이름)] — 모양: dot | line | rect."""
    lg = ""
    if legend:
        keys = "".join(f'<span class="key"><span class="sw {shape if shape != "dot" else ""} {c}"></span>{esc(name)}</span>' for c, shape, name in legend)
        lg = f'<div class="legend">{keys}</div>'
    tv = f'<details class="tv"><summary>표로 보기</summary>{table_html}</details>' if table_html else ""
    subh = f'<span class="sub">{sub}</span>' if sub else ""
    return f'<figure class="viz"><figcaption><b>{caption}</b>{subh}</figcaption>{lg}{svg}{tv}</figure>'


# ───────────────────────── 그림 ─────────────────────────
def chart_tau(taus: dict, title: str) -> str:
    """τ 를 옮길 때의 정밀도 · 재현율 · 결함 mIoU (한 축 0 – 1)."""
    keys = sorted(taus.keys(), key=float)
    xs = [float(k) for k in keys]
    series = [("l1", "f1", "s1", "정밀도", [taus[k]["mean"]["precision"] for k in keys]),
              ("l2", "f2", "s2", "재현율", [taus[k]["mean"]["recall"] for k in keys]),
              ("l3", "f3", "s3", "결함 mIoU", [taus[k]["mean"]["defect_miou"] for k in keys])]
    W, H, L, R, T, B = 500, 300, 38, 104, 22, 46
    pw, ph = W - L - R, H - T - B
    x0, x1 = min(xs), max(xs)
    X = lambda v: L + (v - x0) / (x1 - x0) * pw
    Y = lambda v: T + (1 - v) * ph
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">']
    for g in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        o.append(f'<line class="{"axis" if g == 0 else "grid"}" x1="{L}" x2="{L + pw}" y1="{Y(g):.1f}" y2="{Y(g):.1f}"/>')
        o.append(f'<text class="tnum" x="{L - 6}" y="{Y(g) + 4:.1f}" text-anchor="end">{g:.1f}</text>')
    for v in (-1.5, -1, -0.5, 0, 0.5, 1):
        if x0 <= v <= x1:
            o.append(f'<text class="tnum" x="{X(v):.1f}" y="{T + ph + 16}" text-anchor="middle">{tau_label(str(v))}</text>')
    o.append(f'<text x="{L}" y="{H - 6}">← 더 칠한다</text><text x="{L + pw}" y="{H - 6}" text-anchor="end">덜 칠한다 →</text>')
    o.append(f'<text x="{L + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">τ</text>')
    if x0 <= 0 <= x1:
        o.append(f'<line class="ref" x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{T}" y2="{T + ph}"/>')
        o.append(f'<text x="{X(0) + 5:.1f}" y="{T - 8}" text-anchor="middle">지금의 모델 (τ = 0)</text>')
    for lc, fc, _, _, ys in series:
        pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(xs, ys))
        o.append(f'<polyline class="{lc}" points="{pts}"/>')
        for x, y in zip(xs, ys):
            o.append(f'<circle class="dot {fc}" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4"/>')
    ends = sorted(((Y(s[4][-1]), s[3], s[4][-1]) for s in series))
    last = -99
    for y, name, v in ends:
        if y - last >= 14:
            o.append(f'<text class="t1" x="{L + pw + 8}" y="{y + 4:.1f}">{esc(name)} {v:.2f}</text>')
            last = y
    for i, k in enumerate(keys):
        lo = L if i == 0 else (X(xs[i - 1]) + X(xs[i])) / 2
        hi = L + pw if i == len(xs) - 1 else (X(xs[i]) + X(xs[i + 1])) / 2
        rows = [[s[2], f"{s[4][i]:.3f}", s[3]] for s in series]
        o.append(f'<g class="xband"><line class="hair" x1="{X(xs[i]):.1f}" x2="{X(xs[i]):.1f}" y1="{T}" y2="{T + ph}"/>'
                 f'<rect class="hit" x="{lo:.1f}" y="{T}" width="{hi - lo:.1f}" height="{ph}" data-tip="{tip("τ = " + tau_label(k), rows)}"/></g>')
    o.append("</svg>")
    return "".join(o)


def table_tau(taus: dict) -> str:
    keys = sorted(taus.keys(), key=float)
    rows = []
    for k in keys:
        m = taus[k]["mean"]
        rows.append([tau_label(k), f3(m["defect_miou"]), f3(m["precision"]), f3(m["recall"]), f3(m["f2"]), f3(m["obj_recall"]), f3(m["obj_recall_any"]),
                     f3(m["false_alarm_obj20_per_layer"], 1)])
    return table(["τ", "결함 mIoU", "정밀도", "재현율", "F2", "객체 재현율", "객체 재현율 (아무 결함)", "헛짚은 객체 / 레이어"], rows, num=set(range(0, 8)),
                 row_class={i: "hl" for i, k in enumerate(keys) if float(k) == 0})


def chart_pr(per_class: dict, title: str) -> str:
    """클래스마다 정밀도 · 재현율 (dumbbell)."""
    W, L, R, T, rh = 480, 44, 20, 8, 28
    rows = [c for c in DEFECTS if per_class.get(c, {}).get("present")]
    H = T + rh * len(rows) + 34
    pw = W - L - R
    X = lambda v: L + v * pw
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">']
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        o.append(f'<line class="{"axis" if g == 0 else "grid"}" x1="{X(g):.1f}" x2="{X(g):.1f}" y1="{T}" y2="{T + rh * len(rows)}"/>')
        o.append(f'<text class="tnum" x="{X(g):.1f}" y="{T + rh * len(rows) + 16}" text-anchor="middle">{g:g}</text>')
    for i, c in enumerate(rows):
        d = per_class[c]
        y = T + rh * i + rh / 2
        p, r = d.get("precision") or 0.0, d.get("recall") or 0.0
        o.append(f'<text class="t1" x="{L - 10}" y="{y + 4:.1f}" text-anchor="end">{c}</text>')
        o.append(f'<line class="conn" x1="{X(min(p, r)):.1f}" x2="{X(max(p, r)):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        o.append(f'<circle class="dot f1" cx="{X(p):.1f}" cy="{y:.1f}" r="5"/><circle class="dot f2" cx="{X(r):.1f}" cy="{y:.1f}" r="5"/>')
        rws = [["s1", f"{p:.3f}", "정밀도"], ["s2", f"{r:.3f}", "재현율"], ["", f"{d.get('iou', 0):.3f}", "IoU"],
               ["", f"{d.get('pred_over_gt', 0):.2f} 배", "예측 ÷ 정답 화소"], ["", str(d.get("gt_obj", "")), "정답 객체 수"]]
        o.append(f'<rect class="hit" x="0" y="{T + rh * i}" width="{W}" height="{rh}" data-tip="{tip(c, rws)}"/>')
    o.append("</svg>")
    return "".join(o)


def table_pr(per_class: dict) -> str:
    rows = []
    for c in DEFECTS:
        d = per_class.get(c) or {}
        if not d.get("present"):
            continue
        rows.append([c, f3(d.get("iou")), f3(d.get("precision")), f3(d.get("recall")), f3(d.get("pred_over_gt"), 2), f3(d.get("precision_tol")), f3(d.get("recall_tol")),
                     str(d.get("gt_obj", "")), f3(d.get("obj_recall")), f3(d.get("obj_recall_any")), f3(d.get("false_alarm_obj20_per_layer"), 1),
                     f"{f3(d.get('fp_boundary'), 2)} · {f3(d.get('fp_confusion'), 2)} · {f3(d.get('fp_alarm'), 2)}"])
    return table(["클래스", "IoU", "정밀도", "재현율", "예측 ÷ 정답", "정밀도 (±3 px)", "재현율 (±3 px)", "정답 객체", "객체 재현율", "객체 재현율 (아무 결함)", "헛짚은 객체 / 레이어",
                  "틀린 화소: 경계 · 혼동 · 헛짚음"], rows, num=set(range(1, 11)))


def chart_operating(series: list, title: str, xmax: float | None = None) -> str:
    """가로 = 레이어당 헛짚은 객체 수, 세로 = 객체 재현율. series = [(css 번호, 이름, taus dict)]."""
    W, H, L, R, T, B = 560, 320, 44, 96, 16, 44
    pw, ph = W - L - R, H - T - B
    allx = [t["mean"]["false_alarm_obj20_per_layer"] for _, _, taus in series for t in taus.values()]
    xm = xmax or max(50.0, math.ceil(max(allx) / 50.0) * 50.0)
    X = lambda v: L + min(v, xm) / xm * pw
    Y = lambda v: T + (1 - v) * ph
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">']
    for g in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        o.append(f'<line class="{"axis" if g == 0 else "grid"}" x1="{L}" x2="{L + pw}" y1="{Y(g):.1f}" y2="{Y(g):.1f}"/>')
        o.append(f'<text class="tnum" x="{L - 6}" y="{Y(g) + 4:.1f}" text-anchor="end">{g:.1f}</text>')
    step = 50 if xm > 100 else 25
    v = 0
    while v <= xm + 1e-6:
        o.append(f'<text class="tnum" x="{X(v):.1f}" y="{T + ph + 16}" text-anchor="middle">{v:g}</text>')
        v += step
    o.append(f'<text x="{L + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">레이어 한 장에서 헛짚은 객체 수 (20 화소 이상)</text>')
    ends = []
    for n, name, taus in series:
        keys = sorted(taus.keys(), key=float)
        pts = [(taus[k]["mean"]["false_alarm_obj20_per_layer"], taus[k]["mean"]["obj_recall"], k) for k in keys]
        o.append(f'<polyline class="l{n}" points="{" ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y, _ in pts)}"/>')
        for x, y, k in pts:
            m = taus[k]["mean"]
            zero = float(k) == 0
            o.append(f'<circle class="dot f{n}" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="{6 if zero else 4}"/>')
            rws = [[f"s{n}", f"{y:.3f}", "객체 재현율 (같은 클래스)"], ["", f"{m['obj_recall_any']:.3f}", "객체 재현율 (아무 결함으로든)"],
                   ["", f"{x:.1f}", "헛짚은 객체 / 레이어"], ["", f"{m['defect_miou']:.3f}", "결함 mIoU"]]
            o.append(f'<circle class="hit" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="13" data-tip="{tip(name + " · τ = " + tau_label(k), rws)}"/>')
        x, y, k = max(pts, key=lambda p: p[0])
        ends.append((Y(y), X(x), name))
        zp = next(((x, y) for x, y, k in pts if float(k) == 0), None)
        if zp:
            o.append(f'<text x="{X(zp[0]):.1f}" y="{Y(zp[1]) + 20:.1f}" text-anchor="middle">τ = 0</text>')
    last = -99
    for y, x, name in sorted(ends):
        if y - last >= 14:
            o.append(f'<text class="t1" x="{x + 10:.1f}" y="{y + 4:.1f}">{esc(name)}</text>')
            last = y
    o.append("</svg>")
    return "".join(o)


def chart_fp_split(rows: list, title: str) -> str:
    """틀리게 칠한 화소의 내역 (가로 누적 막대). rows = [(이름, 경계, 혼동, 헛짚음)]."""
    W, L, R, T, rh, bh = 560, 150, 16, 6, 34, 22
    pw = W - L - R
    H = T + rh * len(rows) + 26
    names = ["경계 (정답에서 3 화소 안)", "다른 결함과 혼동", "정상 위의 헛짚음"]
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">']
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        o.append(f'<line class="grid" x1="{L + g * pw:.1f}" x2="{L + g * pw:.1f}" y1="{T}" y2="{T + rh * len(rows)}"/>')
        o.append(f'<text class="tnum" x="{L + g * pw:.1f}" y="{T + rh * len(rows) + 16}" text-anchor="middle">{int(g * 100)}%</text>')
    for i, (name, a, b, c) in enumerate(rows):
        y = T + rh * i + (rh - bh) / 2
        o.append(f'<text class="t1" x="{L - 10}" y="{y + bh / 2 + 4:.1f}" text-anchor="end">{esc(name)}</text>')
        x = L
        for n, v in enumerate((a, b, c), start=1):
            w = max(0.0, v * pw - 2)
            rws = [[f"s{n}", f"{v * 100:.0f}%", names[n - 1]]]
            o.append(f'<rect class="f{n}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{bh}" rx="2"/>')
            if w >= 36:
                o.append(f'<text class="in{n}" x="{x + 7:.1f}" y="{y + bh / 2 + 4:.1f}">{v * 100:.0f}%</text>')
            o.append(f'<rect class="hit" x="{x:.1f}" y="{T + rh * i}" width="{max(w, 4):.1f}" height="{rh}" data-tip="{tip(name, rws)}"/>')
            x += v * pw
    o.append("</svg>")
    return "".join(o)


CLASS_SHARE = [  # (클래스, 기존 GT 화소 %, 있는 레이어 /125, 객체 중앙값 px, HBNU 화소 %, 있는 레이어 /199, 객체 중앙값 px) — 2026-12-19 에 두 데이터셋의 라벨을 원본 해상도에서 전부 센 값
    ("Powder", 74.99, 125, None, 87.05, 198, None), ("Printed", 11.04, 124, None, 7.48, 199, None),
    ("IS", 0.69, 9, 15, 1.71, 45, 2), ("PS", 10.40, 33, 768, 1.47, 31, 6772), ("RS", 0.27, 37, 294, 1.53, 153, 1920), ("RH", 0.83, 25, 91, 0.084, 4, 34593),
    ("SE", 0.28, 75, 6, 0.25, 120, 33), ("SP", 1.33, 67, 9, 0.17, 111, 23), ("OM", 0.015, 20, 2, 0.23, 80, 2), ("DB", 0.16, 43, 7, 0.027, 11, 702)]


def chart_class_share() -> str:
    W, L, R, T, rh = 560, 66, 24, 8, 26
    pw = W - L - R
    n = len(CLASS_SHARE)
    H = T + rh * n + 36
    lo, hi = math.log10(0.01), math.log10(100)
    X = lambda v: L + (math.log10(v) - lo) / (hi - lo) * pw
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="클래스별 화소 비율">']
    for g in (0.01, 0.1, 1, 10, 100):
        o.append(f'<line class="grid" x1="{X(g):.1f}" x2="{X(g):.1f}" y1="{T}" y2="{T + rh * n}"/>')
        o.append(f'<text class="tnum" x="{X(g):.1f}" y="{T + rh * n + 16}" text-anchor="middle">{g:g}%</text>')
    o.append(f'<text x="{L + pw / 2:.1f}" y="{H - 4}" text-anchor="middle">라벨 화소 가운데의 몫 (로그 눈금)</text>')
    for i, (c, a, la, _, b, lb, _) in enumerate(CLASS_SHARE):
        y = T + rh * i + rh / 2
        o.append(f'<text class="t1" x="{L - 10}" y="{y + 4:.1f}" text-anchor="end">{c}</text>')
        o.append(f'<line class="conn" x1="{X(min(a, b)):.1f}" x2="{X(max(a, b)):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        o.append(f'<circle class="dot f1" cx="{X(a):.1f}" cy="{y:.1f}" r="5"/><circle class="dot f2" cx="{X(b):.1f}" cy="{y:.1f}" r="5"/>')
        rws = [["s1", f"{a:g}%", f"기존 GT (125 장 가운데 {la} 장에 있다)"], ["s2", f"{b:g}%", f"HBNU (199 장 가운데 {lb} 장에 있다)"]]
        o.append(f'<rect class="hit" x="0" y="{T + rh * i}" width="{W}" height="{rh}" data-tip="{tip(c, rws)}"/>')
    o.append("</svg>")
    return "".join(o)


def table_class_share() -> str:
    rows = [[c, f"{a:g}", str(la), "" if oa is None else f"{oa:,}", f"{b:g}", str(lb), "" if ob is None else f"{ob:,}"] for c, a, la, oa, b, lb, ob in CLASS_SHARE]
    return table(["클래스", "기존 GT 화소 %", "있는 레이어 (125)", "객체 중앙값 px", "HBNU 화소 %", "있는 레이어 (199)", "객체 중앙값 px"], rows, num={1, 2, 3, 4, 5, 6})


def chart_pr_curve(series: list, title: str) -> str:
    """τ 를 옮기며 그린 정밀도 – 재현율 곡선. series = [(css 번호, 이름, taus dict)] — 오른쪽 위에 있는 곡선이 낫다."""
    W, H, L, R, T, B = 480, 330, 44, 20, 14, 44
    pw, ph = W - L - R, H - T - B
    pts_all = [(t["mean"]["recall"], t["mean"]["precision"]) for _, _, taus in series for t in taus.values()]
    x0 = max(0.0, math.floor((min(p[0] for p in pts_all) - 0.03) * 10) / 10)
    x1 = min(1.0, math.ceil((max(p[0] for p in pts_all) + 0.03) * 10) / 10)
    y0 = max(0.0, math.floor((min(p[1] for p in pts_all) - 0.03) * 10) / 10)
    y1 = min(1.0, math.ceil((max(p[1] for p in pts_all) + 0.03) * 10) / 10)
    X = lambda v: L + (v - x0) / (x1 - x0) * pw
    Y = lambda v: T + (1 - (v - y0) / (y1 - y0)) * ph
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">']
    g = y0
    while g <= y1 + 1e-6:
        o.append(f'<line class="grid" x1="{L}" x2="{L + pw}" y1="{Y(g):.1f}" y2="{Y(g):.1f}"/><text class="tnum" x="{L - 6}" y="{Y(g) + 4:.1f}" text-anchor="end">{g:.1f}</text>')
        g += 0.1
    g = x0
    while g <= x1 + 1e-6:
        o.append(f'<line class="grid" x1="{X(g):.1f}" x2="{X(g):.1f}" y1="{T}" y2="{T + ph}"/><text class="tnum" x="{X(g):.1f}" y="{T + ph + 16}" text-anchor="middle">{g:.1f}</text>')
        g += 0.1
    o.append(f'<text x="{L + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">재현율 (결함 클래스 평균)</text>')
    o.append(f'<text x="12" y="{T + ph / 2:.1f}" text-anchor="middle" transform="rotate(-90 12 {T + ph / 2:.1f})">정밀도</text>')
    for n, name, taus in series:
        keys = sorted(taus.keys(), key=float)
        pts = [(taus[k]["mean"]["recall"], taus[k]["mean"]["precision"], k) for k in keys]
        o.append(f'<polyline class="l{n}" points="{" ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y, _ in pts)}"/>')
        for x, y, k in pts:
            m = taus[k]["mean"]
            zero = float(k) == 0
            o.append(f'<circle class="dot f{n}" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="{6 if zero else 4}"/>')
            rws = [[f"s{n}", f"{y:.3f}", "정밀도"], ["", f"{x:.3f}", "재현율"], ["", f"{m['defect_miou']:.3f}", "결함 mIoU"], ["", f"{m['f2']:.3f}", "F2"]]
            o.append(f'<circle class="hit" cx="{X(x):.1f}" cy="{Y(y):.1f}" r="12" data-tip="{tip(name + " · τ = " + tau_label(k), rws)}"/>')
    o.append("</svg>")
    return "".join(o)


def chart_bars(rows: list, ref: float | None, ref_name: str, title: str, vmax: float | None = None, band: tuple | None = None) -> str:
    """가로 막대 (한 색). rows = [(이름, 값)]. ref = 견줄 값 (점선). band = (낮은 값, 높은 값) — 흔들림의 범위 (옅은 띠)."""
    W, L, R, T, rh, bh = 480, 190, 56, 22, 30, 18
    pw = W - L - R
    H = T + rh * len(rows) + 24
    vm = vmax or max([v for _, v in rows if v is not None] + [ref or 0] + list(band or ())) * 1.15 or 1.0
    X = lambda v: L + v / vm * pw
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">']
    o.append(f'<line class="axis" x1="{L}" x2="{L}" y1="{T}" y2="{T + rh * len(rows)}"/>')
    hits = []
    for i, (name, v) in enumerate(rows):
        y = T + rh * i + (rh - bh) / 2
        o.append(f'<text class="t1" x="{L - 8}" y="{y + bh / 2 + 4:.1f}" text-anchor="end">{esc(name)}</text>')
        if v is None:
            o.append(f'<text x="{L + 6}" y="{y + bh / 2 + 4:.1f}">아직</text>')
            continue
        w = max(1.0, X(v) - L)
        o.append(f'<path class="f1" d="M{L},{y:.1f} h{max(0.0, w - 4):.1f} a4,4 0 0 1 4,4 v{bh - 8} a4,4 0 0 1 -4,4 h-{max(0.0, w - 4):.1f} z"/>')
        o.append(f'<text class="t1 tnum halo" x="{X(v) + 6:.1f}" y="{y + bh / 2 + 4:.1f}">{v:.3f}</text>')
        rws = [["s1", f"{v:.3f}", "결함 mIoU"]] + ([["", f"{v - ref:+.3f}", f"{ref_name} 과의 차이"]] if ref is not None else [])
        hits.append(f'<rect class="hit" x="0" y="{T + rh * i}" width="{W}" height="{rh}" data-tip="{tip(name, rws)}"/>')
    if ref is not None:
        # 점선은 막대 위에 · 값의 글자 아래에 (글자에는 바탕색 테두리 — .halo)
        line = f'<line class="ref" x1="{X(ref):.1f}" x2="{X(ref):.1f}" y1="{T - 4}" y2="{T + rh * len(rows)}"/>'
        first = next(k for k, t in enumerate(o) if 'halo' in t) if any('halo' in t for t in o) else len(o)
        vals = [t for t in o[first:] if 'halo' in t]
        rest = [t for t in o[first:] if 'halo' not in t]
        bd = [] if not band else [f'<rect class="band" x="{X(min(band)):.1f}" y="{T - 4}" width="{max(1.0, X(max(band)) - X(min(band))):.1f}" height="{rh * len(rows) + 4}"/>']
        o = o[:first] + rest + bd + [line] + vals
        o.append(f'<text x="{X(ref):.1f}" y="{T - 8}" text-anchor="middle">{esc(ref_name)} {ref:.3f}</text>')
    o.extend(hits)
    o.append("</svg>")
    return "".join(o)


# ───────────────────────── 자료 읽기 ─────────────────────────
def recall_report(run: str):
    return load_json(RR_DIR / f"{run}__f0" / "recall_report.json")


def run_dir(variant: str, seed: int) -> Path:
    return SJ2_FIG / f"{RUN_PREFIX}{variant}-s{seed}" / "v6" / "cv" / "f0"


def native_metrics(variant: str, seed: int, data: str):
    m = load_json(run_dir(variant, seed) / f"val-f0-{data}_native_last" / "metrics.json")
    return None if m is None else m["overall"]


def curve_rows(path: Path) -> list:
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            return [r for r in csv.DictReader(fh) if (r.get("ema_defect_miou") or "").strip()]
    except Exception:
        return []


STEP_RE = re.compile(r"step \[\s*(\d+)/(\d+)\].*?([\d.]+) it/s\s+ETA\s+(\S+)")


def run_status(variant: str, seed: int) -> dict:
    d = run_dir(variant, seed)
    run = f"{RUN_PREFIX}{variant}-s{seed}"
    res = load_json(d / "result.json")
    have_eval = all((d / f"val-f0-{x}_native_last" / "metrics.json").is_file() for x in ("hbnu", "legacy"))
    have_rr = (RR_DIR / f"{run}__f0" / "recall_report.json").is_file()
    st = {"variant": variant, "seed": seed, "run": run, "result": res, "state": "대기", "detail": ""}
    logs = sorted(LOG_DIR.glob(f"{variant}-s{seed}_*.log"))
    tail = ""
    if logs:
        try:
            with open(logs[-1], "rb") as fh:
                fh.seek(0, 2)
                size = fh.tell()
                fh.seek(max(0, size - 20000))
                tail = fh.read().decode("utf-8", "replace")
        except Exception:
            tail = ""
    if res and have_eval and have_rr:
        st["state"] = "끝"
        st["detail"] = f"{res.get('steps', '')} step · {f3(res.get('wall_minutes'), 0)}분"
    elif res:
        st["state"] = "채점 중"
    elif tail:
        ms = STEP_RE.findall(tail)
        if "Traceback (most recent call last)" in tail and not ms[-1:]:
            st["state"] = "실패"
        elif ms:
            s, t, ips, eta = ms[-1]
            st["state"] = "학습 중"
            st["detail"] = f"step {int(s):,} / {int(t):,} · {ips} it/s · 남은 시간 {eta}"
            if "Traceback (most recent call last)" in tail.split(f"[{s:>6}/")[-1]:
                st["state"] = "실패"
                st["detail"] = f"step {int(s):,} 뒤에 멈췄다 — 로그 {logs[-1].name}"
        else:
            st["state"] = "시작하는 중"
    return st


# ───────────────────────── 자동으로 쓰는 블록 ─────────────────────────
def block_baseline(ctx: dict) -> dict:
    out = {}
    rr = recall_report(BASELINE_RUN)
    if not rr:
        msg = '<p class="note">기준선의 재현율 보고서가 없다.</p>'
        return {k: msg for k in ("chart_tau", "chart_pr", "chart_operating", "chart_fp_split", "baseline_kpis")}
    ctx["baseline_rr"] = rr
    d = rr["data"]
    lg3 = [("c1", "line", "정밀도"), ("c2", "line", "재현율"), ("c3", "line", "결함 mIoU")]
    out["chart_tau"] = '<div class="two">' + "".join(
        figure(DATA_TITLE[k], "점마다 τ 하나. 결함 8 클래스의 평균 (원본 해상도)", lg3, chart_tau(d[k]["taus"], DATA_TITLE[k]), table_tau(d[k]["taus"])) for k in ("hbnu", "legacy")) + "</div>"
    lg2 = [("c1", "dot", "정밀도 (칠한 것 가운데 맞은 몫)"), ("c2", "dot", "재현율 (정답 가운데 찾은 몫)")]
    out["chart_pr"] = '<div class="two">' + "".join(
        figure(DATA_TITLE[k], "기준선 J · τ = 0 · 원본 해상도. 주황이 파랑의 오른쪽이면 그 클래스를 넉넉하게 칠하고 있다", lg2,
               chart_pr(d[k]["taus"]["0"]["per_class"], DATA_TITLE[k]), table_pr(d[k]["taus"]["0"]["per_class"])) for k in ("hbnu", "legacy")) + "</div>"
    out["chart_operating"] = figure(
        "더 칠하면 결함 객체를 더 찾지만 헛짚음이 그보다 빨리 는다", "기준선 J. 점마다 τ 하나 (큰 점이 지금의 모델). 세로 = 정답 객체 가운데 같은 클래스로 3 화소 안에서 짚은 몫",
        [("c1", "line", "HBNU 검증 43 장"), ("c2", "line", "기존 GT 검증 22 장")],
        chart_operating([(1, "HBNU 43", d["hbnu"]["taus"]), (2, "기존 GT 22", d["legacy"]["taus"])], "객체 재현율과 헛짚음"))
    rows = [(DATA_SHORT[k], d[k]["taus"]["0"]["mean"]["fp_share_boundary"], d[k]["taus"]["0"]["mean"]["fp_share_confusion"], d[k]["taus"]["0"]["mean"]["fp_share_alarm"])
            for k in ("hbnu", "legacy")]
    out["chart_fp_split"] = figure(
        "틀리게 칠한 화소는 어디에 있는가", "기준선 J · τ = 0 · 결함 클래스의 평균",
        [("c1", "rect", "경계 — 정답에서 3 화소 안 (넉넉하게 칠한 것)"), ("c2", "rect", "다른 결함과 혼동"), ("c3", "rect", "정상 (분말 · 부품) 위의 헛짚음")],
        chart_fp_split(rows, "틀린 화소의 내역"),
        table(["검증", "경계", "혼동", "헛짚음"], [[n, f"{a * 100:.0f}%", f"{b * 100:.0f}%", f"{c * 100:.0f}%"] for n, a, b, c in rows], num={1, 2, 3}))
    k = []
    for key in ("hbnu", "legacy"):
        m = d[key]["taus"]["0"]["mean"]
        k.append(f'<div class="kpi"><div class="k-label">{DATA_SHORT[key]} — 결함 mIoU</div><div class="k-value">{m["defect_miou"]:.3f}</div>'
                 f'<div class="k-sub">정밀도 {m["precision"]:.2f} · 재현율 {m["recall"]:.2f}</div></div>')
        k.append(f'<div class="kpi"><div class="k-label">{DATA_SHORT[key]} — 결함 객체를 찾은 몫</div><div class="k-value">{m["obj_recall_any"]:.2f}</div>'
                 f'<div class="k-sub">같은 클래스로는 {m["obj_recall"]:.2f} · 헛짚은 객체 {m["false_alarm_obj20_per_layer"]:.0f} 개 / 레이어</div></div>')
    out["baseline_kpis"] = '<div class="kpis">' + "".join(k) + "</div>"
    return out


PILOTS = [("ce-w10", "가중 CE, 가중치 상한 10 (기준선의 손실)"), ("lov", "CE + Lovász (1 : 1)"), ("tv0.7", "CE + Tversky (FP 0.3 · FN 0.7)"), ("w3", "가중 CE, 가중치 상한 3")]


def block_pilot(ctx: dict) -> dict:
    val_rows, data_rows, series, have = [], {"hbnu": [], "legacy": []}, {"hbnu": [], "legacy": []}, 0
    for i, (name, label) in enumerate(PILOTS, start=1):
        rr = load_json(PILOT_DIR / name / "recall_report.json")
        cv = curve_rows(PILOT_DIR / name / "curve.csv")
        val = {int(float(r["step"])): float(r["ema_defect_miou"]) for r in cv}
        val_rows.append([label] + [f3(val.get(s)) for s in (250, 500, 750, 1000)])
        if rr:
            have += 1
            for k in ("hbnu", "legacy"):
                m = rr["data"][k]["taus"]["0"]["mean"]
                data_rows[k].append([label, f3(m["defect_miou"]), f3(m["precision"], 2), f3(m["recall"], 2), f3(m["f2"], 2), f3(m["obj_recall"], 2), f3(m["obj_recall_any"], 2),
                                     f3(m["false_alarm_obj20_per_layer"], 0)])
                series[k].append((i, label, rr["data"][k]["taus"]))
    if not have:
        return {"pilot_block": '<p class="note">짧은 시험의 결과가 아직 없다.</p>'}
    ctx["pilot_have"] = have
    t = ("<h4>학습 중 검증 점수 — 결함 mIoU (1036², 검증 65 장, EMA 사본)</h4>"
         + table(["손실", "250 step", "500", "750", "1,000"], val_rows, num={1, 2, 3, 4}, row_class={0: "base"}, runs=True))
    hdr = ["손실", "결함 mIoU", "정밀도", "재현율", "F2", "객체 재현율", "객체 재현율 (아무 결함)", "헛짚은 객체 / 레이어"]
    for k in ("hbnu", "legacy"):
        if data_rows[k]:
            t += f"<h4>{DATA_TITLE[k]} — 1,000 step 의 모델, 원본 해상도, τ = 0</h4>" + table(hdr, data_rows[k], num=set(range(1, 8)), row_class={0: "base"}, runs=True)
    lg = [(f"c{i}", "line", label) for i, (_, label) in enumerate(PILOTS, start=1) if any(s[0] == i for s in series["hbnu"])]
    charts = '<div class="two">' + "".join(
        figure(DATA_TITLE[k], "τ 를 −1 … +1 로 옮기며 그린 곡선 (큰 점이 τ = 0). 오른쪽 위에 있는 곡선이 낫다 — 같은 재현율에서 정밀도가 높다", lg,
               chart_pr_curve(series[k], DATA_TITLE[k])) for k in ("hbnu", "legacy") if series[k]) + "</div>"
    return {"pilot_block": t + charts}


def _m(rr, data, key):
    try:
        return rr["data"][data]["taus"]["0"]["mean"][key]
    except Exception:
        return None


def block_results(ctx: dict) -> dict:
    plan = load_json(HERE / "launch_plan.json")
    if not plan:
        return {"status_block": '<p class="note">아직 띄운 실행이 없다.</p>', "results_block": '<p class="note">아직 띄운 실행이 없다.</p>', "glance_runs": ""}
    runs = plan["runs"]
    st = {(r["variant"], r["seed"]): run_status(r["variant"], r["seed"]) for r in runs}
    done = [r for r in runs if st[(r["variant"], r["seed"])]["state"] == "끝"]
    n_fail = sum(1 for s in st.values() if s["state"] == "실패")
    # ── 진행 상황
    rows = []
    for r in runs:
        s = st[(r["variant"], r["seed"])]
        chip = {"끝": "user", "학습 중": "run", "채점 중": "run", "시작하는 중": "run", "실패": "open"}.get(s["state"], "")
        rows.append([esc(r["label"]), esc(r.get("backbone", "")), esc(r.get("loss", "")), f'GPU {r["gpu"]} · {r["order"]} 번째', f'<span class="chip {chip}">{s["state"]}</span> {esc(s["detail"])}',
                     f'<code>{esc(r["variant"])}-s{r["seed"]}</code>'])
    status = (f'<p>띄운 시각 {esc(plan.get("started", ""))}. {esc(plan.get("protocol", ""))}</p>'
              + table(["실행", "백본", "손실", "자리", "상태", "꼬리표"], rows)
              + f'<p class="note">끝난 실행 {len(done)} / {len(runs)}' + (f" · 실패 {n_fail}" if n_fail else "") + ". 이 표는 페이지를 다시 만들 때마다 바뀐다 (실행이 끝날 때와 10분마다).</p>")
    ctx["n_done"], ctx["n_runs"] = len(done), len(runs)
    if not done:
        return {"status_block": status, "results_block": '<p class="note">끝난 실행이 아직 없다 — 첫 결과는 얼린 백본의 실행이 끝나는 때 (띄우고 약 2시간 뒤) 에 들어온다.</p>',
                "glance_runs": f"띄운 실행 {len(runs)} 개 가운데 {len(done)} 개가 끝났다."}
    # ── 결과 표
    ctrl = next((r for r in runs if r.get("role") == "control"), None)
    cm = {k: native_metrics(ctrl["variant"], ctrl["seed"], k) for k in ("hbnu", "legacy")} if ctrl and ctrl in done else {"hbnu": None, "legacy": None}
    crr = recall_report(f"{RUN_PREFIX}{ctrl['variant']}-s{ctrl['seed']}") if ctrl and ctrl in done else None
    parts = []
    for data in ("hbnu", "legacy"):
        rows, rows2, rc = [], [], {}
        rows3, rc3, gt_px = [], {}, {}
        b = cm[data]
        brr = crr
        for r in runs:
            if r not in done:
                continue
            m = native_metrics(r["variant"], r["seed"], data)
            rr = recall_report(f"{RUN_PREFIX}{r['variant']}-s{r['seed']}")
            if m is None:
                continue
            is_c = ctrl is not None and r is ctrl
            if is_c or b is None:
                delta = ""
            else:
                dv = m["defect_miou"] - b["defect_miou"]
                delta = f"<b>{dv:+.3f}</b>" if abs(dv) >= THRESHOLD else f"{dv:+.3f}"
            cells = [esc(r["label"]), f3(m["defect_miou"]), delta]
            for c in range(2, 10):
                v = m["iou"][c]
                cells.append("—" if (v is None or v != v or c not in m["defect_classes"]) else f"{v:.3f}")

            def dcell(key, nd=2):
                v, bv = _m(rr, data, key), _m(brr, data, key)
                if v is None:
                    return "—"
                if is_c or bv is None:
                    return f"{v:.{nd}f}"
                return f"{v:.{nd}f} <span class=\"dl\">({v - bv:+.{nd}f})</span>"
            cells2 = [esc(r["label"]), dcell("precision"), dcell("recall"), dcell("f2"), dcell("precision_tol"), dcell("recall_tol"), dcell("obj_recall"), dcell("obj_recall_any"),
                      dcell("false_alarm_obj20_per_layer", 0)]
            pc = None
            try:
                pc = rr["data"][data]["taus"]["0"]["per_class"]
            except Exception:
                pass
            if pc:
                tot_p, tot_g = sum(pc[c]["pred_px"] for c in DEFECTS), sum(pc[c]["gt_px"] for c in DEFECTS)
                cells3 = [esc(r["label"]), f"{tot_p / 1e6:.2f} M", f"{tot_p / max(tot_g, 1):.2f}"]
                for c in DEFECTS:
                    q = pc[c]
                    cells3.append("—" if q["gt_px"] < 1000 else f'{q["pred_px"] / q["gt_px"]:.2f}')
                if is_c:
                    rc3[len(rows3)] = "base"
                rows3.append(cells3)
                gt_px = {c: pc[c]["gt_px"] for c in DEFECTS}
            if is_c:
                rc[len(rows)] = "base"
            rows.append(cells)
            rows2.append(cells2)
        hdr = ["실행", "결함 mIoU", "Δ 대조군"] + DEFECTS
        hdr2 = ["실행", "정밀도", "재현율", "F2", "정밀도 ±3px", "재현율 ±3px", "객체 재현율", "객체 (아무 결함)", "헛짚음 / 장"]
        parts.append(f"<h4>{DATA_TITLE[data]} — 결함 mIoU 와 클래스별 IoU (원본 해상도)</h4>" + table(hdr, rows, num=set(range(1, len(hdr))), row_class=rc, runs=True)
                     + f"<h4>{DATA_TITLE[data]} — 재현율 쪽 (τ = 0, 괄호는 대조군과의 차이. ±3px = 경계 3 화소를 봐준 값, 객체 (아무 결함) = 클래스가 달라도 결함으로 짚은 객체의 몫, 헛짚음 / 장 = 레이어당 헛짚은 객체 수)</h4>" + table(hdr2, rows2, num=set(range(1, len(hdr2))), row_class=rc, runs=True)
                     + (f"<h4>{DATA_TITLE[data]} — 칠한 양 (τ = 0. 예측한 결함 화소 ÷ 정답의 결함 화소 — 1 보다 크면 정답보다 넓게 칠한 것. 정답이 1,000 화소에 못 미치는 클래스는 —)</h4>"
                        + table(["실행", "칠한 결함 화소", "÷ 정답"] + DEFECTS, rows3, num=set(range(1, 11)), row_class=rc3, runs=True)
                        + '<p class="note">정답의 결함 화소: ' + " · ".join(f"{c} {gt_px[c]:,}" for c in DEFECTS) + ".</p>" if rows3 else ""))
    # ── 막대 · 곡선
    figs = []
    for data in ("hbnu", "legacy"):
        bars = []
        for r in runs:
            m = native_metrics(r["variant"], r["seed"], data) if r in done else None
            bars.append((r["short"], None if m is None else m["defect_miou"]))
        ref = cm[data]["defect_miou"] if cm[data] else None
        c43 = next((r for r in runs if r.get("role") == "control_s43"), None)
        m43 = native_metrics(c43["variant"], c43["seed"], data) if c43 and c43 in done else None
        band = (ref, m43["defect_miou"]) if (ref is not None and m43) else None
        sub = "결함 mIoU · 원본 해상도 · 본 적 없는 레이어. 점선 = 같은 조건의 대조군 (seed 42)" + (" · 옅은 띠 = 대조군의 두 seed 사이 — 이 안쪽의 차이는 흔들림과 가를 수 없다" if band else "")
        figs.append(figure(DATA_TITLE[data], sub, [], chart_bars(bars, ref, "대조군", DATA_TITLE[data], band=band)))
    charts = '<div class="two">' + "".join(figs) + "</div>"
    main4 = [r for r in runs if r.get("factorial")]
    curves = ""
    ser = {"hbnu": [], "legacy": []}
    for i, r in enumerate(main4, start=1):
        rr = recall_report(f"{RUN_PREFIX}{r['variant']}-s{r['seed']}") if r in done else None
        if rr:
            for k in ("hbnu", "legacy"):
                ser[k].append((i, r["short"], rr["data"][k]["taus"]))
    if ser["hbnu"]:
        lg = [(f"c{i}", "line", r["short"]) for i, r in enumerate(main4, start=1) if any(s[0] == i for s in ser["hbnu"])]
        curves = ("<h4>같은 재현율에서 견준다 — τ 를 옮기며 그린 곡선</h4><p>모델마다 칠하는 양이 달라서 τ = 0 한 점만 견주면 '더 칠해서 재현율이 오른 것' 과 '모델이 나아진 것' 이 섞인다. "
                  "곡선 전체가 오른쪽 위로 나가야 나아진 것이다.</p><div class=\"two\">"
                  + "".join(figure(DATA_TITLE[k], "큰 점이 τ = 0", lg, chart_pr_curve(ser[k], DATA_TITLE[k])) for k in ("hbnu", "legacy")) + "</div>")
    # ── 판정 문장
    verdict = []
    by_role = {r.get("role"): r for r in runs}

    def cmp(a_role, b_role, what):
        a, b = by_role.get(a_role), by_role.get(b_role)
        if not a or not b or a not in done or b not in done:
            return
        bits = []
        for data in ("hbnu", "legacy"):
            ma, mb = native_metrics(a["variant"], a["seed"], data), native_metrics(b["variant"], b["seed"], data)
            ra, rb = recall_report(f"{RUN_PREFIX}{a['variant']}-s{a['seed']}"), recall_report(f"{RUN_PREFIX}{b['variant']}-s{b['seed']}")
            if not ma or not mb:
                continue
            dv = ma["defect_miou"] - mb["defect_miou"]
            word = "올랐다" if dv >= THRESHOLD else ("내렸다" if dv <= -THRESHOLD else "문턱 안이다")
            dr = None if _m(ra, data, "recall") is None or _m(rb, data, "recall") is None else _m(ra, data, "recall") - _m(rb, data, "recall")
            do = None if _m(ra, data, "obj_recall_any") is None or _m(rb, data, "obj_recall_any") is None else _m(ra, data, "obj_recall_any") - _m(rb, data, "obj_recall_any")
            bits.append(f"{DATA_SHORT[data]} 에서 결함 mIoU {mb['defect_miou']:.3f} → {ma['defect_miou']:.3f} ({dv:+.3f}, {word}) · 재현율 {signed(dr, 2)} · 객체 재현율 (아무 결함) {signed(do, 2)}")
        if bits:
            verdict.append(f"<li><b>{what}</b> — " + "; ".join(bits) + ".</li>")

    cmp("loss", "control", "CE + Tversky 의 몫 (얼린 백본: CE + Tversky − 가중 CE)")
    cmp("soma", "control", "SoMA 의 몫 (가중 CE: SoMA − 얼린 백본)")
    cmp("soma+loss", "control", "둘 다 (SoMA + CE + Tversky − 대조군)")
    cmp("soma+loss", "soma", "SoMA 위에서의 CE + Tversky 의 몫")
    cmp("loss2", "control", "CE + Lovász 의 몫 (얼린 백본)")
    cmp("control_s43", "control", "seed 의 흔들림 (같은 대조군을 seed 43 으로 — 이 크기의 차이는 효과로 읽지 않는다)")
    cmp("loss_s43", "control_s43", "CE + Tversky 의 몫을 seed 43 에서 다시 (얼린 백본, 둘 다 seed 43)")
    v = ""
    if verdict:
        noise = ""
        c43 = by_role.get("control_s43")
        if ctrl and c43 and ctrl in done and c43 in done:
            dd = []
            for data in ("hbnu", "legacy"):
                a43, a42 = native_metrics(c43["variant"], c43["seed"], data), native_metrics(ctrl["variant"], ctrl["seed"], data)
                if a43 and a42:
                    dd.append(f"{DATA_SHORT[data]} {abs(a43['defect_miou'] - a42['defect_miou']):.3f}")
            noise = (" <b>같은 대조군을 seed 만 바꿔도 결함 mIoU 가 " + " · ".join(dd) + " 움직였다 — '올랐다 · 내렸다' 는 문턱만 본 말이고, 이 크기 안쪽의 차이는 효과로 읽지 않는다.</b>") if dd else ""
        v = ("<h4>자동으로 쓴 요약</h4><ul>" + "".join(verdict) + f"</ul><p class=\"note\">문턱 ±{THRESHOLD} 는 v9 의 비교가 쓴 값이다. fold 하나 · seed 하나의 비교는 잠정이다.{noise} "
             "이 문장들은 채점 파일에서 스크립트가 만든 것이고, 해석은 위의 '읽는 법' 에 따로 썼다.</p>")
    info_rows = []
    for r in runs:
        if r not in done:
            continue
        res = st[(r["variant"], r["seed"])]["result"] or {}
        info_rows.append([esc(r["label"]), f'<code>{RUN_PREFIX}{esc(r["variant"])}-s{r["seed"]}</code>', str(res.get("steps", "")), f3(res.get("wall_minutes"), 0),
                          f3((res.get("soma_drift_final") or {}).get("mean"), 4)])
    info = "<h4>실행 정보</h4>" + table(["실행", "run", "step", "시간 (분)", "백본이 움직인 정도 ‖ΔW‖/‖W‖"], info_rows, num={2, 3, 4})
    return {"status_block": status, "results_block": v + charts + "".join(parts) + curves + info,
            "glance_runs": f"띄운 실행 {len(runs)} 개 가운데 {len(done)} 개가 끝났다" + (f" (실패 {n_fail})" if n_fail else "") + "."}


BREAK_KEY = {"control": "ctl42", "control_s43": "ctl43", "loss": "tv42", "loss_s43": "tv43", "loss2": "lov42", "soma": "soma", "soma+loss": "somatv"}


def block_breakdown(ctx: dict) -> dict:
    """차이가 어디서 오는가 — sj_V2 의 figures/code/overnight_check_2026-12-19/breakdown.json (혼동 행렬에서 다시 센 값)."""
    bd = load_json(SJ2_FIG / "code" / "overnight_check_2026-12-19" / "breakdown.json")
    plan = load_json(HERE / "launch_plan.json")
    if not bd or not plan:
        return {"breakdown_block": '<p class="note">아직 없다.</p>', "key_table": ""}
    runs = [r for r in plan["runs"] if BREAK_KEY.get(r.get("role")) in bd.get("hbnu", {})]
    if not runs:
        return {"breakdown_block": '<p class="note">아직 없다.</p>', "key_table": ""}
    key = lambda r: BREAK_KEY[r["role"]]
    # ── 막대: IS · PS 를 합쳐 센 결함 mIoU
    figs = []
    for data in ("hbnu", "legacy"):
        d = bd[data]
        bars = [(r["short"], d[key(r)]["merged_miou"]) for r in runs]
        ref = d.get("ctl42", {}).get("merged_miou")
        band = (ref, d["ctl43"]["merged_miou"]) if ref is not None and "ctl43" in d else None
        figs.append(figure(DATA_TITLE[data], "IS 와 PS 를 한 클래스로 보고 다시 센 결함 mIoU · 원본 해상도. 점선 = 대조군 (seed 42) · 옅은 띠 = 대조군의 두 seed 사이",
                           [], chart_bars(bars, ref, "대조군", DATA_TITLE[data] + " — IS · PS 를 합쳐 센 값", band=band)))
    out = ['<div class="two">' + "".join(figs) + "</div>"]
    # ── 표: IS ↔ PS
    for data in ("hbnu", "legacy"):
        d = bd[data]
        rows, rc = [], {}
        for r in runs:
            x = d[key(r)]
            if r.get("role") == "control":
                rc[len(rows)] = "base"
            rows.append([esc(r["label"]), f3(x["defect_miou"]), f3(x["is_iou"]), f3(x["ps_iou"]), f'{x["ps_as_is"]:.2f}', f'{x["is_as_ps"]:.2f}', f3(x["union_iou"]),
                         f"<b>{x['merged_miou']:.3f}</b>", f3(x.get("miou_no_isps"))])
        hdr = ["실행", "결함<br>mIoU", "IS<br>IoU", "PS<br>IoU", "PS 를 IS<br>라 함", "IS 를 PS<br>라 함", "IS ∪ PS<br>의 IoU", "IS · PS 를 합쳐 센<br>결함 mIoU", "IS · PS 를 둘 다 뺀<br>결함 mIoU"]
        out.append(f"<h4>{DATA_TITLE[data]} — IS 와 PS 가 서로 바뀌는 정도</h4>" + table(hdr, rows, num=set(range(1, len(hdr))), row_class=rc, runs=True))
    out.append('<p class="note">"PS 를 IS 라 함" = 정답이 PS 인 화소 가운데 모델이 IS 라 한 몫. 합쳐 센 값은 두 클래스를 하나로 보고 나머지 결함과 평균한 것이다 '
               "(정답이 1,000 화소에 못 미치는 HBNU 의 DB 는 뺐다 — 그래서 여덟 클래스의 결함 mIoU 와 분모가 다르다). \'둘 다 뺀 값\' 은 IS · PS 를 평균에서 빼고 나머지 결함만 본 것이다.</p>")
    # ── 표: 기존 GT 의 소스마다
    g = bd.get("legacy_by_group") or {}
    if g:
        srcs = list(next(iter(g.values())).keys())
        hdr = ["소스 (장비)"] + [esc(r["short"]) for r in runs]
        rows = []
        for s_ in srcs:
            rows.append([esc(s_)] + ["—" if g[key(r)].get(s_) is None else f"{g[key(r)][s_]:.3f}" for r in runs])
        out.append("<h4>기존 GT 검증 22 장 — 소스 (장비) 마다의 결함 mIoU</h4>" + table(hdr, rows, num=set(range(1, len(hdr)))))
    # ── 표: 1036²
    rz = bd.get("resized") or {}
    if rz:
        rows, rc = [], {}
        for r in runs:
            v = rz.get(key(r))
            if not v:
                continue
            if r.get("role") == "control":
                rc[len(rows)] = "base"
            rows.append([esc(r["label"])] + ["—" if q is None else f"{q:.3f}" for q in v])
        out.append("<h4>1036² 로 줄여 채점한 값 (원본 해상도와 같은 방향인가)</h4>"
                   + table(["실행", "HBNU 43 — 원본 해상도", "HBNU 43 — 1036²", "기존 GT 22 — 원본 해상도", "기존 GT 22 — 1036²"], rows, num={1, 2, 3, 4}, row_class=rc, runs=True))
    # ── 핵심 표 (한눈에 · 결과의 맨 위에 같이 쓴다) — 대조군 둘을 먼저, 손실, SoMA 의 순서로
    rz = bd.get("resized") or {}
    order = ["control", "control_s43", "loss", "loss_s43", "loss2", "soma", "soma+loss"]
    kruns = sorted(runs, key=lambda r: order.index(r["role"]) if r.get("role") in order else 99)
    krows, krc = [], {}
    for r in kruns:
        k = key(r)
        rr = recall_report(f"{RUN_PREFIX}{r['variant']}-s{r['seed']}")
        res = run_status(r["variant"], r["seed"]).get("result") or {}
        v = rz.get(k) or [None] * 4
        wm = res.get("wall_minutes")
        if r.get("role") in ("control", "control_s43"):
            krc[len(krows)] = "base"

        def two(kk, nd=2):
            a, c = _m(rr, "hbnu", kk), _m(rr, "legacy", kk)
            return "—" if a is None or c is None else f"{a:.{nd}f} · {c:.{nd}f}"
        krows.append([esc(r["label"]), f3(bd["hbnu"][k]["defect_miou"]), f3(bd["hbnu"][k]["merged_miou"]), f3(bd["legacy"][k]["defect_miou"]), f3(v[3]),
                      two("recall"), two("false_alarm_obj20_per_layer", 0), "—" if wm is None else f"{int(wm // 60)}:{int(wm % 60):02d}"])
    khdr = ["실행", "HBNU 43<br>결함 mIoU", "HBNU 43<br>IS · PS 합침", "기존 GT 22<br>결함 mIoU", "기존 GT 22<br>1036²", "재현율<br>HBNU · 기존", "헛짚은 객체 / 장<br>HBNU · 기존", "학습<br>시간 : 분"]
    key_table = table(khdr, krows, num=set(range(1, len(khdr))), row_class=krc, runs=True)
    return {"breakdown_block": "".join(out), "key_table": key_table}


PANEL_DIR = SJ2_FIG / "soma_vs_control_2026-12-19"
PANELS = {
    "panel_legacy": ("legacy_soma_gain.png", "기존 GT 검증 — SoMA 가 가장 많이 오른 다섯 장과 가장 많이 내린 한 장 (맨 아래)",
                     "열: 용융 직후 사진 · 도포 직후 사진 · 사람의 정답 · 대조군 seed 42 · 대조군 seed 43 · SoMA + 가중 CE · SoMA + CE + Tversky. 그림 위의 값은 그 레이어 한 장의 결함 mIoU. "
                     "분홍 = IS · 보라 = PS · 빨강 = RS · 자홍 = Spatter. 첫 줄 (v2021_LPBF): 정답이 PS 인 영역을 대조군은 IS 라 하고 SoMA 는 PS 라 한다"),
    "panel_hbnu": ("hbnu_is_ps.png", "HBNU 검증 — IS + PS 의 정답이 가장 넓은 네 장 (위) · SoMA 가 가장 많이 오른 한 장 · 가장 많이 내린 한 장 (맨 아래)",
                   "열은 위 그림과 같다. <b>첫 줄과 둘째 줄은 같은 공정 PR-2-1111 의 2015 층 · 1992 층이다 — 사진은 거의 같은데 정답이 한 장은 IS (분홍), 한 장은 PS (보라) 다.</b> "
                   "모델은 영역은 찾고, IS 라 부를지 PS 라 부를지가 실행마다 다르다"),
}


def block_panels(ctx: dict) -> dict:
    """대조군과 SoMA 의 예측을 나란히 그린 그림 둘 — sj_V2 의 figures/soma_vs_control_2026-12-19/ 의 PNG 를 site/img/ 로 복사해 끼운다."""
    out = {}
    img = HERE / "site" / "img"
    for key, (name, cap, sub) in PANELS.items():
        src = PANEL_DIR / name
        if not src.is_file():
            out[key] = ""
            continue
        img.mkdir(parents=True, exist_ok=True)
        dst = img / name
        if not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime:
            dst.write_bytes(src.read_bytes())
        out[key] = (f'<figure class="viz"><figcaption><b>{cap}</b><span class="sub">{sub}. 눌러서 크게 본다</span></figcaption>'
                    f'<a href="img/{name}" target="_blank"><img src="img/{name}" alt="{esc(cap)}" style="display:block;width:100%;height:auto;border-radius:6px"></a></figure>')
    return out


# ───────────────────────── 정식 조건의 실행 (SoMA + 가중 CE · GPU 4대 × 4 장) ─────────────────────────
FORMAL_RUN = "vitb14_reg_dpt_dual_sz1036_10cls_sjV1-J-soma-s42"
FORMAL_DIR = SEG / "sj_V1_soma" / "figures" / FORMAL_RUN / "v6" / "cv" / "f0"
BASELINE_DIR = SEG / "v9_staged" / "figures" / BASELINE_RUN / "v6" / "cv" / "f0"
FORMAL_LOG = REPO / "logs" / "sj_V1" / "train_J_soma_s42_formal_2026-12-19.log"
FORMAL_CHECK = SEG / "sj_V1_soma" / "figures" / "code" / "formal_check_2026-12-19" / "formal_vs_J.json"
FORMAL_PANEL_DIR = SEG / "sj_V1_soma" / "figures" / "formal_soma_vs_J_2026-12-19"
FORMAL_PANELS = [
    ("legacy_soma_vs_J.png", "기존 GT 검증 — 정식 조건의 SoMA 가 기준선 J 보다 가장 많이 오른 다섯 장과 가장 많이 내린 한 장 (맨 아래)",
     "열: 용융 직후 사진 · 도포 직후 사진 · 사람의 정답 · 기준선 J · SoMA + 가중 CE. 그림 위의 값은 그 레이어 한 장의 결함 mIoU"),
    ("hbnu_soma_vs_J.png", "HBNU 검증 — IS + PS 의 정답이 가장 넓은 네 장 (위) · SoMA 가 가장 많이 오른 한 장 · 가장 많이 내린 한 장 (맨 아래)",
     "열은 위 그림과 같다. 첫 줄과 둘째 줄은 같은 공정 PR-2-1111 의 두 층이다 (사진은 거의 같고 정답이 한 장은 IS, 한 장은 PS)"),
]


def chart_curve(series: list, title: str, xmax: int = 10000) -> str:
    """학습 중의 검증 곡선. series = [(css 번호, 이름, {step: 값})]."""
    W, H, L, R, T, B = 720, 300, 44, 20, 14, 44
    pw, ph = W - L - R, H - T - B
    vals = [v for _, _, d in series for v in d.values()]
    y1 = max(0.1, math.ceil((max(vals) + 0.02) * 10) / 10) if vals else 0.5
    X = lambda v: L + v / xmax * pw
    Y = lambda v: T + (1 - v / y1) * ph
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">']
    g = 0.0
    while g <= y1 + 1e-6:
        o.append(f'<line class="grid" x1="{L}" x2="{L + pw}" y1="{Y(g):.1f}" y2="{Y(g):.1f}"/><text class="tnum" x="{L - 6}" y="{Y(g) + 4:.1f}" text-anchor="end">{g:.1f}</text>')
        g += 0.1
    for s in range(0, xmax + 1, 2000):
        o.append(f'<line class="grid" x1="{X(s):.1f}" x2="{X(s):.1f}" y1="{T}" y2="{T + ph}"/><text class="tnum" x="{X(s):.1f}" y="{T + ph + 16}" text-anchor="middle">{s:,}</text>')
    o.append(f'<text x="{L + pw / 2:.1f}" y="{H - 6}" text-anchor="middle">학습 step</text>')
    o.append(f'<text x="12" y="{T + ph / 2:.1f}" text-anchor="middle" transform="rotate(-90 12 {T + ph / 2:.1f})">결함 mIoU</text>')
    for n, name, d in series:
        pts = sorted(d.items())
        if not pts:
            continue
        o.append(f'<polyline class="l{n}" points="{" ".join(f"{X(s):.1f},{Y(v):.1f}" for s, v in pts)}"/>')
        for s, v in pts:
            if s % 1000 == 0 or s == pts[-1][0]:
                o.append(f'<circle class="dot f{n}" cx="{X(s):.1f}" cy="{Y(v):.1f}" r="{5 if s == pts[-1][0] else 3}"/>')
            o.append(f'<circle class="hit" cx="{X(s):.1f}" cy="{Y(v):.1f}" r="7" data-tip="{tip(f"{name} · step {s:,}", [[f"s{n}", f"{v:.3f}", "결함 mIoU (학습 중 검증)"]])}"/>')
    o.append("</svg>")
    return "".join(o)


def block_formal(ctx: dict) -> dict:
    """정식 조건의 SoMA + 가중 CE — 상태 · 학습 중의 검증 곡선 (기준선 J 와 같은 step 끼리) · 끝난 뒤의 표와 그림."""
    def curve(d):
        return {int(float(r["step"])): float(r["ema_defect_miou"]) for r in curve_rows(d / "curve.csv")}
    cj, cs = curve(BASELINE_DIR), curve(FORMAL_DIR)
    res = load_json(FORMAL_DIR / "result.json")
    scored = all((FORMAL_DIR / f"val-f0-{x}_native_last" / "metrics.json").is_file() for x in ("hbnu", "legacy"))
    chk = load_json(FORMAL_CHECK) or {}
    done = bool(res and scored and chk.get("formal_soma_done"))
    # ── 상태 ──
    if done:
        status = (f'<p><span class="chip run">끝</span> 10,000 step · {res["wall_minutes"] / 60:.1f} 시간 ({res["train_it_per_s"]:.2f} step/s). '
                  f'채점 · 기준선 J 와의 비교까지 끝났다.</p>')
    elif res:
        status = '<p><span class="chip open">채점 중</span> 학습은 끝났고 본 적 없는 레이어에서 채점하는 중이다.</p>'
    else:
        tail = ""
        try:
            with open(FORMAL_LOG, "rb") as fh:
                fh.seek(0, 2)
                fh.seek(max(0, fh.tell() - 20000))
                tail = fh.read().decode("utf-8", "replace")
        except Exception:
            pass
        ms = STEP_RE.findall(tail)
        if "Traceback (most recent call last)" in tail:
            status = '<p><span class="chip open">멈춤</span> 로그에 오류가 있다 — <code>logs/sj_V1/train_J_soma_s42_formal_2026-12-19.log</code></p>'
        elif ms:
            s, t, ips, eta = ms[-1]
            status = (f'<p><span class="chip run">학습 중</span> step {int(s):,} / {int(t):,} · {ips} step/s · 남은 시간 {esc(eta)} '
                      f'(이 페이지를 만든 때의 값). 끝나면 채점 → 기준선 J 와의 비교 표가 아래에 채워진다.</p>')
        else:
            status = '<p><span class="chip open">대기</span> 아직 학습 기록이 없다.</p>'
    # ── 학습 중의 검증 곡선 ──
    curve_html = ""
    if cj:
        steps = [s for s in sorted(cj) if s % 1000 == 0 or (cs and s == max(cs))]
        rows = [[f"{s:,}", f3(cj.get(s)), f3(cs.get(s)), signed(cs[s] - cj[s]) if s in cs and s in cj else "—"] for s in steps if s in cs or not cs or s % 2000 == 0]
        tbl = table(["step", "기준선 J", "SoMA (정식 조건)", "SoMA − J"], rows, num={0, 1, 2, 3})
        curve_html = figure("학습 중의 검증 — 정식 조건의 SoMA 와 기준선 J 를 같은 step 끼리",
                            "1036² 로 줄인 사진 · 두 검증 몫 (HBNU 43 + 기존 GT 22) 을 합쳐 센 결함 mIoU · EMA 사본. 아래의 원본 해상도 · 데이터별 값과는 다른 값이다 — "
                            "밤사이 실행에서 이 곡선은 최종 결과를 미리 알려 주지 못했다",
                            [("c1", "line", "기준선 J (얼린 백본)"), ("c2", "line", "SoMA + 가중 CE (정식 조건)")],
                            chart_curve([(1, "기준선 J", cj), (2, "SoMA + 가중 CE", cs)], "학습 중의 검증 곡선"), tbl)
    # ── 끝난 뒤의 표 ──
    tbl_html = '<p class="note">(결과 표 — 실행이 끝나고 채점되면 채워진다)</p>'
    glance = ""
    if done:
        dm = chk["defect_miou"]
        d = dm.get("soma_minus_J") or [None] * 4

        def dcell(v):
            if v is None:
                return "—"
            s = signed(v)
            return f"<b>{s}</b>" if abs(v) >= THRESHOLD else s
        rows = [["기준선 J — 얼린 백본 · 가중 CE"] + [f3(v) for v in dm["J"]],
                ["SoMA · 가중 CE (같은 조건)"] + [f3(v) for v in dm["soma"]],
                ["<b>SoMA − J</b>"] + [dcell(v) for v in d]]
        t1 = table(["실행", "HBNU 43 — 원본 해상도", "1036²", "기존 GT 22 — 원본 해상도", "1036²"], rows, num={1, 2, 3, 4}, runs=True)
        glance = t1
        ip, rc = chk.get("is_ps", {}), chk.get("recall", {})
        t2 = ""
        cols2 = (("IS · PS 를 합쳐 센 결함 mIoU", "ip", "merged_miou", 3, True), ("IS · PS 를 뺀 결함 mIoU", "ip", "miou_no_isps", 3, True),
                 ("재현율", "rc", "recall", 2, False), ("정밀도", "rc", "precision", 2, False), ("헛짚은 객체 / 장", "rc", "false_alarm_obj20_per_layer", 0, False))
        for data in ("hbnu", "legacy"):
            src = {"ip": ip.get(data) or {}, "rc": rc.get(data) or {}}
            rows2 = []
            for k, name in (("J", "기준선 J"), ("soma", "SoMA · 가중 CE")):
                rows2.append([name] + [f3((src[w].get(k) or {}).get(key), nd) for _, w, key, nd, _ in cols2])
            diff = ["<b>SoMA − J</b>"]
            for _, w, key, nd, thr in cols2:
                a, b = (src[w].get("J") or {}).get(key), (src[w].get("soma") or {}).get(key)
                if a is None or b is None:
                    diff.append("—")
                else:
                    diff.append(dcell(b - a) if thr else signed(b - a, nd))
            rows2.append(diff)
            t2 += f"<h4>IS · PS 를 달리 센 값과 재현율 쪽 — {DATA_TITLE[data]}</h4>" + table(["실행"] + [c[0] for c in cols2], rows2, num=set(range(1, len(cols2) + 1)), runs=True)
        pc = chk.get("per_class", {})
        t3 = ""
        for data in ("hbnu", "legacy"):
            a, b = (pc.get(data) or {}).get("J"), (pc.get(data) or {}).get("soma")
            if not a or not b:
                continue
            rows3 = [["기준선 J"] + [f3(a[c]) for c in DEFECTS], ["SoMA · 가중 CE"] + [f3(b[c]) for c in DEFECTS],
                     ["<b>SoMA − J</b>"] + [dcell(None if (a[c] is None or b[c] is None) else b[c] - a[c]) for c in DEFECTS]]
            t3 += f"<h4>클래스마다의 IoU — {DATA_TITLE[data]}</h4>" + table(["실행"] + DEFECTS, rows3, num=set(range(1, 9)), runs=True)
        tbl_html = (t1 + f'<p class="note">두 실행은 같은 조건이다 (GPU 4대 × 4 장 · 10,000 step · fold 0 · seed 42 · 사람 GT 만 학습) — 다른 것은 백본뿐이다. '
                    f'<b>seed 하나씩의 비교다</b>: 굵은 값만 문턱 ±{THRESHOLD} 를 넘는다.</p>' + t2 +
                    '<p class="note">"IS · PS 합침" = 두 클래스를 하나로 보고 다시 센 결함 mIoU, "IS · PS 뺌" = 두 클래스를 평균에서 뺀 값. 재현율 · 정밀도 · 헛짚은 객체는 τ = 0 · 결함 여덟 클래스의 평균.</p>' + t3)
    # ── 그림 ──
    panels = ""
    img = HERE / "site" / "img"
    for name, cap, sub in FORMAL_PANELS:
        src = FORMAL_PANEL_DIR / name
        if not src.is_file():
            continue
        img.mkdir(parents=True, exist_ok=True)
        dst = img / f"formal_{name}"
        if not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime:
            dst.write_bytes(src.read_bytes())
        panels += (f'<figure class="viz"><figcaption><b>{cap}</b><span class="sub">{sub}. 눌러서 크게 본다</span></figcaption>'
                   f'<a href="img/formal_{name}" target="_blank"><img src="img/formal_{name}" alt="{esc(cap)}" style="display:block;width:100%;height:auto;border-radius:6px"></a></figure>')
    return {"formal_status": status, "formal_curve": curve_html, "formal_table": tbl_html, "formal_panels": panels, "formal_glance": glance}


# ───────────────────────── sj_V3 제안 — 본 적 없는 공정의 진단 · 선형 탐침 · 지표 ─────────────────────────
V3_DIR = SEG / "sj_V3_unseen_process" / "figures" / "code"
V3_GAP = V3_DIR / "gap_check_2026-12-19"
V3_PROBE = V3_DIR / "backbone_probe_check_2026-12-19"
V3_PANELS = {
    "v3_panel_om": ("gap_panels_om.png", "HBNU 검증 — OM 의 정답 화소가 많은 다섯 장 (기준선 J)",
                    "열: 용융 직후 사진 · 도포 직후 사진 (보기 좋게 밝기를 늘렸다) · 사람의 정답 · 기준선 J 의 예측. 부품을 넓게 덮은 어두운 OM 을 Printed 라 하고, 부품 가장자리의 OM 은 결함으로는 짚되 SE · SP 라 부른다"),
    "v3_panel_rs": ("gap_panels_rs.png", "HBNU 검증 — RS 의 정답 화소가 많은 다섯 장 (기준선 J)",
                    "열은 위 그림과 같다. 정답의 줄이 굵은 띠로 칠해진 레이어와 가늘게 칠해진 레이어가 있다. 모델은 줄의 자리는 찾지만 가늘게 끊어 그리고, 정답에 없는 줄도 그린다"),
}
V3_VARIANTS = [("base", "지금의 방식 (1036² 한 번)"), ("flip4", "뒤집은 네 장의 평균"), ("big", "1568² 로 넣는다"), ("ms", "1036² + 1568² 의 평균"),
               ("tile", "2 × 2 조각으로 잘라 넣는다"), ("tile+base", "조각 + 전체의 평균")]
V3_PROBE_NAMES = [("B-reg (지금의 백본)", "ViT-B/14 + register (지금의 백본)"), ("B (register 없음)", "ViT-B/14 (register 없음)"), ("L (register 없음)", "<b>ViT-L/14</b> (register 없음)"),
                  ("B-reg + 대비 늘림", "ViT-B/14 + register, 사진의 대비를 늘려 넣음"), ("L + 대비 늘림", "ViT-L/14, 대비를 늘려 넣음")]


def chart_fit_unseen(fit: dict, val: dict, title: str) -> str:
    """클래스마다 학습한 레이어의 IoU 와 본 적 없는 레이어의 IoU (dumbbell) + 맨 아래 결함 mIoU."""
    W, L, R, T, rh = 480, 76, 20, 8, 28
    rows = [(c, fit["per_class"][c].get("iou"), val["per_class"][c].get("iou"), val["per_class"][c]) for c in DEFECTS]
    rows.append(("결함 mIoU", fit["mean"]["defect_miou"], val["mean"]["defect_miou"], None))
    H = T + rh * len(rows) + 34
    pw = W - L - R
    X = lambda v: L + v * pw
    o = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">']
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        o.append(f'<line class="{"axis" if g == 0 else "grid"}" x1="{X(g):.1f}" x2="{X(g):.1f}" y1="{T}" y2="{T + rh * len(rows)}"/>')
        o.append(f'<text class="tnum" x="{X(g):.1f}" y="{T + rh * len(rows) + 16}" text-anchor="middle">{g:g}</text>')
    o.append(f'<text x="{L + pw / 2:.1f}" y="{H - 2}" text-anchor="middle">IoU</text>')
    for i, (c, a, b, d) in enumerate(rows):
        y = T + rh * i + rh / 2
        a, b = a or 0.0, b or 0.0
        if d is None:
            o.append(f'<line class="axis" x1="0" x2="{W}" y1="{T + rh * i}" y2="{T + rh * i}"/>')
        bold = ' font-weight="600"' if d is None else ""
        o.append(f'<text class="t1" x="{L - 10}" y="{y + 4:.1f}" text-anchor="end"{bold}>{c}</text>')
        o.append(f'<line class="conn" x1="{X(min(a, b)):.1f}" x2="{X(max(a, b)):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        o.append(f'<circle class="dot f1" cx="{X(a):.1f}" cy="{y:.1f}" r="5"/><circle class="dot f2" cx="{X(b):.1f}" cy="{y:.1f}" r="5"/>')
        rws = [["s1", f"{a:.3f}", "학습한 레이어"], ["s2", f"{b:.3f}", "본 적 없는 레이어"]]
        if d is not None:
            rws += [["", f"{d.get('gt_px', 0):,}", "본 적 없는 쪽의 정답 화소"], ["", f"{f3(d.get('precision'), 2)} · {f3(d.get('recall'), 2)}", "정밀도 · 재현율 (본 적 없는 쪽)"]]
        o.append(f'<rect class="hit" x="0" y="{T + rh * i}" width="{W}" height="{rh}" tabindex="0" data-tip="{tip(c, rws)}"/>')
    o.append("</svg>")
    return "".join(o)


def table_fit_unseen(fit: dict, val: dict) -> str:
    rows = []
    for c in DEFECTS:
        f, v = fit["per_class"][c], val["per_class"][c]
        rows.append([c, f3(f.get("iou")), f3(v.get("iou")), f"{v.get('gt_px', 0):,}", f"{f3(v.get('precision'), 2)} · {f3(v.get('recall'), 2)}"])
    rows.append(["결함 mIoU", f3(fit["mean"]["defect_miou"]), f3(val["mean"]["defect_miou"]), "", ""])
    return table(["클래스", "학습한 레이어", "본 적 없는 레이어", "본 적 없는 쪽의 정답 화소", "정밀도 · 재현율 (본 적 없는 쪽)"], rows, num={1, 2, 3, 4}, row_class={len(rows) - 1: "hl"})


def block_v3(ctx: dict) -> dict:
    """sj_V3 제안의 표 · 그림 — 점검 폴더의 json 에서 읽는다 (없으면 그 자리만 비운다)."""
    out = {k: "" for k in ("v3_gap", "v3_variants", "v3_probe", "v3_metrics", "v3_tau")}
    out.update({k: "" for k in V3_PANELS})
    gap = load_json(V3_GAP / "gap_check.json")
    if gap:
        figs, vt = [], []
        for data, name, nf, nv in (("hbnu", "HBNU", "n_fit", "n_val"), ("legacy", "기존 GT", "n_fit", "n_val")):
            b = gap["data"][data]
            fit, val = b["fit"]["base"], b["val"]["base"]
            figs.append(figure(f"{name} — 학습한 {b[nf]} 장과 본 적 없는 {b[nv]} 장", "기준선 J 의 fold 0 모델 하나 · 원본 해상도 · 클래스별 IoU",
                               [("c1", "dot", "학습한 레이어"), ("c2", "dot", "본 적 없는 레이어")], chart_fit_unseen(fit, val, f"{name} 클래스별 IoU"), table_fit_unseen(fit, val)))
            rows = []
            for key, label in V3_VARIANTS:
                s = b["val"].get(key)
                if s:
                    rows.append([label, f3(s["mean"]["defect_miou"])] + [f3(s["per_class"][c].get("iou"), 2) for c in DEFECTS] + [f3(s["mean"]["false_alarm_obj20_per_layer"], 0)])
            vt.append(f"<h4>{DATA_TITLE[data]}</h4>" + table(["넣는 방법", "결함 mIoU"] + DEFECTS + ["헛짚은 객체 / 장"], rows, num=set(range(1, 11)), row_class={0: "base"}, runs=True))
        out["v3_gap"] = f'<div class="two">{"".join(figs)}</div>'
        out["v3_variants"] = "".join(vt)
    probe = load_json(V3_PROBE / "backbone_probe.json")
    if probe:
        def cell(runs, key):
            return " · ".join(f"{sum(r[key][m] for r in runs) / len(runs):.3f}" for m in ("defect_miou", "merged_miou", "any_iou"))
        j = probe["baseline_J_resized"]
        rows = [["(참고) 기준선 J — decoder 를 학습한 모델", "—"] + [" · ".join(f"{j[d][m]:.3f}" for m in ("defect_miou", "merged_miou", "any_iou")) for d in ("hbnu", "legacy")] + [""]]
        cls = {0: "base"}
        for key, label in V3_PROBE_NAMES:
            c = probe["configs"].get(key)
            if not c:
                continue
            for kind in ("linear", "mlp"):
                runs = c["probes"][kind]
                if key.startswith("L (") :
                    cls[len(rows)] = "hl"
                rows.append([label if kind == "linear" else "", kind, cell(runs, "hbnu_val"), cell(runs, "legacy_val"),
                             f"{sum(r['hbnu_fit']['defect_miou'] for r in runs) / len(runs):.2f} · {sum(r['legacy_fit']['defect_miou'] for r in runs) / len(runs):.2f}"])
        out["v3_probe"] = table(["특징", "탐침", "HBNU 43 장", "기존 GT 22 장", "학습한 레이어 (HBNU · 기존 GT)"],
                                rows, num={2, 3, 4}, row_class=cls, runs=True)
    rm = load_json(V3_GAP / "robust_metrics.json")
    if rm:
        parts = []
        for data in ("hbnu", "legacy"):
            rows, cls = [], {}
            for r in rm["runs"]:
                s = r.get(data)
                if not s:
                    continue
                if r["condition"].startswith("정식"):
                    cls[len(rows)] = "base"
                rows.append([r["name"], r["condition"], f3(s["defect_miou"]), f3(s["merged_miou"]), f3(s["any_iou"]), f"{s['any_precision']:.2f} · {s['any_recall']:.2f}"])
            parts.append(f"<h4>{DATA_TITLE[data]}</h4>" + table(["실행", "조건", "결함 mIoU", "IS · PS 합침", "아무 결함 IoU", "아무 결함의 정밀도 · 재현율"], rows, num={2, 3, 4, 5}, row_class=cls, runs=True))
        out["v3_metrics"] = "".join(parts)
    ta = load_json(V3_GAP / "tau_any_check.json")
    if ta and len(ta.get("runs", [])) >= 9:
        parts = []
        for data in ("hbnu", "legacy"):
            rows, cls = [], {}
            for r in ta["runs"]:
                d = r[data]
                z = d["0"]
                tb, b = max(d.items(), key=lambda kv: kv[1]["any_iou"])
                if r["condition"] == "정식":
                    cls[len(rows)] = "base"
                rows.append([r["name"], r["condition"], f"{z['any_iou']:.3f}", f"{z['any_precision']:.2f} · {z['any_recall']:.2f}",
                             f"{b['any_iou']:.3f}", tau_label(tb), f"{b['any_precision']:.2f} · {b['any_recall']:.2f}"])
            parts.append(f"<h4>{DATA_TITLE[data]}</h4>" + table(["실행", "조건", "τ = 0 의 아무 결함 IoU", "정밀도 · 재현율", "τ 를 고른 아무 결함 IoU", "그 τ", "정밀도 · 재현율"],
                                                               rows, num={2, 3, 4, 5, 6}, row_class=cls, runs=True))
        out["v3_tau"] = "".join(parts)
    img = HERE / "site" / "img"
    for key, (name, cap, sub) in V3_PANELS.items():
        src = V3_GAP / name
        if not src.is_file():
            continue
        img.mkdir(parents=True, exist_ok=True)
        dst = img / name
        if not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime:
            dst.write_bytes(src.read_bytes())
        out[key] = (f'<figure class="viz"><figcaption><b>{cap}</b><span class="sub">{sub}. 눌러서 크게 본다</span></figcaption>'
                    f'<a href="img/{name}" target="_blank"><img src="img/{name}" alt="{esc(cap)}" style="display:block;width:100%;height:auto;border-radius:6px"></a></figure>')
    return out


# ───────────────────────── sj_V3 의 실행 (ViT-L · 공정 보정) 과 병목 분석 ─────────────────────────

V3_BN = V3_DIR / "bottleneck_check_2026-12-20"
V3_RR = V3_DIR / "round_results_2026-12-20"
V3RUN_LABELS = {"J": "기준선 J (ViT-B)", "B": "<b>B</b> — ViT-L", "D": "<b>D</b> — 14 장을 넣고 처음부터", "F": "<b>F</b> — J 에서 이어 14 장만 짧게"}
V3RUN_SETS = [("hbnu43", "HBNU 검증 43 장 (15 공정 — 전부 본 적 없는 공정)"), ("legacy22", "기존 GT 검증 22 장 (8 소스)"),
              ("seenproc23", "앞 레이어에 라벨을 준 9 공정의 남은 23 장"), ("unseenproc6", "대조 — 라벨을 주지 않은 6 공정의 6 장")]
V3RUN_PANELS = {"v3run_panel_om": (V3_BN / "om_sheet_val.png", "OM 이 많은 본 적 없는 레이어 여섯 장 — 용융 직후 · 도포 직후 · 정답 · 기준선 J",
                                   "정답의 빨강 = OM · 초록 = SE · 회색 = Printed · 주황 = SP · 자홍 = RS. 위에서 셋째 · 넷째 (PR-2-1367 · 1369) 는 정답이 OM 인 모서리 띠를 J 가 SE 로 칠한다"),
                "v3run_panel_rs": (V3_GAP / "gap_panels_rs.png", "RS 가 많은 본 적 없는 레이어 다섯 장 — 정답은 굵은 띠, 기준선 J 는 같은 높이의 가는 선",
                                   "J 는 줄의 자리를 대부분 찾는다 (띠 178 개 가운데 147 개). 화소 IoU 가 낮은 것은 굵기와 끊김, 그리고 정답에 없는 줄 때문이다")}
D_SEEN = "<b>{:.3f}</b>"


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def block_v3run(ctx: dict) -> dict:
    keys = ("v3run_results", "v3run_budget", "v3run_noise", "v3run_om_layers", "v3run_probes", "v3run_curve", "v3run_calib_probe", "v3run_super", "v3run_logit_calib")
    out = {k: "" for k in keys}
    out.update({k: "" for k in V3RUN_PANELS})
    ABB = ["IS", "PS", "RS", "RH", "SE", "SP", "OM", "DB"]

    # ── 정식 실행의 짝 비교 ──
    pr = load_json(V3_RR / "paired_results.json")
    if pr:
        parts = []
        for sname, title in V3RUN_SETS:
            rows_d = pr["sets"].get(sname) or {}
            if not rows_d:
                continue
            rows, cls = [], {}
            for n in ("J", "B", "D", "F"):
                r = rows_d.get(n)
                if r is None:
                    continue
                v = r.get("vs_J")
                merged = f"{r['merged_miou']:.3f}"
                if v is None:
                    d1 = up = "—"
                else:
                    a_, b_ = v["defect_miou"], v["merged_miou"]
                    sig = a_["p05"] > 0 or a_["p95"] < 0
                    d1 = (f"<b>{a_['diff']:+.3f}</b>" if sig else f"{a_['diff']:+.3f}") + f" ({a_['p05']:+.3f} – {a_['p95']:+.3f})"
                    up = f"{v['groups_better'][0]} / {v['groups_better'][1]}"
                    merged += f" ({b_['diff']:+.3f})"
                    if sig:
                        cls[len(rows)] = "hl"
                rows.append([V3RUN_LABELS.get(n, n), f"<b>{r['defect_miou']:.3f}</b>", d1, up, merged, f"{r['any_iou']:.2f} → {r['any_best']:.2f}"]
                            + ["—" if r["per_class"][c] is None else f"{r['per_class'][c]:.2f}" for c in ABB])
            parts.append(f"<h4>{title}</h4>" + table(["실행", "결함 mIoU", "J 와의 차이 (90% 구간)", "오른 공정", "IS·PS 합침", "아무 결함"] + ABB,
                                                   rows, num=set(range(1, 14)), row_class=cls, runs=True))
        out["v3run_results"] = "".join(parts)

    # ── 오류의 몫 ──
    eb = load_json(V3_BN / "error_budget.json")
    if eb:
        figs, rows = [], []
        names = [("지금", "지금"), ("이름", "종류를 틀린 것만 없앰"), ("놓침", "놓친 것만 없앰"), ("경보", "헛짚은 것만 없앰"), ("이름 + 놓침", "종류 + 놓침"), ("이름 + 경보", "종류 + 헛짚음"), ("놓침 + 경보", "놓침 + 헛짚음")]
        for data, title in (("hbnu", "HBNU 의 본 적 없는 43 장"), ("legacy", "기존 GT 의 본 적 없는 22 장")):
            b = eb["data"][data]
            e = b["error_px_share"]
            bars = [(lab, b["budget"][k]["miou8"]) for k, lab in names]
            trows = [[lab, f"{b['budget'][k]['miou8']:.3f}"] + [f3(b["budget"][k]["per_class"].get(a), 2) for a in ABB] for k, lab in names]
            figs.append(figure(f"{title} — 한 종류의 오류만 없앴을 때의 결함 mIoU",
                               f"결함 화소 가운데 맞힌 것 {e['correct']:.0%} · 종류를 틀린 것 {e['naming']:.0%} · 놓친 것 {e['miss']:.0%}. 정상을 결함이라 한 화소는 결함 화소의 {e['alarm_vs_defect_gt']:.2f} 배",
                               [], chart_bars(bars, b["miou8"], "지금", title + " 오류를 하나씩 없앤 점수", vmax=1.0), table(["없앤 오류", "결함 mIoU"] + ABB, trows, num=set(range(1, 10)))))
            bs = b["bootstrap_over_groups"]
            lo = b["leave_one_layer_out"]
            rows.append([title, f"{b['miou8']:.3f}", f"{bs['miou8']['p05']:.3f} – {bs['miou8']['p95']:.3f}", f"{bs['miou8']['sd']:.3f}", f"{lo['max_abs']:.3f}", f"{lo['top5'][0][0]} ({lo['top5'][0][1]:+.3f})"])
        out["v3run_budget"] = '<div class="two">' + "".join(figs) + "</div>"
        out["v3run_noise"] = table(["검증 묶음", "결함 mIoU", "공정을 다시 뽑은 5 – 95%", "표준편차", "레이어 한 장을 뺐을 때의 최대 변화", "그 레이어"], rows, num={1, 2, 3, 4})

    sup = load_json(V3_BN / "superclass_metrics.json")
    if sup:
        rows = []
        for key, title in (("hbnu_val", "HBNU 의 본 적 없는 43 장"), ("legacy_val", "기존 GT 의 본 적 없는 22 장"), ("hbnu_fit", "HBNU 의 학습한 156 장")):
            s = sup.get(key)
            if s:
                rows.append([title] + [f"{s[k][0]:.3f}" for k in ("strict", "IS+PS", "IS+PS, SE+OM", "4 super")])
        out["v3run_super"] = table(["묶음", "따로 (화소 200 이상인 클래스)", "IS + PS 를 하나로", "+ SE + OM 을 하나로", "네 묶음 (분말 덮임 · 리코터 줄 · 부품 위 · 조각)"], rows, num={1, 2, 3, 4})

    # ── OM: 검증 레이어마다 J 가 무엇이라 했나 ──
    ex = load_json(V3_BN / "om_vs_se_exposure.json")
    if ex:
        val = sorted([r for r in ex["rows"] if r["split"] == "val" and "j_om_as" in r], key=lambda r: -r["px"]["OM"])
        rows = []
        kname = {"OM": "OM (맞음)", "SE": "SE", "Printed": "Printed (놓침)", "SP": "SP", "Powder": "Powder (놓침)"}
        for r in val:
            j = r["j_om_as"]
            top = max(j, key=j.get)
            rows.append([r["key"], f"{r['px']['OM']:,}", f"<b>{kname[top]}</b>"] + [f"{j[k]:.2f}" for k in ("OM", "SE", "Printed", "SP", "Powder")])
        out["v3run_om_layers"] = table(["레이어", "OM 화소", "J 가 가장 많이 부른 것", "OM", "SE", "Printed", "SP", "Powder"], rows, num={1, 3, 4, 5, 6, 7})

    # ── 탐침으로 거른 것 ──
    rows = []
    fn = load_json(V3_BN / "feature_norm_probe.json")
    if fn:
        for how, lab in (("none", "특징 그대로 (기준)"), ("layer", "레이어 (사진) 마다 표준화"), ("process", "공정마다 표준화")):
            runs = fn["variants"].get(how, {}).get("mlp") or []
            if runs:
                rows.append(["표준화", lab, f3(_mean([r["hbnu_val"]["defect_miou"] for r in runs])), f3(_mean([r["hbnu_val"]["any_iou"] for r in runs])), f3(_mean([r["legacy_val"]["defect_miou"] for r in runs]))])
    nr = load_json(V3_BN / "nn_residual_probe.json")
    if nr:
        for how, lab in (("f", "특징 그대로 (기준 — 학습 토큰 40%)"), ("f ⊕ g_self", "+ 같은 사진의 가장 닮은 토큰을 뺀 잔차"), ("f ⊕ g_normal", "+ 정상이라 확신한 토큰 가운데 가장 닮은 것을 뺀 잔차")):
            runs = nr["variants"].get(how, {}).get("mlp") or []
            if runs:
                rows.append(["잔차 특징 (AD 식)", lab, f3(_mean([r["hbnu_val"]["defect_miou"] for r in runs])), f3(_mean([r["hbnu_val"]["any_iou"] for r in runs])), f3(_mean([r["legacy_val"]["defect_miou"] for r in runs]))])
    if rows:
        out["v3run_probes"] = table(["시험", "특징", "HBNU 43 장: 결함 mIoU", "아무 결함 IoU", "기존 GT 22 장: 결함 mIoU"], rows, num={2, 3, 4})

    pc = load_json(V3_BN / "process_curve_probe.json")
    if pc:
        names, rows = [], []
        for r in pc["runs"]:
            if r["name"] not in names:
                names.append(r["name"])
        lab = {"procs 0%": "HBNU 없음 (기존 GT 만)", "procs 25%": "공정의 25%", "procs 50%": "공정의 50%", "procs 75%": "공정의 75%", "procs 100%": "공정 전부", "1 / proc": "공정 전부에서 한 장씩", "procs 34%": "공정의 34% (레이어 수가 위와 비슷)"}
        for n in names:
            rs = [r for r in pc["runs"] if r["name"] == n]
            xs = [r["hbnu_val"]["defect_miou"] for r in rs]
            rows.append([lab.get(n, n), f"{_mean([r['n_proc'] for r in rs]):.0f}", f"{_mean([r['n_hbnu_layers'] for r in rs]):.0f}",
                         f"<b>{_mean(xs):.3f}</b>" + (f" ({min(xs):.3f} – {max(xs):.3f})" if len(xs) > 1 else ""), f3(_mean([r["hbnu_val"]["merged_miou"] for r in rs]))]
                        + [f3(_mean([r["hbnu_val"]["per_class"][a] for r in rs]), 2) for a in ("IS", "PS", "RS", "SE", "SP", "OM")])
        out["v3run_curve"] = table(["학습에 넣은 HBNU", "공정", "레이어", "HBNU 43 장: 결함 mIoU (공정을 뽑는 seed 의 범위)", "IS · PS 합침", "IS", "PS", "RS", "SE", "SP", "OM"], rows, num=set(range(1, 11)))

    cp = load_json(V3_BN / "calib_probe.json")
    if cp:
        rows = []
        lab = {"probe-J": "라벨 없이 (기준)", "probe-D": "라벨 있는 14 장을 넣고 다시 학습", "kNN-mem (k=5)": "학습 없이 — 그 장의 토큰을 기억해 닮은 것의 라벨을 옮긴다", "probe-J × kNN-mem (k=5)": "기준 × 기억"}
        for m, l in lab.items():
            d = cp["methods"].get(m, {})
            a, b = d.get("hbnu-seenproc"), d.get("hbnu-unseenproc")
            if a:
                rows.append([l, f"<b>{a['defect_miou']:.3f}</b>", f"{a['merged_miou']:.3f}", f3(a["per_class"].get("OM"), 2), f3(a["per_class"].get("SP"), 2), "—" if not b else f"{b['defect_miou']:.3f}"])
        out["v3run_calib_probe"] = table(["탐침", "같은 공정의 남은 23 장: 결함 mIoU", "IS · PS 합침", "OM", "SP", "대조 6 장: 결함 mIoU"], rows, num={1, 2, 3, 4, 5})

    lc = load_json(V3_RR / "logit_calib.json")
    if lc:
        V = lc["variants"]
        lams = [f"{x:g}" for x in lc["lambdas"]]

        def rng_(kind, key, sub="seenproc"):
            xs = [V[f"{kind} λ={l}"][sub][key] for l in lams if f"{kind} λ={l}" in V and sub in V[f"{kind} λ={l}"]]
            return "—" if not xs else (f"{xs[0]:.3f}" if max(xs) - min(xs) < 5e-4 else f"{min(xs):.3f} – {max(xs):.3f}")

        def wins_(kind):
            xs = [V[f"{kind} λ={l}"]["processes_better"] for l in lams]
            return f"{min(xs)} – {max(xs)} / 9" if min(xs) != max(xs) else f"{xs[0]} / 9"
        b0 = V["none"]
        rows = [["기준선 J 그대로", f"<b>{b0['seenproc']['defect_miou']:.3f}</b>", f"{b0['seenproc']['merged_miou']:.3f}", f"{b0['seenproc']['any_iou']:.3f}", "—", f"{b0['control']['defect_miou']:.3f}"]]
        for kind, lab in (("bias", "그 공정의 앞 레이어에서 클래스마다 더할 값 (10 개) 만 맞춘다"), ("affine", "그 공정의 앞 레이어에서 클래스끼리 섞는 행렬 (110 개) 을 맞춘다"),
                          ("pooled bias", "공정을 가리지 않고 14 장 전부로 더할 값 하나"), ("oracle bias", "(위쪽 끝) 채점할 레이어 자신에서 더할 값을 맞춘다"), ("oracle affine", "(위쪽 끝) 채점할 레이어 자신에서 행렬을 맞춘다")):
            rows.append([lab, f"<b>{rng_(kind, 'defect_miou')}</b>", rng_(kind, "merged_miou"), rng_(kind, "any_iou"), wins_(kind), rng_(kind, "defect_miou", "control") if kind == "pooled bias" else "—"])
        out["v3run_logit_calib"] = table(["다시 학습하지 않는 보정 (λ 셋의 범위)", "같은 공정의 남은 23 장: 결함 mIoU", "IS · PS 합침", "아무 결함 IoU", "오른 공정", "대조 6 장"], rows, num={1, 2, 3, 4, 5})

    # 손으로 쓴 조각 (결론 · 판단 · 걸린 시간) — fragments/v3run_*.html
    for key in ("v3run_conclusion", "v3run_time_b", "v3run_time_d", "v3run_row_f", "v3run_judge_a1"):
        f = HERE / "fragments" / f"{key}.html"
        out[key] = f.read_text(encoding="utf-8").strip() if f.is_file() else ("" if key == "v3run_row_f" else "—")

    img = HERE / "site" / "img"
    for key, (src, cap, sub) in V3RUN_PANELS.items():
        if not src.is_file():
            continue
        img.mkdir(parents=True, exist_ok=True)
        dst = img / src.name
        if not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime:
            dst.write_bytes(src.read_bytes())
        out[key] = (f'<figure class="viz"><figcaption><b>{cap}</b><span class="sub">{sub}. 눌러서 크게 본다</span></figcaption>'
                    f'<a href="img/{src.name}" target="_blank"><img src="img/{src.name}" alt="{esc(cap)}" style="display:block;width:100%;height:auto;border-radius:6px"></a></figure>')
    return out


# ───────────────────────── 조립 ─────────────────────────
def main():
    ctx: dict = {}
    blocks = {"chart_class_share": figure("클래스별 화소의 몫 — 가장 흔한 클래스와 가장 드문 클래스가 약 5,000 배 차이 난다", "사람 GT 두 데이터셋의 라벨을 원본 해상도에서 전부 센 값",
                                           [("c1", "dot", "기존 GT (125 장)"), ("c2", "dot", "HBNU (199 장)")], chart_class_share(), table_class_share())}
    for fn in (block_baseline, block_pilot, block_results, block_breakdown, block_panels, block_formal, block_v3, block_v3run):
        try:
            blocks.update(fn(ctx))
        except Exception:
            err = esc(traceback.format_exc()[-600:])
            print(f"[page] {fn.__name__} 실패:\n{traceback.format_exc()}")
            blocks[f"error_{fn.__name__}"] = err
    built = datetime.now().strftime("%Y-%m-%d %H:%M") + " KST"
    blocks["built"] = built
    body, toc = [], []
    for p in sorted((HERE / "sections").glob("*.html")):
        text = p.read_text(encoding="utf-8")
        m = re.match(r"\s*<!--\s*title:\s*(.*?)\s*-->", text)
        sid = p.stem.split("_", 1)[1]
        title = m.group(1) if m else sid

        def sub(mo):
            key = mo.group(1)
            if key in blocks:
                return blocks[key]
            print(f"[page] {p.name}: 채울 것이 없는 자리 {{{{{key}}}}}")
            return f'<p class="note">({esc(key)} — 아직 없다)</p>'
        text = re.sub(r"\{\{(\w+)\}\}", sub, text)
        body.append(f'<section class="card" id="{sid}"><h2>{title}</h2>{text}</section>')
        toc.append(f'<li><a href="#{sid}">{title}</a></li>')
    page = (HERE / "template.html").read_text(encoding="utf-8")
    page = page.replace("{{toc}}", "".join(toc)).replace("{{body}}", "\n".join(body)).replace("{{built}}", built)
    out = HERE / "site"
    out.mkdir(exist_ok=True)
    tmp = out / "index.html.tmp"
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(out / "index.html")
    print(f"[page] {out / 'index.html'}  ({len(page) / 1024:.0f} KB, {len(toc)} 절, {built})")


if __name__ == "__main__":
    main()
