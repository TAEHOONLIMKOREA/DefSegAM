"""고친 뒤의 점검 — 규칙 U4 (IS · PS 의 범위 안의 부품 → SE · 도포 직후 사진에서 드러나게) 를 건 데이터셋 (2026-12-15).

사용자: "드러난 부품을 Super Elevation 으로 다시 칠해줘." → `make_slicing_dataset.py expose` 가 500 장에 걸었다 (라벨: 범위 안의 Printed → SE · 사진: 도포 직후 사진의 그 부품 화소 = 용융 직후 사진의 것).
고치기 전의 라벨 · 도포 직후 사진은 `cache/gen_dataset/<데이터셋>__before_expose/` 에 있다 (고친 레이어의 것만).

보는 것:
  ① 바뀐 것이 그것뿐인가 — 라벨의 바뀐 화소는 전부 Printed → SE 이고 **그 자리가 `front_extent.py` 가 따로 되찾은 범위 (`front_extents.npz`) 안의 Printed 화소와 정확히 같은가**
     (규칙 코드가 내주는 범위 = 그때 스크립트 안에서 받아 적은 범위), 도포 직후 사진은 범위 안의 부품에서 3 화소 넘게 떨어진 곳이 하나도 안 바뀌었는가, 용융 직후 사진 · 고치지 않은 레이어의 파일은 그대로인가 (고친 시각)
  ② 드러난 정도 E — 고치기 전과 뒤 (`front_extent.py` 와 같은 구역 · 같은 재는 법)
  ③ 클래스의 양 — SE · Printed 가 얼마나 바뀌었는가
  시트 `sheet_after_fix.png` — [라벨 (전) · 라벨 (뒤) · visible/0 · visible/1 (전) · visible/1 (뒤)]

데이터를 읽기만 한다 (CPU 2분). 결과: `after_fix.json` · `after_fix.log` · `sheet_after_fix.png`.

    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B "<이 파일>" | tee "<이 폴더>/after_fix.log"
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from DefSeg_AM.experiments.generators.gen_dataset import make_slicing_dataset as m

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_exposed as me  # noqa: E402

ROOT = m.DATA_ROOT / m.NAME
BACKUP = m.lcfg.CACHE_DIR / "gen_dataset" / f"{m.NAME}__before_expose"
CODE = {"IS": me.IS, "PS": me.PS}
SHEET = ["0000192", "0000423", "0000014", "0000010", "0000151", "0000410", "0000009"]      # 앞의 둘은 사용자가 본 시트의 레이어 · 여섯째까지는 고치는 길을 시험한 것 · 마지막은 IS 와 PS 가 함께인 것
CELL = 400
FIX_DAY = "2026-12-15"


def up(mask: np.ndarray, out: int) -> np.ndarray:
    s = mask.shape[0]
    ix = np.minimum(np.arange(out) * s // out, s - 1)
    return mask[ix][:, ix]


def img(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p))


def main() -> None:
    sel = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
    z = np.load(HERE / "front_extents.npz")
    S = int(z["size"])
    exts: dict[str, dict[str, np.ndarray]] = {}
    for i, d, b in zip(z["ids"], z["defect"], z["bits"]):
        exts.setdefault(str(i), {})[str(d)] = np.unpackbits(b)[:S * S].reshape(S, S).astype(bool)

    OUT = m.lcfg.OUT_SIZE
    n = {"layers": 0, "fixed": 0, "label_only_prt_to_se": 0, "label_equals_extent_printed": 0, "v1_change_only_near_zone": 0, "v0_untouched_mtime": 0, "untouched_layers_ok": 0,
         "meta_matches": 0, "spatter_px": 0}
    px_before = np.zeros(len(m.AB), np.int64)
    px_after = np.zeros(len(m.AB), np.int64)
    layers_se_before = layers_se_after = 0
    relabelled = zone_total = 0
    recs, bad = [], []
    for x in sel["layers"]:
        sid = x["id"]
        n["layers"] += 1
        meta = json.loads((ROOT / "meta" / f"{sid}.json").read_text(encoding="utf-8"))
        ex = meta["exposed"]
        after = np.load(ROOT / "annotations" / f"{sid}.npy")
        fixed = (BACKUP / "meta" / f"{sid}.json").exists()
        before = np.load(BACKUP / "annotations" / f"{sid}.npy") if fixed else after
        px_before += np.bincount(before.ravel().astype(np.int64), minlength=len(m.AB))
        px_after += np.bincount(after.ravel().astype(np.int64), minlength=len(m.AB))
        layers_se_before += bool((before == me.SE).any())
        layers_se_after += bool((after == me.SE).any())
        n["spatter_px"] += int((after == m.AB.index(m.DROP)).sum())
        day = lambda p: datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d")
        n["v0_untouched_mtime"] += day(ROOT / "visible/0" / f"{sid}.png") != FIX_DAY
        part = np.isin(before, (me.PRT, me.SE, me.OM))
        union = np.zeros((OUT, OUT), bool)
        for e in exts.get(sid, {}).values():
            union |= up(e, OUT)
        zone = union & part
        want = zone & (before == me.PRT)                                   # 따로 되찾은 범위로 본 "SE 가 돼야 할 화소"
        if not fixed:
            ok = not zone.any() and ex["zone_px"] == 0 and day(ROOT / "visible/1" / f"{sid}.png") != FIX_DAY and day(ROOT / "annotations" / f"{sid}.npy") != FIX_DAY
            n["untouched_layers_ok"] += ok
            if not ok:
                bad.append((sid, "고치지 않은 레이어인데 범위 안에 부품이 있거나 파일이 바뀌었다"))
            continue
        n["fixed"] += 1
        ch = before != after
        a = bool(((before[ch] == me.PRT) & (after[ch] == me.SE)).all())
        b = bool((ch == want).all())
        v0 = img(ROOT / "visible/0" / f"{sid}.png")
        v1b, v1a = img(BACKUP / "visible/1" / f"{sid}.png"), img(ROOT / "visible/1" / f"{sid}.png")
        c = not bool(((v1b != v1a) & ~ndi.binary_dilation(zone, iterations=m.EXPOSE_REACH)).any()) and bool((v1a[zone] == v0[zone]).all())
        d = ex["zone_px"] == int(zone.sum()) and ex["relabelled_px"] == int(ch.sum()) and meta["label_px"] == {m.AB[k]: int((after == k).sum()) for k in range(len(m.AB))}
        n["label_only_prt_to_se"] += a
        n["label_equals_extent_printed"] += b
        n["v1_change_only_near_zone"] += c
        n["meta_matches"] += d
        if not (a and b and c and d):
            bad.append((sid, f"Printed→SE 뿐 {a} · 범위의 Printed 와 같다 {b} · 사진의 변화가 구역 둘레뿐 {c} · meta {d}"))
        relabelled += int(ch.sum())
        zone_total += int(zone.sum())
        # 드러난 정도 — 결함마다 (front_extent.py 와 같은 구역 · 둘레)
        do = ndi.distance_transform_edt(~part)
        ring = (do > 0) & (do <= me.RING)
        f0, fb, fa = v0.astype(np.float32), v1b.astype(np.float32), v1a.astype(np.float32)
        for dname, e in exts[sid].items():
            eu = up(e, OUT)
            zd, rd = eu & part, ring & eu & (before == CODE[dname])
            rec = {"id": sid, "defect": dname, "set": x["set"], "layer": x["layer"], "zone_px": int(zd.sum()), "zone_share_of_part": float(zd.sum() / max(part.sum(), 1)),
                   "relabelled_px": int((zd & ch).sum())}
            if min(zd.sum(), rd.sum()) >= me.MIN_PX:
                rec["before"], rec["after"] = me.zone_stats(f0, fb, zd, rd), me.zone_stats(f0, fa, zd, rd)
                zn, rn = part & ~union, ring & ~union & (before == me.POW)
                if min(zn.sum(), rn.sum()) >= me.MIN_PX:
                    rec["normal_after"] = me.zone_stats(f0, fa, zn, rn)
            recs.append(rec)

    med = lambda v: float(np.median(v)) if len(v) else float("nan")
    summ = {}
    for dname in ("IS", "PS"):
        rr = [r for r in recs if r["defect"] == dname and r["zone_px"] > 0]
        ms = [r for r in rr if "before" in r]
        summ[dname] = {"layers_fixed": len(rr), "layers_measured": len(ms), "E_before_median": med([r["before"]["E"] for r in ms]), "E_after_median": med([r["after"]["E"] for r in ms]),
                       "E_after_min": float(min([r["after"]["E"] for r in ms], default=float("nan"))), "E_after_ge_0.5": int(sum(r["after"]["E"] >= me.EXPOSED for r in ms)),
                       "corr_before_median": med([r["before"]["corr"] for r in ms]), "corr_after_median": med([r["after"]["corr"] for r in ms]),
                       "normal_E_after_median": med([r["normal_after"]["E"] for r in ms if "normal_after" in r])}
    total = n["layers"] * OUT * OUT
    out = {"checks": n, "bad": bad, "relabelled_px": relabelled, "zone_px": zone_total,
           "class_px_before": {a: int(v) for a, v in zip(m.AB, px_before)}, "class_px_after": {a: int(v) for a, v in zip(m.AB, px_after)},
           "class_share_before": {a: round(float(v) / total, 5) for a, v in zip(m.AB, px_before)}, "class_share_after": {a: round(float(v) / total, 5) for a, v in zip(m.AB, px_after)},
           "layers_with_SE": {"before": int(layers_se_before), "after": int(layers_se_after)}, "summary": summ, "layers": recs}
    (HERE / "after_fix.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"레이어 {n['layers']} 장 — 고친 것 {n['fixed']} 장 · 고치지 않은 것 {n['layers'] - n['fixed']} 장 (그 가운데 범위 안에 부품이 없고 파일이 그대로인 것 {n['untouched_layers_ok']})")
    print(f"고친 {n['fixed']} 장: 라벨의 바뀐 화소가 전부 Printed → SE {n['label_only_prt_to_se']} · 그 자리 = 따로 되찾은 범위 안의 Printed 화소 {n['label_equals_extent_printed']} · "
          f"도포 직후 사진이 구역과 그 둘레 {m.EXPOSE_REACH} 화소에서만 바뀌고 구역의 화소 = 용융 직후의 것 {n['v1_change_only_near_zone']} · meta 의 수치가 파일과 맞다 {n['meta_matches']}")
    print(f"용융 직후 사진 500 장 가운데 고친 날 바뀐 파일이 아닌 것 {n['v0_untouched_mtime']} · 라벨의 Spatter {n['spatter_px']} px")
    print(f"Printed → SE {relabelled:,} 화소 (범위 안의 부품 화소 {zone_total:,}) — SE 의 몫 {100 * out['class_share_before']['SE']:.2f}% → {100 * out['class_share_after']['SE']:.2f}% · "
          f"Printed {100 * out['class_share_before']['Prt']:.2f}% → {100 * out['class_share_after']['Prt']:.2f}% · SE 가 있는 레이어 {layers_se_before} → {layers_se_after} 장")
    for dname, s_ in summ.items():
        print(f"{dname}: 고친 레이어 {s_['layers_fixed']} (잰 것 {s_['layers_measured']}) — 드러난 정도 E 중앙값 {s_['E_before_median']:.2f} → {s_['E_after_median']:.2f} (최소 {s_['E_after_min']:.2f} · E >= 0.5 인 것 {s_['E_after_ge_0.5']}/{s_['layers_measured']})"
              f" · corr {s_['corr_before_median']:.2f} → {s_['corr_after_median']:.2f} · 범위 밖의 부품 E {s_['normal_E_after_median']:.2f}")
    for sid, why in bad[:20]:
        print("  !!", sid, why)

    # 시트
    heads = ["라벨 (고치기 전)", "라벨 (고친 뒤 — 범위 안의 부품 = SE)", "visible/0 용융 직후 (그대로)", "visible/1 도포 직후 (고치기 전)", "visible/1 도포 직후 (고친 뒤)"]
    gap, cap, top = 6, 30, 44
    im = Image.new("RGB", (len(heads) * (CELL + gap) + gap, top + len(SHEET) * (CELL + cap + 6)), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    f_h, f_c = m.font(20, True), m.font(17)
    for c, h in enumerate(heads):
        dr.text((gap + c * (CELL + gap), 10), h, fill=(0, 0, 0), font=f_h)
    for r, sid in enumerate(SHEET):
        meta = json.loads((ROOT / "meta" / f"{sid}.json").read_text(encoding="utf-8"))
        la, lb = np.load(BACKUP / "annotations" / f"{sid}.npy"), np.load(ROOT / "annotations" / f"{sid}.npy")
        v0, va, vb = img(ROOT / "visible/0" / f"{sid}.png"), img(BACKUP / "visible/1" / f"{sid}.png"), img(ROOT / "visible/1" / f"{sid}.png")
        gain = min(2.0, 150.0 / max(float(np.percentile(v0, 99.5)), 1.0))
        es = " · ".join(f"{x['defect']} E {x['before']['E']:.2f} → {x['after']['E']:.2f}" for x in recs if x["id"] == sid and "before" in x)
        y = top + r * (CELL + cap + 6)
        dr.text((gap, y + 4), f"{sid} · {meta['set']} L{meta['layer']} · 켠 결함 {' '.join(meta['switches_on'])} · Printed → SE {meta['exposed']['relabelled_px']:,} 화소 · 드러난 정도 {es}   (사진 표시 ×{gain:.2f})",
                fill=(0, 0, 0), font=f_c)
        ph = lambda a: Image.fromarray(np.clip(a.astype(np.float32) * gain, 0, 255).astype(np.uint8)).resize((CELL, CELL), Image.BILINEAR).convert("RGB")
        lt = lambda a: Image.fromarray(m.PAL[a]).resize((CELL, CELL), Image.NEAREST)
        for c, t in enumerate([lt(la), lt(lb), ph(v0), ph(va), ph(vb)]):
            im.paste(t, (gap + c * (CELL + gap), y + cap))
    im.save(HERE / "sheet_after_fix.png")
    print("시트:", HERE / "sheet_after_fix.png")


if __name__ == "__main__":
    main()
