"""넓은 IS · PS 영역 안의 부품이 도포 직후 사진 (visible/1) 에서 드러나는가 — 진짜 사람 GT 둘과 생성 데이터셋 (2026-12-15, 사용자 지적).

사용자: "IS 나 PS 범위에 파트영역이 포함될 경우, Deposition 이미지에서는 그 겹쳐진 영역의 파트 부분은 드러나야 정상이야."

재는 법 (레이어마다, 그 결함이 사진의 5% 이상인 레이어만 — 생성 데이터의 영역이 판의 40% · 20% 라서 넓은 영역끼리 견준다):
  부품          Printed ∪ SE ∪ OM
  구역          부품 화소마다 "가장 가까운 부품 아닌 화소의 라벨" — IS / PS 면 결함 구역, Powder 면 보통 구역
  둘레          부품 밖 12 화소 띠 가운데 그 구역의 라벨인 화소
  A0 · A1       부품 화소가 둘레의 중앙값과 다른 정도 = |화소 − 둘레의 중앙값| 의 중앙값 (A0 용융 직후 · A1 도포 직후)
  드러난 정도 E  A1 / A0  — 1 = 도포 직후에도 용융 직후만큼 보인다 · 0 = 분말과 같다 (덮였다)
  corr          부품 화소에서 두 사진의 상관 (드러난 부품은 같은 면을 두 번 찍은 것이라 높다)
  SE 로 칠한 몫  결함 구역의 부품 화소 가운데 라벨이 Super Elevation 인 것

데이터를 읽기만 한다 (CPU 1분). 결과는 이 폴더의 `exposed.json` · `measure_exposed.log`.

    cd /home/taehoon && DefSeg_AM/venv/bin/python -B "<이 파일>" | tee "<이 폴더>/measure_exposed.log"
"""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[6] / "Data"
SETS = {"hbnu": DATA / "HBNU/HBNU_Dataset_pbf-2026.11", "legacy": DATA / "ORNL/DSCNN_Dataset_pbf-2026.11",
        "generated": DATA / "Generated/Generated_Dataset_slicing500_no_spatter_pbf-2026.11"}
POW, PRT, IS, PS, SE, OM = 0, 1, 2, 3, 6, 8
RING, MIN_PX, WIDE, EXPOSED = 12, 400, 0.05, 0.5


def gray(p: Path) -> np.ndarray:
    a = np.asarray(Image.open(p))
    return (a[..., :3].mean(-1) if a.ndim == 3 else a).astype(np.float32)


def zones(lab: np.ndarray, code: int):
    """(결함 구역의 부품, 보통 구역의 부품, 결함 구역의 둘레, 보통 구역의 둘레)."""
    part = (lab == PRT) | (lab == SE) | (lab == OM)
    _, (iy, ix) = ndi.distance_transform_edt(part, return_indices=True)
    near = lab[iy, ix]
    do = ndi.distance_transform_edt(~part)
    ring = (do > 0) & (do <= RING)
    return part & (near == code), part & (near == POW), ring & (lab == code), ring & (lab == POW)


def zone_stats(v0, v1, zp, zr) -> dict:
    r0, r1 = np.median(v0[zr]), np.median(v1[zr])
    a0 = float(np.median(np.abs(v0[zp] - r0)))
    a1 = float(np.median(np.abs(v1[zp] - r1)))
    return {"A0": a0, "A1": a1, "E": a1 / max(a0, 1e-6), "corr": float(np.corrcoef(v0[zp], v1[zp])[0, 1]), "n": int(zp.sum()),
            "ring0": float(r0), "ring1": float(r1), "part0": float(np.median(v0[zp])), "part1": float(np.median(v1[zp]))}


def measure(root: Path) -> dict:
    with open(root / "index.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    recs, n_wide = [], {"IS": 0, "PS": 0}
    for r in rows:
        lab = np.load(root / "annotations" / f"{r['id']}.npy")
        for d, code in (("IS", IS), ("PS", PS)):
            dm = lab == code
            if dm.mean() < WIDE:
                continue
            n_wide[d] += 1
            zd, zn, rd, rn = zones(lab, code)
            if min(zd.sum(), rd.sum()) < MIN_PX:
                continue
            v0, v1 = gray(root / "visible/0" / f"{r['id']}.png"), gray(root / "visible/1" / f"{r['id']}.png")
            rec = {"id": r["id"], "defect": d, "process": r.get("process_code", ""), "layer": r.get("layer", ""), "share": float(dm.mean()),
                   "se_share": float((lab[zd] == SE).mean()), "defect_zone": zone_stats(v0, v1, zd, rd)}
            if min(zn.sum(), rn.sum()) >= MIN_PX:
                rec["normal_zone"] = zone_stats(v0, v1, zn, rn)
            recs.append(rec)
    return {"n_layers": len(rows), "n_wide": n_wide, "layers": recs}


def med(a) -> float:
    return float(np.median(a)) if len(a) else float("nan")


def main() -> None:
    res = {}
    for name, root in SETS.items():
        res[name] = measure(root)
        print(f"{name}: {res[name]['n_layers']} 레이어 · 넓은 영역 (5% 이상) 이 있는 것 {res[name]['n_wide']} · 그 구역에 부품이 있는 것 "
              f"{ {d: sum(x['defect'] == d for x in res[name]['layers']) for d in ('IS', 'PS')} }", flush=True)
    (HERE / "exposed.json").write_text(json.dumps({"settings": {"ring_px": RING, "min_px": MIN_PX, "wide_share": WIDE, "exposed_E": EXPOSED}, "data": res}, indent=1), encoding="utf-8")

    print("\n레이어마다의 중앙값")
    print("데이터     결함   n | 결함 구역  A0    A1     E   corr  SE 로 칠한 몫 | 보통 구역  A0    A1     E   corr | E >= 0.5")
    for name, o in res.items():
        for d in ("IS", "PS"):
            rr = [r for r in o["layers"] if r["defect"] == d]
            if not rr:
                continue
            z, nz = [r["defect_zone"] for r in rr], [r["normal_zone"] for r in rr if "normal_zone" in r]
            print(f"{name:10s} {d} {len(rr):4d} | {med([x['A0'] for x in z]):12.1f} {med([x['A1'] for x in z]):5.1f} {med([x['E'] for x in z]):5.2f} {med([x['corr'] for x in z]):6.2f} {med([r['se_share'] for r in rr]):8.2f}"
                  f"      | {med([x['A0'] for x in nz]):12.1f} {med([x['A1'] for x in nz]):5.1f} {med([x['E'] for x in nz]):5.2f} {med([x['corr'] for x in nz]):6.2f} | {sum(x['E'] >= EXPOSED for x in z)}/{len(rr)}")
    print("\n진짜 레이어마다 (결함 구역의 부품 화소가 많은 순)")
    for name in ("hbnu", "legacy"):
        for r in sorted(res[name]["layers"], key=lambda r: (r["defect"], -r["defect_zone"]["n"])):
            z, n = r["defect_zone"], r.get("normal_zone")
            print(f"{name:7s}{r['id']} {r['process'][:17]:17s} L{r['layer']:>5s} {r['defect']} {r['share'] * 100:5.1f}%  결함 구역 n {z['n']:8d}  A0 {z['A0']:5.1f}  A1 {z['A1']:5.1f}  E {z['E']:4.2f}  corr {z['corr']:5.2f}  SE {r['se_share']:4.2f}"
                  + (f"  | 보통 구역 E {n['E']:4.2f}  corr {n['corr']:5.2f}" if n else "  | 보통 구역 없음"))


if __name__ == "__main__":
    main()
