"""IS · PS 의 "범위" 를 되찾는다 — 규칙 U3 이 놓은 영역 (반타원꼴의 앞선) 이 부품을 얼마나 덮는가 (2026-12-15).

라벨에는 IS · PS 가 분말 칸에만 칠해져 있다 (규칙 T1 — 부품 칸은 Printed 로 남는다). 그래서 "IS 의 범위 안의 부품" 은 라벨만으로는 정확히 알 수 없다.
규칙은 영역을 "순서 값 (field) 이 작은 칸부터" 놓으므로 **범위 = field ≤ (칠해진 칸의 가장 큰 field)** 다 — 부품 · 다른 결함 · 버린 조각까지 든 한 덩어리.
그 값은 저장되지 않아서 결함 맵 단계를 같은 seed 로 다시 돌려 얻는다 (묶음 63 개 — GPU 한 대 약 5분. 사진은 그리지 않는다. 학습이 아니다).

저장소의 코드는 고치지 않는다 — 이 스크립트 안에서만 `rules.apply._lay_front` 를 감싸 field 와 고른 칸을 받아 적는다 (결과는 바뀌지 않는다).
다시 만든 라벨이 저장한 라벨과 같은지도 센다. 결과: `front_extents.npz` (범위, 512²) · `front_extent.json` (레이어마다 겹친 부품의 화소 · 드러난 정도) · `front_extent.log`.

    cd /home/taehoon && CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD DefSeg_AM/venv/bin/python -B "<이 파일>" | tee "<이 폴더>/front_extent.log"
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

from DefSeg_AM.experiments.generators.gen_dataset import make_slicing_dataset as m
from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.models.diffusion import Diffusion as MapDiffusion, decode, sample_maps
from DefSeg_AM.experiments.generators.gen_label.dscnn_pretrain_gt_finetune.sampling.draw import apply_rules, compose_label, cond_from_part, load_model, part_to_grid, rule_masks
from DefSeg_AM.experiments.generators.gen_label.rules import apply as rules

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure_exposed as me  # noqa: E402

lcfg = m.lcfg
ROOT = m.DATA_ROOT / m.NAME
CODE = {"IS": me.IS, "PS": me.PS}

captured: list = []
_lay_front = rules._lay_front


def _wrapped(field, free, target, max_regions, bridge):
    sel = _lay_front(field, free, target, max_regions, bridge)
    captured.append((np.array(field, copy=True), np.array(sel, copy=True)))
    return sel


rules._lay_front = _wrapped


def up(mask: np.ndarray, out: int) -> np.ndarray:
    """512² → out² — `compose_label` 이 칸별 클래스를 늘리는 것과 같은 대응."""
    s = mask.shape[0]
    ix = np.minimum(np.arange(out) * s // out, s - 1)
    return mask[ix][:, ix]


def main() -> None:
    dev = torch.device("cuda")
    sel = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
    batches: dict[int, list[dict]] = {}
    for x in sel["layers"]:
        batches.setdefault(x["batch"], []).append(x)
    K = lcfg.GEN_ABBRS.index(m.DROP)
    model, info = load_model(lcfg.ckpt_dir(m.MAP_RUN) / "last.pt", dev)
    diff = MapDiffusion(lcfg.T_STEPS, dev)
    images = {s: json.loads((m.SLICING_ROOT / m.SLICING_SETS[s] / "manifest.json").read_text(encoding="utf-8"))["image"] for s in m.SLICING_SETS}
    S, OUT = lcfg.MAP_SIZE, lcfg.OUT_SIZE
    recs, ext_ids, ext_def, ext_bits = [], [], [], []
    n_same = n_all = 0
    t0 = time.time()
    for b in sorted(batches):
        rows = batches[b]
        parts_full = [m.place_slice(x["set"], x["layer"], images[x["set"]]) for x in rows]
        grid_arr = np.stack([part_to_grid(p, S) for p in parts_full])
        parts_out = [part_to_grid(p, OUT) for p in parts_full]
        sw = np.array([x["switches"] for x in rows], np.int64)
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(rows[0]["map_seed"]))
        cond = torch.cat([cond_from_part(p, dev) for p in grid_arr])
        allowed = rule_masks(grid_arr, dev)
        allowed[:, K] = False
        with torch.no_grad():
            raw = decode(sample_maps(model, diff, cond, torch.from_numpy(sw).long().to(dev), steps=lcfg.SAMPLE_STEPS, guidance=m.MAP_GUIDANCE,
                                     generator=gen, amp=True, allowed=allowed)).cpu().numpy()
        for r, x in enumerate(rows):
            captured.clear()
            dec = apply_rules(raw[r], grid_arr[r], x["side_deg"], sw[r])
            lab = compose_label(dec, parts_out[r]).astype(np.int8)
            stored = np.load(ROOT / "annotations" / f"{x['id']}.npy")
            same = bool((lab == stored).all())
            n_same += same
            n_all += 1
            if not same:
                print(f"  !! {x['id']}: 다시 만든 라벨이 저장한 것과 다르다 ({int((lab != stored).sum())} 화소)", flush=True)
            part = (stored == me.PRT) | (stored == me.SE) | (stored == me.OM)
            exts = {}
            for field, s_ in captured:
                if not s_.any():
                    continue
                k = int(np.bincount(dec[s_]).argmax())
                exts[lcfg.GEN_ABBRS[k - 1]] = field <= field[s_].max()
            any_ext = np.zeros((OUT, OUT), bool)
            for e in exts.values():
                any_ext |= up(e, OUT)
            v0 = v1 = None
            for d, e in exts.items():
                eu = up(e, OUT)
                zone = eu & part
                ext_ids.append(x["id"]); ext_def.append(d); ext_bits.append(np.packbits(e))
                rec = {"id": x["id"], "defect": d, "set": x["set"], "layer": x["layer"], "defect_share": float((stored == CODE[d]).mean()), "extent_share": float(eu.mean()),
                       "part_px": int(part.sum()), "zone_px": int(zone.sum()), "zone_share_of_part": float(zone.sum() / max(part.sum(), 1)),
                       "pocket_px": int((eu & (stored == me.POW)).sum())}                # 범위 안인데 분말로 남은 화소 (부품에 갇혀 가장자리에 닿지 않아 버린 조각)
                do = ndi.distance_transform_edt(~part)
                ring = (do > 0) & (do <= me.RING)
                rd = ring & eu & (stored == CODE[d])
                if min(zone.sum(), rd.sum()) >= me.MIN_PX:
                    if v0 is None:
                        v0, v1 = me.gray(ROOT / "visible/0" / f"{x['id']}.png"), me.gray(ROOT / "visible/1" / f"{x['id']}.png")
                    rec["defect_zone"] = me.zone_stats(v0, v1, zone, rd)
                    zn, rn = part & ~any_ext, ring & ~any_ext & (stored == me.POW)
                    if min(zn.sum(), rn.sum()) >= me.MIN_PX:
                        rec["normal_zone"] = me.zone_stats(v0, v1, zn, rn)
                recs.append(rec)
        print(f"묶음 {b:>2} ({rows[0]['id']} – {rows[-1]['id']})  {time.time() - t0:.0f}초  | 라벨이 같은 것 {n_same}/{n_all}", flush=True)

    np.savez_compressed(HERE / "front_extents.npz", ids=np.array(ext_ids), defect=np.array(ext_def), bits=np.stack(ext_bits), size=S)
    med = lambda a: float(np.median(a)) if len(a) else float("nan")
    summ = {}
    for d in ("IS", "PS"):
        rr = [r for r in recs if r["defect"] == d]
        hit = [r for r in rr if r["zone_px"] >= me.MIN_PX]
        z = [r["defect_zone"] for r in hit if "defect_zone" in r]
        nz = [r["normal_zone"] for r in hit if "normal_zone" in r]
        summ[d] = {"layers_with_region": len(rr), "layers_with_part_in_extent": len(hit), "zone_share_of_part_median": med([r["zone_share_of_part"] for r in hit]),
                   "zone_px_total": int(sum(r["zone_px"] for r in hit)), "part_px_total_in_those_layers": int(sum(r["part_px"] for r in hit)),
                   "E_median": med([x["E"] for x in z]), "corr_median": med([x["corr"] for x in z]), "E_ge_0.5": int(sum(x["E"] >= me.EXPOSED for x in z)), "n_measured": len(z),
                   "normal_E_median": med([x["E"] for x in nz]), "pocket_px_median": med([r["pocket_px"] for r in rr])}
    out = {"labels_reproduced": [n_same, n_all], "summary": summ, "layers": recs}
    (HERE / "front_extent.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n다시 만든 라벨 = 저장한 라벨: {n_same}/{n_all}")
    for d, s_ in summ.items():
        print(f"{d}: 영역이 있는 레이어 {s_['layers_with_region']} · 범위 안에 부품이 있는 것 {s_['layers_with_part_in_extent']} (그 레이어의 부품 화소 가운데 범위 안 — 중앙값 {s_['zone_share_of_part_median'] * 100:.0f}%, 합 {s_['zone_px_total'] / max(s_['part_px_total_in_those_layers'], 1) * 100:.0f}%)"
              f"  |  드러난 정도 E 중앙값 {s_['E_median']:.2f} (보통 구역 {s_['normal_E_median']:.2f}) · corr {s_['corr_median']:.2f} · E >= 0.5 인 것 {s_['E_ge_0.5']}/{s_['n_measured']}")
    ids = sorted({r["id"] for r in recs if r["zone_px"] >= me.MIN_PX})
    print(f"고칠 레이어 (IS 나 PS 의 범위 안에 부품이 {me.MIN_PX} 화소 이상): {len(ids)} 장")


if __name__ == "__main__":
    main()
