"""그려 넣기 — 진짜 사진의 작은 자리만 생성 모델로 다시 그린다 (experiments/segmentation/v9_staged/PLAN_v9.md §3.3 – §3.4).

`layer.py` 는 레이어를 통째로 그린다 (진짜 화소는 가장자리뿐). 여기서는 반대다: 사진은 전부 진짜이고,
결함을 놓은 자리와 그 둘레의 띠 (RING_PX) 만 다시 그린다. 그 밖의 화소는 원본과 한 값도 다르지 않다.

    lab, items = plan_layer(part, rng, bank, rules, edge, blank_frac)   # 어디에 무엇을 넣을지
    wins = plan_windows(items, S)                                       # 그것을 256 창 몇 개로 그릴지
    out0, out1, touched = draw_inserts(model, diff, [(r0, r1, lab, items, wins, seed), …])
    ann = to_annotation(lab_cad, items)                                 # 넣은 것만 적은 라벨 (나머지는 -1)

- 자리 규칙 · 개수 · 모양은 `label_map.py` 의 것을 그대로 쓴다 (SE 는 파트 가장자리, DB · RH 는 분말 위). RS 는 넣지 않는다.
- **빈 그리기**: 그리는 자리의 일부 (blank_frac) 는 결함 없이 정상 라벨로 다시 그린다. 다시 그린 자리는 주변보다 매끈한데,
  그 자국이 결함에만 붙어 있으면 분할 모델이 결함 대신 자국을 외울 수 있다 — 자국은 있지만 결함은 아닌 예시를 함께 준다.
- 창 하나가 가까이 있는 자리 여럿을 함께 그린다. 한 레이어의 창들은 서로 겹치지 않는 것끼리 묶어 (wave) 차례로 그린다 —
  뒤 묶음의 창은 앞 묶음이 다시 그린 화소를 "아는 화소" 로 본다.
- 잡음은 창마다 따로 뽑는다 (레이어 seed, 창 번호). 묶음을 어떻게 짜도 한 창의 그림이 같다.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage

from .. import config_photo_hbnu as cfg
from ..models.diffusion import Diffusion, sample_fill
from ..sampling.fill import to_uint8
from ..sampling.preview import cad_label
from .label_map import (
    DB, RH, SE, Rules, ShapeBank, _count, _flip, _place_on_part_edge, _place_on_powder, _rescale,
)

_SQ = np.ones((3, 3), dtype=bool)
INSERT_CLASSES = (RH, SE, DB)          # 넣을 수 있는 결함 — DSCNN 라벨이 주지 않고 생성 모델이 그릴 수 있는 것 (PLAN_v9 §3.1)
CTX_PX = 24                            # 그리는 자리가 창의 가장자리에서 떨어져 있어야 하는 거리 — 둘레의 진짜 화소가 이만큼은 보인다
BLANK = -1                             # items 의 cls: 빈 그리기


def _try_place(lab: np.ndarray, part: np.ndarray, edge_yx, cls: int, bank: ShapeBank, rules: Rules,
               rng: np.random.Generator, lo: int, hi: int):
    """모양 하나를 골라 규칙대로 놓는다 (lab 에 cls 를 적는다) → (y, x, 적힌 화소의 마스크 (h, w), 모양을 가져온 레이어) 또는 None."""
    if cls == RH:
        got = bank.rh_group(rng, rules.rh_patch, rules.rh_min_px)
        if got is None:
            return None
        mask, src = _flip(got[0], rng), got[1]
    else:
        mask, src = bank.blob(cls, rng)
        mask = _rescale(_flip(mask, rng), rng, *rules.scale)
    before = lab.copy()
    if cls == RH:
        p = _place_on_powder(lab, mask, RH, rules.rh_on_powder, rng, lo, hi, rules.tries, overwrite_printed=False)
    elif cls == SE:
        p = _place_on_part_edge(lab, part, edge_yx, mask, rng, lo, hi, rules.tries, rules.se_in_part)
    else:
        p = _place_on_powder(lab, mask, DB, rules.db_on_powder, rng, lo, hi, rules.tries, overwrite_printed=True)
    if p is None:
        return None
    y, x = p[0], p[1]
    h, w = mask.shape
    sel = lab[y:y + h, x:x + w] != before[y:y + h, x:x + w]
    if not sel.any():
        return None
    return y, x, sel, src


def plan_layer(part: np.ndarray, rng: np.random.Generator, bank: ShapeBank, rules: Rules, edge: int,
               blank_frac: float) -> tuple[np.ndarray, list[dict]]:
    """CAD 의 파트 자리 (S, S) bool → (그릴 때 줄 라벨 맵 uint8, 그리는 자리의 목록).

    라벨 맵 = CAD 바탕 (파트 안 Printed · 밖 Powder · 경계 "모름") 위에 넣는 결함을 적은 것. 빈 그리기는 적지 않는다.
    자리 하나 = {"cls": 클래스 번호 또는 BLANK, "kind": 모양 · 자리 규칙을 빌린 클래스, "y", "x", "mask" (h, w) bool, "shape_from"}.
    edge = 사진 가장자리에서 결함을 놓지 않는 폭 (판 밖 · 모서리의 얼룩).
    """
    S = part.shape[0]
    lab = cad_label(part)
    items: list[dict] = []
    if rng.random() < rules.p_empty:
        return lab, items
    ok = [c for c in rules.classes if c in INSERT_CLASSES and bank.available(c)]
    classes = [c for c in ok if rng.random() < rules.p_class]
    if not classes:
        if not ok:
            return lab, items
        classes = [int(rng.choice(ok))]
    lo, hi = edge + rules.margin, S - edge - rules.margin
    band = part & ~ndimage.binary_erosion(part, structure=_SQ, iterations=2)
    band[:lo], band[hi:], band[:, :lo], band[:, hi:] = False, False, False, False
    edge_yx = np.nonzero(band)

    n_per = {RH: lambda: int(rng.integers(rules.rh_groups[0], rules.rh_groups[1] + 1)),
             SE: lambda: _count(rng, rules.se_count), DB: lambda: _count(rng, rules.db_count)}
    for cls in (RH, SE, DB):                      # label_map.build_label_map 과 같은 순서
        if cls not in classes:
            continue
        for _ in range(n_per[cls]()):
            got = _try_place(lab, part, edge_yx, cls, bank, rules, rng, lo, hi)
            if got is not None:
                y, x, sel, src = got
                items.append({"cls": cls, "kind": cls, "y": y, "x": x, "mask": sel, "shape_from": src})

    # 빈 그리기 — 결함 자리 넷에 하나 꼴 (전체 자리의 blank_frac). 같은 모양 · 같은 자리 규칙으로 놓되 라벨 맵에는 적지 않는다
    n_real = len(items)
    n_blank = int(rng.binomial(n_real, blank_frac / (1.0 - blank_frac))) if 0.0 < blank_frac < 1.0 and n_real else 0
    if n_blank:
        scratch = lab.copy()
        for _ in range(n_blank):
            cls = int(rng.choice(classes))
            got = _try_place(scratch, part, edge_yx, cls, bank, rules, rng, lo, hi)
            if got is not None:
                y, x, sel, src = got
                items.append({"cls": BLANK, "kind": cls, "y": y, "x": x, "mask": sel, "shape_from": src})
    return lab, items


def item_region(it: dict, S: int, ring: int = cfg.RING_PX) -> tuple[int, int, np.ndarray]:
    """자리 하나의 그릴 자리 (모양을 ring 만큼 넓힌 것) → (y0, x0, (h, w) bool) — 사진 밖으로 나가는 부분은 자른다."""
    h, w = it["mask"].shape
    y0, x0 = max(0, it["y"] - ring), max(0, it["x"] - ring)
    y1, x1 = min(S, it["y"] + h + ring), min(S, it["x"] + w + ring)
    m = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    m[it["y"] - y0:it["y"] - y0 + h, it["x"] - x0:it["x"] - x0 + w] = it["mask"]
    return y0, x0, ndimage.binary_dilation(m, structure=_SQ, iterations=ring)


def plan_windows(items: list[dict], S: int, win: int = cfg.WIN, ctx: int = CTX_PX, ring: int = cfg.RING_PX) -> list[dict]:
    """자리들을 덮는 창의 목록 → [{"y", "x", "members": [자리 번호], "wave": 묶음 번호}].

    창 하나는 첫 자리를 가운데 두고, 그릴 자리가 창 안쪽 (가장자리에서 ctx 이상) 에 다 들어오는 다른 자리를 함께 맡는다.
    wave = 같은 묶음의 창끼리는 겹치지 않는다. 묶음은 번호순으로 그린다.
    """
    if not items:
        return []
    boxes = []
    for it in items:
        y0, x0, m = item_region(it, S, ring)
        if m.shape[0] > win - 2 * ctx or m.shape[1] > win - 2 * ctx:
            raise ValueError(f"그릴 자리 {m.shape} 가 창 {win} 에 여유 {ctx} 를 두고 들어가지 않는다")
        boxes.append((y0, x0, y0 + m.shape[0], x0 + m.shape[1]))
    order = sorted(range(len(items)), key=lambda i: (boxes[i][0], boxes[i][1]))
    left = set(order)
    wins: list[dict] = []
    for i in order:
        if i not in left:
            continue
        y0, x0, y1, x1 = boxes[i]
        wy = int(np.clip((y0 + y1) // 2 - win // 2, 0, S - win))
        wx = int(np.clip((x0 + x1) // 2 - win // 2, 0, S - win))
        # 사진의 가장자리에 붙은 창은 그쪽으로는 여유를 요구하지 않는다 (창 밖이 사진 밖이다)
        iy0, ix0 = (wy if wy == 0 else wy + ctx), (wx if wx == 0 else wx + ctx)
        iy1, ix1 = (wy + win if wy == S - win else wy + win - ctx), (wx + win if wx == S - win else wx + win - ctx)
        members = [j for j in order if j in left and boxes[j][0] >= iy0 and boxes[j][1] >= ix0
                   and boxes[j][2] <= iy1 and boxes[j][3] <= ix1]
        if i not in members:                      # 가운데 둔 자리는 반드시 들어온다 (위의 크기 검사가 보장한다)
            raise AssertionError("창이 제 자리를 담지 못했다")
        left -= set(members)
        wins.append({"y": wy, "x": wx, "members": members})
    waves: list[list[dict]] = []
    for w in wins:
        for k, wave in enumerate(waves):
            if all(abs(w["y"] - o["y"]) >= win or abs(w["x"] - o["x"]) >= win for o in wave):
                wave.append(w)
                w["wave"] = k
                break
        else:
            waves.append([w])
            w["wave"] = len(waves) - 1
    return wins


def to_annotation(lab_cad: np.ndarray, items: list[dict]) -> np.ndarray:
    """넣은 것만 적은 라벨 (int8, 그 밖은 미레이블 -1).

    결함 자리 → 그 클래스. 빈 그리기의 안쪽 → CAD 의 정상 라벨 (Powder / Printed. 파트 경계의 "모름" 은 -1).
    둘레의 띠는 -1 로 남는다 — 다시 그려졌지만 무엇인지 말할 수 없는 화소다.
    """
    ann = np.full(lab_cad.shape, cfg.IGNORE_INDEX, dtype=np.int8)
    for it in items:
        h, w = it["mask"].shape
        sub = ann[it["y"]:it["y"] + h, it["x"]:it["x"] + w]
        if it["cls"] == BLANK:
            base = lab_cad[it["y"]:it["y"] + h, it["x"]:it["x"] + w]
            sel = it["mask"] & (base < 2)
            sub[sel] = base[sel].astype(np.int8)
    for it in items:                              # 결함은 빈 그리기 위에 적는다 (겹치면 결함이 이긴다)
        if it["cls"] != BLANK:
            h, w = it["mask"].shape
            ann[it["y"]:it["y"] + h, it["x"]:it["x"] + w][it["mask"]] = it["cls"]
    return ann


def window_seed(layer_seed: int, k: int) -> int:
    return (int(layer_seed) * 7919 + int(k) + 1) % (2 ** 62)


@torch.no_grad()
def draw_inserts(model, diff: Diffusion, jobs: list[dict], *, steps: int = cfg.SAMPLE_STEPS, guidance: float = cfg.SAMPLE_CFG,
                 spacing: str = cfg.SET_SPACING, amp: bool = True, batch: int = 48, win: int = cfg.WIN,
                 ring: int = cfg.RING_PX) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """레이어 여럿의 자리를 그린다.

    jobs 의 원소: {"i0", "i1" (S, S) uint8 원본 사진, "lab" (S, S) uint8 라벨 맵, "items", "wins", "seed"}
    돌려주는 값: 레이어마다 (visible/0, visible/1, 다시 그린 화소의 마스크) — 마스크 밖은 원본과 같다 (확인하고 돌려준다).
    """
    dev = next(model.parameters()).device
    S = jobs[0]["i0"].shape[0]
    out = [(j["i0"].copy(), j["i1"].copy(), np.zeros((S, S), dtype=bool)) for j in jobs]
    n_wave = max((w["wave"] for j in jobs for w in j["wins"]), default=-1) + 1
    for wave in range(n_wave):
        todo = [(a, k, w) for a, j in enumerate(jobs) for k, w in enumerate(j["wins"]) if w["wave"] == wave]
        for b0 in range(0, len(todo), batch):
            part = todo[b0:b0 + batch]
            x = np.empty((len(part), 2, win, win), dtype=np.float32)
            reg = np.zeros((len(part), 1, win, win), dtype=bool)
            lab = np.empty((len(part), win, win), dtype=np.int64)
            for n, (a, k, w) in enumerate(part):
                o0, o1, _ = out[a]
                sl = (slice(w["y"], w["y"] + win), slice(w["x"], w["x"] + win))
                x[n, 0], x[n, 1] = o0[sl], o1[sl]
                lab[n] = jobs[a]["lab"][sl]
                for m_i in w["members"]:
                    y0, x0, m = item_region(jobs[a]["items"][m_i], S, ring)
                    reg[n, 0, y0 - w["y"]:y0 - w["y"] + m.shape[0], x0 - w["x"]:x0 - w["x"] + m.shape[1]] |= m
            gens = [torch.Generator(device=dev).manual_seed(window_seed(jobs[a]["seed"], k)) for a, k, _ in part]
            g = to_uint8(sample_fill(
                model, diff, torch.from_numpy(x / 127.5 - 1.0).to(dev), torch.from_numpy(reg.astype(np.float32)).to(dev),
                torch.from_numpy(lab).to(dev), steps=steps, guidance=guidance, generator=gens, amp=amp, spacing=spacing,
            ))
            for n, (a, k, w) in enumerate(part):
                o0, o1, touched = out[a]
                sl = (slice(w["y"], w["y"] + win), slice(w["x"], w["x"] + win))
                r = reg[n, 0]
                o0[sl][r] = g[n, 0][r]
                o1[sl][r] = g[n, 1][r]
                touched[sl] |= r
    for j, (o0, o1, touched) in zip(jobs, out):
        if not (np.array_equal(o0[~touched], j["i0"][~touched]) and np.array_equal(o1[~touched], j["i1"][~touched])):
            raise RuntimeError("그린 자리 밖의 화소가 원본과 다르다")
    return out
