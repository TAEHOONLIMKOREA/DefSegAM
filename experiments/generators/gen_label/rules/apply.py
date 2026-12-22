"""결함 생성 규칙을 맵에 적용한다 — 그릴 때 (허용 자리) · 그린 뒤 (다듬기) · 점검 (위반율). 규칙의 값은 `defect_rules.py`, 설명은 `RULES.md`.

    allowed_masks   그릴 때: 결함마다 "놓일 수 있는 칸" — 모델의 그리기 단계마다 그 밖의 칸에서 그 결함을 끈다 (T1 자리)
    pick_side       D1: 한 빌드에 쓸 쪽을 사람 GT 의 빈도대로 고른다 (없음일 수도 있다)
    refine          그린 뒤: 자리 밖의 칸을 지우거나 다시 읽고 (T1 · T3), SE · OM 을 부품마다 뒤집어 같은 쪽을 보게 하고 (D1 — `face_side`),
                    RS 의 끊긴 줄을 잇고 줄이 아닌 조각을 지우고 (T2), IS · PS 를 넓은 영역 한두 군데로 모으고 (U1) 판의 40% · 20% 이상이 되게 넓히고 (U2)
                    판의 가장자리에서 굽은 경계로 들어오는 모양으로 놓는다 (U3 — 셋 다 `limit_regions`)
    exposed_zone    U4: IS · PS 의 범위 (`refine(extents=…)` 가 적어 준다) 안에 든 부품 칸 — 분말에 덮이지 않아 도포 직후 사진에서 드러나는 부품 (라벨은 SE)
    check           규칙을 얼마나 지켰는가 (진짜 맵 · 만든 맵 모두에 쓴다)

맵의 표현: `dec` (S, S) uint8 — 0 = 결함 없음, k + 1 = `abbrs[k]` (모델마다 결함의 순서가 다르므로 약어의 목록을 함께 받는다). `part` (S, S) bool — 부품 배치.
길이의 값은 512² 기준이고 맵의 크기에 맞춰 늘인다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from . import defect_rules as R

_CC8 = np.ones((3, 3), dtype=bool)
_CC4 = ndi.generate_binary_structure(2, 1)
_HERE = Path(__file__).resolve().parent


def _scale(part: np.ndarray) -> float:
    return part.shape[0] / 512.0


def _px(v: float, s: float) -> int:
    return max(1, int(round(v * s)))


# ── D1 같은 쪽 ──────────────────────────────────────────────────────────────
_SIDE_TABLE: list[dict] | None = None


def side_table() -> list[dict]:
    global _SIDE_TABLE
    if _SIDE_TABLE is None:
        _SIDE_TABLE = json.loads((_HERE / R.GT_SIDE_TABLE).read_text())["layers"]
    return _SIDE_TABLE


def pick_side(rng: np.random.Generator, data: str | None = None) -> float | None:
    """한 빌드에 쓸 쪽 (도) 을 사람 GT 의 빈도대로 — GT 레이어 하나를 무작위로 골라, 그 레이어가 "같은 쪽" 이면 그 방향을, 아니면 None (쪽의 규칙을 걸지 않는다).

    data = "hbnu" | "legacy" 로 한 자료의 레이어만 볼 수 있다 (HBNU 는 81 장 가운데 66 장, 기존 GT 는 53 장 가운데 17 장이 같은 쪽이다).
    같은 빌드의 층에는 같은 값을 준다 (사람 GT 에서 쪽은 공정마다 정해져 있다).
    """
    rows = [x for x in side_table() if data is None or x["data"] == data]
    x = rows[int(rng.integers(0, len(rows)))]
    return float(x["deg"]) if x["agree"] > R.SIDE_AGREE_MIN else None


# ── T1 자리 — 그릴 때 ──────────────────────────────────────────────────────
def region_masks(part: np.ndarray) -> dict[str, np.ndarray]:
    """자리의 종류마다 허용 칸: "part" = 부품 (과 테두리 REGION_MARGIN 칸) · "powder" = 부품의 안쪽 (테두리에서 그만큼 넘게 들어간 곳) 을 뺀 전부 · "any" = 전부."""
    m = _px(R.REGION_MARGIN, _scale(part))
    return {"part": ndi.binary_dilation(part, structure=_CC8, iterations=m),
            "powder": ~ndi.binary_erosion(part, structure=_CC8, iterations=m),
            "any": np.ones_like(part, dtype=bool)}


def allowed_masks(part: np.ndarray, abbrs: tuple[str, ...]) -> np.ndarray:
    """결함마다 놓일 수 있는 칸 (K, S, S) bool — `abbrs` 의 순서. 자리의 규칙 (T1) 만 건다.

    같은 쪽 (D1) 은 여기서 걸지 않는다: 그릴 때 부품의 반대쪽 칸을 막아 봤더니 모델이 결함을 허용된 쪽으로 옮겨 그리지 않고 그냥 잃었다 (SE 의 양이 절반 — RULES.md §4).
    그래서 그린 뒤에 부품마다 뒤집는다 (`face_side`).
    """
    reg = region_masks(part)
    return np.stack([reg[R.RULES[a].region] for a in abbrs])


# ── D1 같은 쪽 — 부품마다 뒤집는다 ──────────────────────────────────────────
def face_side(dec: np.ndarray, part: np.ndarray, abbrs: tuple[str, ...], side_deg: float) -> np.ndarray:
    """같은 쪽 결함 (SE · OM) 을 부품마다 좌우 · 상하로 뒤집어 `side_deg` 쪽을 보게 한다 (0 = 오른쪽 · 90 = 위 · ±180 = 왼쪽 · −90 = 아래).

    부품 (이어진 덩어리) 마다 그 결함의 무게중심이 부품의 테두리 상자 한가운데에서 어느 쪽으로 치우쳤는지 보고, 치우친 쪽이 `side_deg` 와 반대인 축을 뒤집는다
    (상자 한가운데를 기준으로 — 좌우 · 상하 대칭인 부품은 자기 자신 위로 옮겨진다). 어느 부품에 얼마나 있는가와 모양은 모델이 그린 그대로다.
    한가운데에 놓인 것 (치우침이 SIDE_MIN_OFFSET 미만 — 부품을 통째로 덮은 것 등) 은 건드리지 않는다. 뒤집은 칸이 부품 밖이거나 다른 결함 위면 그 칸은 버린다
    (대칭이 아닌 부품에서 잃는다 — 만든 맵에서 SE 의 11 – 13%. 줄마다 부품의 양 끝을 기준으로 뒤집는 방법은 덜 잃지만 (8%) 쪽의 일치도가 낮았다 — 0.77 대 0.84).

    학습의 좌우 · 상하 반전 증강이 레이어의 쪽을 네 방향으로 흩어 놓았다 — 모델이 부품마다 네 방향 가운데 하나를 고르는 것을 한 방향으로 되돌리는 셈이다.
    """
    out = dec.copy()
    lab, n = ndi.label(part, structure=_CC8)
    ks = [k for k, a in enumerate(abbrs, start=1) if R.RULES[a].same_side and (dec == k).any()]
    if n == 0 or not ks:
        return out
    uy, ux = -float(np.sin(np.radians(side_deg))), float(np.cos(np.radians(side_deg)))       # 그림의 세로는 아래가 +
    near = region_masks(part)["part"]
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        own = (lab[sl] == i) | ((lab[sl] == 0) & near[sl])                               # 이 부품의 칸과 그 테두리
        win = out[sl]
        h, w = own.shape
        moves = []
        for k in ks:
            m = (win == k) & own
            if m.sum() < R.SIDE_MIN_CELLS:
                continue
            yy, xx = np.nonzero(m)
            oy, ox = (yy.mean() - (h - 1) / 2) / max(h / 2, 1.0), (xx.mean() - (w - 1) / 2) / max(w / 2, 1.0)
            if np.hypot(oy, ox) < R.SIDE_MIN_OFFSET:
                continue
            fy = abs(uy) >= R.SIDE_AXIS_MIN and abs(oy) >= R.SIDE_AXIS_OFFSET and oy * uy < 0
            fx = abs(ux) >= R.SIDE_AXIS_MIN and abs(ox) >= R.SIDE_AXIS_OFFSET and ox * ux < 0
            if fy or fx:
                new = m[::-1] if fy else m
                moves.append((k, m, new[:, ::-1] if fx else new))
        for k, m, _ in moves:                                                             # 먼저 다 비우고 (같은 부품의 SE · OM 이 서로의 자리로 옮겨 갈 수 있다)
            win[m] = 0
        for k, _, new in moves:
            win[new & own & (win == 0)] = k
    return out


# ── T2 줄 ───────────────────────────────────────────────────────────────────
def _join_rows(m: np.ndarray, gap: int, axis: int) -> np.ndarray:
    """같은 줄 (axis = 1: 가로 줄) 위에서 gap 보다 짧게 끊긴 틈을 메운다. 줄의 굵기는 바꾸지 않는다."""
    st = np.ones((1, gap + 1) if axis == 1 else (gap + 1, 1), dtype=bool)
    closed = ndi.binary_erosion(ndi.binary_dilation(m, structure=st), structure=st, border_value=1)
    return m | closed


def _line_pieces(m: np.ndarray, min_len: int, min_aspect: float, axis: int) -> np.ndarray:
    """줄다운 조각만 남긴다 — 줄 방향의 길이가 min_len 이상이고 긴 변 / 짧은 변이 min_aspect 이상."""
    lab, n = ndi.label(m, structure=_CC8)
    if n == 0:
        return m
    keep = np.zeros(n + 1, dtype=bool)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        along, across = (w, h) if axis == 1 else (h, w)
        keep[i] = along >= min_len and along / across >= min_aspect
    return keep[lab]


def line_axis(abbr: str) -> int | None:
    """그 결함이 줄이면 줄이 뻗는 축 (1 = 가로 · 0 = 세로), 아니면 None."""
    shape = R.RULES[abbr].shape
    if shape not in ("line_parallel", "line_perpendicular"):
        return None
    par = 1 if R.RECOAT_AXIS == "horizontal" else 0
    return par if shape == "line_parallel" else 1 - par


# ── U1 넓은 영역 한두 군데 ──────────────────────────────────────────────────
def regions_of(m: np.ndarray, bridge: int) -> tuple[np.ndarray, np.ndarray]:
    """결함 m 의 영역 — 8-이웃으로 이어진 덩어리. 사이가 bridge 칸 이하로 떨어진 조각 (가는 부품이나 RS 줄이 가로지른 것) 은 한 영역으로 묶는다.

    돌려주는 값: (m 의 칸마다 영역 번호 1 … n · 그 밖은 0, 영역마다의 칸 수 — 번호 순).
    """
    wide = ndi.binary_dilation(m, structure=_CC8, iterations=(bridge + 1) // 2) if bridge > 0 else m
    lab, n = ndi.label(wide, structure=_CC8)
    lab = np.where(m, lab, 0)
    return lab, np.bincount(lab.ravel(), minlength=n + 1)[1:]


def _grow_many(seeds: list, passable: np.ndarray, free: np.ndarray, n_adds: list) -> list:
    """seed 마다 n_add 칸만큼 넓힐 때 새로 칠할 칸 — seed 에서 가까운 칸부터, passable 을 따라 번지며 (부품의 안쪽은 돌아간다) free 인 칸만 칠한다.

    한 걸음씩 번진다 (4-이웃 · 8-이웃을 번갈아 — 팔각형). 마지막 걸음의 띠는 seed 에서 가까운 칸부터 모자란 만큼만 칠한다.
    seed 가 여럿이면 (IS · PS) 한 걸음씩 번갈아 번진다 — 서로의 영역 (seed 와 새로 칠한 칸) 은 지나가지 않고, 먼저 닿은 쪽이 그 칸을 갖는다 (둘이 만나는 곳까지 나눠 갖는다).
    번질 곳이 없으면 (부품 · 다른 영역에 갇힌 자리) 거기서 멈춘다 — 그때는 n_add 를 다 채우지 못한다.
    """
    grown = [s.copy() for s in seeds]
    adds = [np.zeros_like(s) for s in seeds]
    left = [int(v) for v in n_adds]
    owned = np.zeros_like(free)
    for s in seeds:
        owned |= s
    live = [v > 0 for v in left]
    step = 0
    while any(live):
        for i in range(len(seeds)):
            if not live[i]:
                continue
            walk = (passable & ~owned) | grown[i]
            ring = ndi.binary_dilation(grown[i], structure=_CC4 if step % 2 == 0 else _CC8, mask=walk) & ~grown[i]
            if not ring.any():
                live[i] = False
                continue
            paint = ring & free & ~owned
            c = int(paint.sum())
            if c > left[i]:
                idx = np.flatnonzero(paint)
                d = ndi.distance_transform_edt(~seeds[i]).ravel()[idx]
                sel = idx[np.argsort(d, kind="stable")[:left[i]]]
                adds[i].flat[sel] = True
                owned.flat[sel] = True
                left[i] = 0
            else:
                adds[i] |= paint
                owned |= paint
                left[i] -= c
            grown[i] |= ring
            live[i] = left[i] > 0
        step += 1
    return adds


def _grow(seed: np.ndarray, passable: np.ndarray, free: np.ndarray, n_add: int) -> np.ndarray:
    """seed 하나를 n_add 칸만큼 넓힐 때 새로 칠할 칸 (`_grow_many` 의 seed 하나짜리)."""
    return _grow_many([seed], passable, free, [n_add])[0]


# ── U3 판 가장자리에서 굽은 경계로 ──────────────────────────────────────────
_OPPOSITE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}


def _pick_edge(cy: float, cx: float, used: list) -> str:
    """영역 (무게중심 cy · cx — 판 = 0 … 1) 이 들어올 가장자리: REGION_EDGES 가운데 가장 가까운 것. used (다른 결함이 이미 쓴 가장자리) 는 남은 것이 있으면 피한다.

    REGION_EDGES 에 없는 가장자리 (오른쪽) 에 가까운 영역은 맞은편에 가까운 것으로 친다 (좌우로 옮겨 놓는 셈 — 가장자리를 따라간 자리는 그대로).
    """
    dist = {"left": cx, "right": 1.0 - cx, "top": cy, "bottom": 1.0 - cy}
    for e, o in _OPPOSITE.items():
        if e not in R.REGION_EDGES and o in R.REGION_EDGES:
            dist[o] = min(dist[o], dist[e])
    cand = [e for e in R.REGION_EDGES if e not in used] or list(R.REGION_EDGES)
    return min(cand, key=lambda e: dist[e])


def _front_field(shape: tuple, edge: str, t0: float, aspect: float, phases) -> np.ndarray:
    """가장자리 `edge` 의 t0 (그 가장자리를 따라간 자리, 0 … 1) 에서 판 안으로 들어오는 영역의 "순서" — 값이 작은 칸부터 영역에 든다 (값 ≤ D 인 칸이 깊이 D 의 영역).

    반타원 (가장자리를 따라 반 너비 aspect × D · 판 안으로 깊이 D) 의 반지름을 방향마다 물결치게 한 것 (FRONT_WAVE). 가장자리의 점에서 보면 어느 방향으로도 한 번만 끊기는 모양이라
    영역이 한 덩어리이고 늘 그 가장자리에 닿는다. 판 밖으로 나가는 몫은 잘린다 (넓은 영역은 옆 가장자리에도 닿는다 — 사람 GT 의 큰 영역이 그렇다).
    """
    h, w = shape
    y = (np.arange(h, dtype=np.float64) + 0.5)[:, None] / h
    x = (np.arange(w, dtype=np.float64) + 0.5)[None, :] / w
    d, t = {"left": (x, y), "right": (1.0 - x, y), "top": (y, x), "bottom": (1.0 - y, x)}[edge]
    u = (t - t0) / aspect
    th = np.arctan2(d, u) + np.zeros((h, w))
    wave = 1.0 + R.FRONT_WAVE * sum(c * np.sin(f * th + p) for c, f, p in zip(R.FRONT_WAVE_MIX, R.FRONT_WAVE_FREQ, phases))
    return np.hypot(d, u) / wave


def _lay_front(field: np.ndarray, free: np.ndarray, target: int, max_regions: int, bridge: int) -> np.ndarray:
    """free 인 칸 가운데 field 가 작은 것부터 target 칸. 부품 · 다른 결함에 막혀 따로 떨어진 조각 가운데 판의 가장자리에 닿지 않은 것 (속이 빈 부품의 안쪽 등) 과,
    닿은 것이 max_regions 를 넘으면 작은 것을 버리고 그만큼 더 깊이 들어간다 (버린 칸은 다시 고르지 않는다 — 버릴 조각이 더 나오지 않을 때까지 되풀이한다.
    스무 번 안에 끝나지 않으면 마지막에 버린 만큼 모자란 채로 둔다). 가장자리에 닿은 조각이 하나도 없으면 (가장자리가 부품 · 다른 결함으로 덮인 판) 큰 조각을 남긴다."""
    idx = np.flatnonzero(free)
    order = idx[np.argsort(field.ravel()[idx], kind="stable")]
    banned = np.zeros(free.size, dtype=bool)
    sel = np.zeros(free.shape, dtype=bool)
    e = max(1, bridge // 2)
    border = np.zeros(free.shape, dtype=bool)
    border[:e] = border[-e:] = border[:, :e] = border[:, -e:] = True
    for _ in range(20):
        sel[:] = False
        sel.flat[order[~banned[order]][:target]] = True
        lab, sizes = regions_of(sel, bridge)
        at_edge = np.zeros(len(sizes) + 1, dtype=bool)
        at_edge[np.unique(lab[border & sel])] = True
        rank = sizes * (at_edge[1:] if at_edge[1:].any() else 1)          # 가장자리에 닿지 않은 조각은 0 — 남기지 않는다
        keep = [i + 1 for i in np.argsort(-rank, kind="stable")[:max_regions] if rank[i] > 0]
        drop = sel & ~np.isin(lab, keep)
        if not drop.any():
            break
        banned[np.flatnonzero(drop)] = True
        sel &= ~drop
    return sel


def _clear_spot(blocked: np.ndarray, t0: float) -> float | None:
    """가장자리의 한 줄에서 blocked (먼저 놓인 결함이 차지한 칸) 가 아닌 자리 가운데 t0 에 가장 가까운 곳 — t0 가 막혀 있으면 빈 구간 안으로 조금 (판의 0.1 까지) 들어간 자리. 다 막혔으면 None."""
    n = len(blocked)
    i = min(max(int(t0 * n), 0), n - 1)
    if not blocked[i]:
        return t0
    free = np.flatnonzero(~blocked)
    if len(free) == 0:
        return None
    j = int(free[np.argmin(np.abs(free - i))])
    step = 1 if j > i else -1
    run = 0
    while 0 <= j + step * (run + 1) < n and not blocked[j + step * (run + 1)]:
        run += 1
    return (j + step * min(run // 2, int(0.1 * n)) + 0.5) / n


def limit_regions(dec: np.ndarray, part: np.ndarray, abbrs: tuple[str, ...], keep_amount: bool | None = None,
                  size: bool | None = None, on: tuple[str, ...] | None = None, shape: bool | None = None, extents: dict | None = None) -> np.ndarray:
    """U1 · U2: `max_regions` 가 있는 결함 (IS · PS) 을 큰 영역 그 수만 남기고 모으고 (U1), `min_bed_share` 가 있으면 판의 그 몫 이상이 되게 넓힌다 (U2).

    U1  영역 (`regions_of`) 을 칸 수로 줄 세워 가장 큰 것을 남기고, 그다음 것들은 `max_regions` 개까지 — 첫째의 REGION_SECOND_MIN 배는 되는 것만 — 남긴다. 나머지 조각은 지운다.
        REGION_MIN_CELLS 에 못 미치는 영역은 가장 큰 것이어도 지운다 (점 같은 것은 "넓은 영역" 이 아니다 — 그런 것만 있던 맵에서는 그 결함이 없어진다).
        keep_amount (기본 `REGION_KEEP_AMOUNT`) 면 지운 칸 수만큼 남긴 영역을 넓힌다 — 레이어의 양은 모델이 그린 그대로이고 놓이는 방식만 바뀐다.
    U2  size (기본 `REGION_ENFORCE_SIZE`) 면 그 결함의 칸 수가 맵 전체의 `min_bed_share` (IS 0.40 · PS 0.20) 에 닿을 때까지 남긴 영역을 더 넓힌다.
        on (스위치를 켠 결함의 약어) 을 주면 켠 결함에만 건다 — 끈 결함의 남은 조각을 판의 40% 로 키우지 않는다 (None = 맵에 있는 것 전부에 건다).
        모델이 그 결함을 그리지 않은 맵 (남긴 영역이 없다) 에는 만들어 넣지 않는다. 넓힐 분말 칸이 모자라면 (부품이 판을 넓게 덮은 배치) 닿는 데까지만 넓힌다.
    넓히기 (`_grow_many`): 결함 없는 분말 칸만 칠한다 — 다른 결함 · 부품은 그대로 두고 그 너머로 번진다. **넓힌 자리의 모양은 규칙이 만든 것이다** (모델이 그린 것이 아니다 —
    U2 를 걸면 그 결함의 칸의 대부분이 그렇다). 넓히다가 다른 결함 너머에 따로 떨어져 칠해진 칸은 버린다 (영역이 늘지 않게 — 몇 칸이다. U2 는 그만큼을 다시 넓혀 채운다).
    이런 결함이 여럿이면 (IS · PS) 먼저 모두 조각을 지우고 그다음에 함께 넓힌다 — 한쪽을 넓힌 자리 안에 다른 쪽의 지워질 조각이 구멍으로 남지 않게.
    U3  shape (기본 `REGION_FROM_EDGE`) 면 `from_edge` 인 결함 (IS · PS) 은 넓히는 대신 **판의 가장자리에서 굽은 경계로 들어오는 영역으로 다시 놓는다**:
        U1 로 남긴 영역마다 가장 가까운 가장자리 (`_pick_edge` — REGION_EDGES 가운데) 를 고르고, 영역의 무게중심을 그 가장자리에 내린 자리에서 반타원꼴 · 물결치는 경계의
        영역 (`_front_field`) 을 위의 칸 수 (모델이 그린 양, U2 를 걸면 판의 그 몫) 가 될 때까지 판 안으로 들인다 — 결함 없는 분말 칸만 칠하고 (부품 · 다른 결함은 영역 안에 그대로 남는다)
        모델이 그린 칸은 지운다. 남긴 영역이 둘이면 하나씩 (칸 수를 남긴 크기대로 나눈다 — 같은 가장자리에서 만나면 한 영역이 된다). IS · PS 가 함께면 칸 수가 큰 쪽부터 놓고
        다음 것은 다른 가장자리에서 (먼저 놓인 것이 그 자리를 차지했으면 가장자리를 따라 빈 자리로 비켜서) 들어온다. 물결 · 반타원의 비는 남긴 영역의 자리 · 크기에서 정해진다 (같은 맵이면 같은 결과). **영역의 모양은 전부 규칙이 만든 것이다.**
        shape=False 는 U1 · U2 만이다 (모양을 넣기 전과 칸 하나 다르지 않다).
    extents (dict) 를 주면 U3 으로 놓은 결함마다 그 **범위** 를 적어 준다 — {약어: (S, S) bool}. 범위 = 순서 값 (field) 이 "칠해진 칸의 가장 큰 값" 이하인 칸:
        칠해진 분말 칸뿐 아니라 그 안의 부품 · 다른 결함 · 버린 조각 (부품에 갇힌 분말) 까지 든 한 덩어리다. U4 (`exposed_zone`) 가 쓴다. 맵은 바뀌지 않는다 (받아 적기만 한다).
        U3 을 끄거나 그 결함이 놓이지 않은 맵에서는 아무것도 적지 않는다.
    """
    out = dec.copy()
    keep_amount = R.REGION_KEEP_AMOUNT if keep_amount is None else keep_amount
    size = R.REGION_ENFORCE_SIZE if size is None else size
    shape = R.REGION_FROM_EDGE if shape is None else shape
    s = _scale(part)
    bridge = _px(R.REGION_BRIDGE, s)
    todo = []                                                    # (번호, 남긴 영역, 채울 칸 수)
    fronts = []                                                  # U3: (번호, 남긴 영역마다의 (무게중심 y · x, 칸 수), 채울 칸 수, 영역 수의 한도)
    sized = False
    for k, a in enumerate(abbrs, start=1):
        rule = R.RULES[a]
        if rule.max_regions is None:
            continue
        m = out == k
        n0 = int(m.sum())
        if n0 == 0:
            continue
        lab, sizes = regions_of(m, bridge)
        order = np.argsort(-sizes, kind="stable")
        if sizes[order[0]] < R.REGION_MIN_CELLS * s * s:
            out[m] = 0
            continue
        keep = [order[0] + 1] + [i + 1 for i in order[1:rule.max_regions] if sizes[i] >= max(R.REGION_SECOND_MIN * sizes[order[0]], R.REGION_MIN_CELLS * s * s)]
        kept = np.isin(lab, keep)
        n1 = int(kept.sum())
        out[m & ~kept] = 0
        target = n0 if keep_amount else n1
        if size and rule.min_bed_share is not None and (on is None or a in on):
            need = int(np.ceil(rule.min_bed_share * m.size))
            if need > target:
                target, sized = need, True
        if shape and rule.from_edge:
            cen = [(ndi.center_of_mass(lab == i), int(sizes[i - 1])) for i in keep]
            fronts.append((k, [((c[0] + 0.5) / m.shape[0], (c[1] + 0.5) / m.shape[1], n) for c, n in cen], target, rule.max_regions))
        elif target > n1:
            todo.append((k, kept, target))
    if todo:
        inner = ndi.binary_erosion(part, structure=_CC8, iterations=_px(R.REGION_MARGIN, s))
        for _ in range(3 if sized else 1):                       # 따로 떨어져 버린 칸만큼 다시 넓힌다 (U2 — 몫을 채우려고. U1 만일 때는 한 번)
            now = [out == k for k, _, _ in todo]
            short = [t - int(m.sum()) for m, (_, _, t) in zip(now, todo)]
            if max(short) <= 0:
                break
            adds = _grow_many(now, ~inner, (out == 0) & ~part, [max(v, 0) for v in short])
            grew = False
            for (k, kept, _), m, add in zip(todo, now, adds):
                lab2 = regions_of(m | add, bridge)[0]
                ok = add & np.isin(lab2, np.unique(lab2[kept]))
                grew |= bool(ok.any())
                out[ok] = k
            if not grew:
                break
    if fronts:
        for k, *_ in fronts:                                     # 모델이 그린 칸은 먼저 다 지운다 (서로의 자리에 놓일 수 있다)
            out[out == k] = 0
        used, laid = [], np.zeros(out.shape, dtype=bool)        # 먼저 놓인 결함이 쓴 가장자리 · 차지한 칸
        line = {"left": lambda a: a[:, 0], "right": lambda a: a[:, -1], "top": lambda a: a[0], "bottom": lambda a: a[-1]}
        for k, cen, target, max_r in sorted(fronts, key=lambda f: -f[2]):
            total = sum(n for _, _, n in cen)
            field, mine = None, []
            for cy, cx, n in cen:
                e = _pick_edge(cy, cx, used)
                t0 = _clear_spot(line[e](laid), cy if e in ("left", "right") else cx)
                if t0 is None:                                   # 그 가장자리를 먼저 놓인 결함이 다 차지했다 — 빈 자리가 있는 가장 가까운 가장자리로 (REGION_EDGES 밖이어도)
                    dist = {"left": cx, "right": 1.0 - cx, "top": cy, "bottom": 1.0 - cy}
                    for e2 in sorted(dist, key=dist.get):
                        t0 = _clear_spot(line[e2](laid), cy if e2 in ("left", "right") else cx)
                        if t0 is not None:
                            e = e2
                            break
                    else:
                        t0 = cy if e in ("left", "right") else cx
                mine.append(e)
                rng = np.random.default_rng([k, int(round(n / (s * s))), int(round(cy * 1e4)), int(round(cx * 1e4))])     # 맵의 크기와 무관하게 같은 모양
                aspect = float(rng.uniform(*R.FRONT_ASPECT))
                phases = rng.uniform(0.0, 2.0 * np.pi, len(R.FRONT_WAVE_FREQ))
                f = _front_field(out.shape, e, t0, aspect, phases) / np.sqrt(n / total)
                field = f if field is None else np.minimum(field, f)
            used += mine
            new = _lay_front(field, (out == 0) & ~part, target, max_r, bridge)
            out[new] = k
            laid |= new
            if extents is not None and new.any():
                extents[abbrs[k - 1]] = field <= field[new].max()
    return out


# ── U4 드러난 부품 ──────────────────────────────────────────────────────────
def exposed_zone(part: np.ndarray, extents: dict) -> np.ndarray:
    """U4: `exposes_parts` 인 결함 (IS · PS) 의 범위 안에 든 부품 칸 (bool, part 의 크기) — 분말에 덮이지 않아 도포 직후 사진에서 드러나는 부품이다.

    extents 는 `limit_regions(extents=…)` · `refine(extents=…)` 가 적어 준 {약어: 범위}. part 는 범위와 크기가 달라도 된다 (맵보다 큰 라벨의 격자 —
    범위를 최근접으로 늘인다. 모델들의 `compose_label` 이 칸별 클래스를 늘리는 것과 같은 대응이다).
    그 칸의 라벨을 `EXPOSED_PART_ABBR` (SE) 로 바꾸고 도포 직후 사진을 고치는 것은 부르는 쪽의 일이다 (`gen_dataset`).
    """
    zone = np.zeros(part.shape, dtype=bool)
    for a, e in extents.items():
        if not R.RULES[a].exposes_parts:
            continue
        iy = np.minimum(np.arange(part.shape[0]) * e.shape[0] // part.shape[0], e.shape[0] - 1)
        ix = np.minimum(np.arange(part.shape[1]) * e.shape[1] // part.shape[1], e.shape[1] - 1)
        zone |= e[iy][:, ix]
    return zone & part


# ── 그린 뒤 ─────────────────────────────────────────────────────────────────
def refine(dec: np.ndarray, part: np.ndarray, abbrs: tuple[str, ...], side_deg: float | None = None,
           join_lines: tuple[str, ...] = ("RS",), relabel_to: tuple[str, ...] | None = None, regions: bool = True,
           size: bool | None = None, on: tuple[str, ...] | None = None, shape: bool | None = None, extents: dict | None = None) -> np.ndarray:
    """그린 맵을 규칙대로 다듬는다.

    T1 · T3  자리 밖의 칸 — 다시 읽을 짝이 있으면 (SP ↔ OM) 그 결함으로, 없으면 지운다 (0 = 결함 없음 → 부품 배치의 값).
             relabel_to 를 주면 그 목록의 결함으로만 다시 읽는다 (나머지는 지운다) — 모델이 그릴 때는 스위치를 켠 결함만 준다 (끈 결함이 새로 생기지 않게)
    D1       side_deg 를 주면 같은 쪽 결함 (SE · OM) 을 부품마다 뒤집어 그 쪽을 보게 한다 (`face_side`)
    T2       `join_lines` 의 줄 결함 (기본 RS) — 끊긴 틈을 잇고 (결함 없는 칸만 메운다), 줄답지 않은 조각을 지운다
    U1       regions 면 `max_regions` 가 있는 결함 (IS · PS) 을 넓은 영역 한두 군데로 모은다 (`limit_regions` — 맨 나중에: 다른 결함의 칸은 건드리지 않는다)
    U2       그때 size (기본 `REGION_ENFORCE_SIZE`) 면 그 결함이 판의 `min_bed_share` (IS 40% · PS 20%) 이상이 되게 남긴 영역을 넓힌다. on = 스위치를 켠 결함 —
             주면 켠 결함에만 건다 (모델이 그릴 때는 준다). size=False 는 U1 만이다
    U3       shape (기본 `REGION_FROM_EDGE`) 면 그 영역을 판의 가장자리에서 굽은 경계로 들어오는 모양으로 다시 놓는다 (`from_edge` 인 결함 — IS · PS). shape=False 는 U1 · U2 만이다
    U4       extents (dict) 를 주면 U3 으로 놓은 영역의 범위를 적어 준다 (`limit_regions`) — 맵은 바뀌지 않는다. 범위 안의 부품 칸은 `exposed_zone` 이 돌려준다
    """
    out = dec.copy()
    s = _scale(part)
    reg = region_masks(part)
    idx = {a: k + 1 for k, a in enumerate(abbrs)}
    moved = []                                                    # (칸, 새 번호) — 한꺼번에 옮긴다 (SP → OM 으로 간 칸이 다시 OM → SP 로 가지 않게)
    for a, k in idx.items():
        rule = R.RULES[a]
        bad = (dec == k) & ~reg[rule.region]
        if not bad.any():
            continue
        to = rule.off_region.split(":")[1] if rule.off_region.startswith("relabel:") else None
        moved.append((bad, idx[to] if to in idx and (relabel_to is None or to in relabel_to) else 0))
    for bad, k in moved:
        out[bad] = k
    if side_deg is not None:
        out = face_side(out, part, abbrs, side_deg)
    for a in join_lines:
        if a not in idx or line_axis(a) is None:
            continue
        k, ax = idx[a], line_axis(a)
        m = out == k
        if not m.any():
            continue
        joined = m | (_join_rows(m, _px(R.LINE_JOIN_GAP, s), ax) & (out == 0))
        line = _line_pieces(joined, _px(R.LINE_MIN_LEN, s), R.LINE_MIN_ASPECT, ax)
        out[m & ~line] = 0
        out[line & (out == 0)] = k
    if regions:
        out = limit_regions(out, part, abbrs, size=size, on=on, shape=shape, extents=extents)
    return out


# ── 점검 ────────────────────────────────────────────────────────────────────
def side_agreement(m: np.ndarray, part: np.ndarray, min_part: int = 40, min_cells: int = 3, min_off: float = 0.15) -> dict | None:
    """결함 m 이 부품들의 같은 쪽에 놓였는가 — 부품마다 (결함 무게중심 − 부품 무게중심) / 테두리 상자의 반 → 단위 벡터의 평균.

    돌려주는 값: {"parts": 치우쳐 놓인 부품 수, "agree": 평균 벡터의 길이 (1 = 모두 같은 쪽), "deg": 평균 방향}. 그런 부품이 셋에 못 미치면 None.
    """
    s = _scale(part)
    lab, n = ndi.label(part, structure=_CC8)
    if n == 0 or not m.any():
        return None
    idx = np.arange(1, n + 1)
    psz = ndi.sum(np.ones_like(lab), lab, idx)
    keep = idx[psz >= min_part * s * s]
    if len(keep) == 0:
        return None
    has = ndi.sum(m, lab, keep) >= min_cells
    if has.sum() < 3:
        return None
    ids = keep[has]
    pc = np.array(ndi.center_of_mass(part, lab, ids))
    dc = np.array(ndi.center_of_mass(m, lab, ids))
    sl = ndi.find_objects(lab)
    half = np.array([[(sl[i - 1][0].stop - sl[i - 1][0].start) / 2, (sl[i - 1][1].stop - sl[i - 1][1].start) / 2] for i in ids])
    off = (dc - pc) / np.maximum(half, 1.0)
    mag = np.linalg.norm(off, axis=1)
    ok = mag > min_off
    if ok.sum() < 3:
        return None
    mean = (off[ok] / mag[ok][:, None]).mean(0)
    return {"parts": int(ok.sum()), "agree": float(np.linalg.norm(mean)), "deg": float(np.degrees(np.arctan2(-mean[0], mean[1])))}


def check(dec: np.ndarray, part: np.ndarray, abbrs: tuple[str, ...]) -> dict:
    """맵 한 장이 규칙을 얼마나 지켰는가. 결함마다 {"cells", "off_region" (자리 밖의 칸 수)} 와, 줄 결함은 줄의 모양, 같은 쪽 결함은 쪽의 일치도,
    영역 수의 규칙이 있는 결함 (IS · PS) 은 {"regions" (영역 수), "top_share" (큰 영역 `max_regions` 개에 든 칸의 몫), "bed_share" (맵 전체에서 그 결함이 차지하는 몫), "min_bed_share" (U2 가 요구하는 몫 — 없으면 None)},
    가장자리에서 들어오는 결함 (U3) 은 {"edge_share" (판의 가장자리 — 바깥 2 칸 — 에 닿은 영역에 든 칸의 몫)}."""
    s = _scale(part)
    reg = region_masks(part)
    out = {}
    for k, a in enumerate(abbrs, start=1):
        m = dec == k
        n = int(m.sum())
        if n == 0:
            continue
        rule = R.RULES[a]
        rec = {"cells": n, "off_region": int((m & ~reg[rule.region]).sum())}
        ax = line_axis(a)
        if ax is not None:
            lab, npc = ndi.label(m, structure=_CC8)
            size = np.bincount(lab.ravel())[1:]
            along = np.array([(sl[ax].stop - sl[ax].start) for sl in ndi.find_objects(lab)])
            across = np.array([(sl[1 - ax].stop - sl[1 - ax].start) for sl in ndi.find_objects(lab)])
            order = np.argsort(along)
            cw = np.cumsum(size[order]) / size.sum()
            rec.update({"pieces": int(npc), "len_median_by_cells": float(along[order][np.searchsorted(cw, 0.5)] / s),
                        "not_line_cells": int(size[(along < R.LINE_MIN_LEN * s) | (along / across < R.LINE_MIN_ASPECT)].sum())})
        if rule.same_side:
            rec["side"] = side_agreement(m, part)
        if rule.max_regions is not None:
            lab, size = regions_of(m, _px(R.REGION_BRIDGE, s))
            if rule.from_edge:
                e = _px(2, s)
                border = np.zeros_like(m)
                border[:e] = border[-e:] = border[:, :e] = border[:, -e:] = True
                touch = np.unique(lab[border & m])
                rec["edge_share"] = float(np.isin(lab, touch[touch > 0]).sum() / n)
            size = np.sort(size)[::-1]
            size = size[size > 0]
            rec.update({"regions": int(len(size)), "top_share": float(size[:rule.max_regions].sum() / n), "bed_share": float(n / m.size), "min_bed_share": rule.min_bed_share})
        out[a] = rec
    return out
