"""규칙 U2 (규모) — IS · PS 를 둘 다 켠 경우 (뺀 65 배치에는 없다) 와 가장자리 경우 (짧은 점검 — 저장소 코드가 아니다. GPU 를 쓰지 않는다).

    ① 한 맵의 IS 와 다른 맵의 PS 를 한 배치에 겹쳐 놓고 규모의 규칙을 건다 — 둘 다 채우는가 (IS 40% · PS 20%)
    ② 스위치를 끈 결함에는 걸리지 않는가   ③ 두 배 크기의 맵 (1024²)   ④ 빈 분말 칸이 모자란 배치

    cd /home/taehoon && PYTHONPATH=$PWD DefSeg_AM/venv/bin/python <이 파일>      (CPU, 약 1분)

(2026-12-13 밤: 규칙을 부르는 곳마다 `shape=False` 를 더했다 — 그 뒤에 넣은 모양의 규칙 U3 없이, 이 점검을 한 때의 규칙으로 돈다. 모양의 점검은 `shape_check.py`.)
"""
import glob, time
import numpy as np
from DefSeg_AM.experiments.generators.gen_label.all_8_defects import config_labelmap_c8 as cfg
from DefSeg_AM.experiments.generators.gen_label.rules import apply as rules, defect_rules as R
AB = tuple(cfg.GEN_ABBRS); IS, PS = AB.index("IS") + 1, AB.index("PS") + 1
z = np.load(glob.glob(str(cfg.FIGURE_DIR / "map_c8_s512" / "**" / "rules_check_2026-12-13" / "maps_rules.npz"), recursive=True)[0])
part = z["part"].astype(bool); N = len(part)
real, sides = z["real"], z["sides"]
K = cfg.MIN_SWITCH_CELLS
on_all = np.stack([(real == k + 1).reshape(N, -1).sum(1) >= K for k in range(len(AB))], axis=1)
u1 = np.stack([rules.refine(z["g4_s1234__draw_raw"][i], part[i], AB, side_deg=float(sides[i]), relabel_to=tuple(a for a, v in zip(AB, on_all[i]) if v), size=False, shape=False) for i in range(N)])   # 규칙 전부, 규모만 끔
has_is = [i for i in range(N) if (u1[i] == IS).sum() >= 200]
has_ps = [i for i in range(N) if (u1[i] == PS).sum() >= 200]
print("IS 가 있는 맵", has_is, "PS 가 있는 맵", has_ps)
# ① 한 맵의 IS 와 다른 맵의 PS 를 한 배치 (IS 쪽의 부품) 에 겹쳐 놓는다 — PS 는 IS · 부품 · 다른 결함이 없는 칸에만
n_case = 0
for i in has_is:
    for j in has_ps[:6]:
        m = u1[i].copy()
        ps = (u1[j] == PS) & (m == 0) & ~part[i]
        if ps.sum() < 200: continue
        m[ps] = PS
        t0 = time.time()
        out = rules.limit_regions(m, part[i], AB, on=("IS", "PS"), shape=False)
        dt = time.time() - t0
        sh = {a: (out == k).mean() for a, k in (("IS", IS), ("PS", PS))}
        reg = {a: int((rules.regions_of(out == k, R.REGION_BRIDGE)[1] > 0).sum()) for a, k in (("IS", IS), ("PS", PS))}
        other_same = bool((out[(m != 0) & (m != IS) & (m != PS)] == m[(m != 0) & (m != IS) & (m != PS)]).all())
        on_part = int((np.isin(out, (IS, PS)) & ~np.isin(m, (IS, PS)) & part[i]).sum())
        free_left = ((out == 0) & ~part[i]).mean()
        n_case += 1
        flag = "" if sh["IS"] >= 0.4 - 1e-9 and sh["PS"] >= 0.2 - 1e-9 and max(reg.values()) <= 2 else "  ← 확인"
        print(f"IS#{i} + PS#{j}: IS {100 * sh['IS']:.2f}% ({reg['IS']} 영역) · PS {100 * sh['PS']:.2f}% ({reg['PS']} 영역) · 다른 결함 그대로 {other_same} · 부품 위 {on_part} · 남은 빈 분말 {100 * free_left:.0f}% · {1000 * dt:.0f} ms{flag}")
print("경우", n_case)
# ② 스위치를 끈 결함에는 걸리지 않는다 / on=None 이면 전부에 건다
i = has_is[0]
a = rules.limit_regions(u1[i], part[i], AB, on=("SE",), shape=False); b = rules.limit_regions(u1[i], part[i], AB, on=None, shape=False); c = rules.limit_regions(u1[i], part[i], AB, size=False, shape=False)
print(f"on 에 IS 가 없으면 그대로: {bool((a == c).all())} · on=None 이면 IS {100 * (b == IS).mean():.1f}%")
# ③ 두 배 크기의 맵 (1024²)
big, bp = np.kron(u1[i], np.ones((2, 2), np.uint8)), np.kron(part[i], np.ones((2, 2), bool))
t0 = time.time(); o = rules.limit_regions(big, bp, AB, on=("IS",), shape=False); print(f"1024²: IS {100 * (o == IS).mean():.2f}% · {int((rules.regions_of(o == IS, 8)[1] > 0).sum())} 영역 · {time.time() - t0:.1f}초")
# ④ 빈 분말 칸이 모자란 배치 — 부품이 판의 70% 를 덮는다
p2 = np.zeros((512, 512), bool); p2[40:470, 40:400] = True
m2 = np.zeros((512, 512), np.uint8); m2[480:500, 100:200] = IS
o2 = rules.limit_regions(m2, p2, AB, on=("IS",), shape=False)
print(f"부품 {100 * p2.mean():.0f}% 인 판: IS {100 * (o2 == IS).mean():.1f}% (빈 분말 칸 {100 * ((o2 == 0) & ~p2).mean():.1f}% 남음) — 닿는 데까지만")
