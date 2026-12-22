"""결함 생성 규칙의 표 — 결함 맵 (라벨 맵) 을 만들 때 지키는 규칙 (값의 단일 출처). 설명 · 근거 · 측정은 같은 폴더의 `RULES.md`.

규칙의 두 갈래:
    T  분류 체계의 정의에서 온 것 — `docs/DEFECT_TAXONOMY.md` §3 · §4, `docs/DEFSEGAM_CLASS_UPDATE.md` §3, 데이터셋의 `classes.json` (pbf-2026.11),
       DIVA 의 `schema_pbf_2026_11.json` (형태 힌트 `shape`)
    D  분류 체계에는 없고 사람 GT 319 레이어에서 잰 것 (2026-12-13) — `RULES.md` §3
    U  사용자가 준 것 (2026-12-13) — `RULES.md` §3 의 U1 (넓은 영역 한두 군데 — 사람 GT 의 측정이 뒷받침한다) · U2 (규모 — 사람 GT 의 라벨과는 다르다) ·
       U3 (모양 — 판 가장자리에서 굽은 경계로 들어온다. 사람 GT 의 측정이 뒷받침한다) ·
       U4 (드러난 부품 — IS · PS 의 범위 안의 부품은 분말에 덮이지 않는다: 도포 직후 사진에서 드러나고 라벨은 SE. 2026-12-15, 사람 GT 의 측정이 뒷받침한다)

좌표: 맵은 **리코팅 축이 가로** 인 틀이다 (변환한 데이터셋 · 라벨 풀이 그렇다 — HBNU 는 옮길 때 시계 90° 돌렸다).
      `classes.json` 의 "본 데이터에서는 세로 줄무늬 = RS" 는 돌리기 전의 DIVA 방향을 말한다. 여기서는 RS = 가로 줄, RH = 세로 줄이다.
길이의 단위: 512² 맵의 칸. 다른 크기의 맵에는 `apply` 의 함수가 크기에 맞춰 늘인다.

이 폴더는 `gen_label` 의 두 모델 (`only_se_rs` · `all_8_defects`) 이 함께 쓴다 — 결함은 약어 (IS · PS · …) 로 가리킨다. 모델의 코드를 임포트하지 않는다 (numpy · scipy 만).
"""
from __future__ import annotations

from dataclasses import dataclass

RECOAT_AXIS = "horizontal"           # 맵에서의 리코팅 축. RS 는 이 축과 평행한 줄, RH 는 수직인 줄


@dataclass(frozen=True)
class DefectRule:
    abbr: str
    name: str
    image: str            # 기준 이미지 — scanning (용융 직후) | deposition (도포 직후) | both.  맵의 규칙에는 쓰지 않는다 (사진을 그리는 쪽의 일 — 기록)
    region: str           # T1: 놓일 수 있는 자리 — "part" (부품 위) | "powder" (분말 위) | "any"
    shape: str            # T2: 형태 — area | line_parallel | line_perpendicular | spots | blob  (DIVA 스키마의 shape)
    off_region: str       # T3: 자리 밖에 그려진 칸의 처리 — "erase" (부품 배치의 값으로 되돌린다) | "relabel:<약어>" (정의에 따라 그 결함으로 다시 읽는다)
    same_side: bool       # D1: 한 레이어의 모든 부품에서 같은 쪽에 놓인다
    criteria_ko: str      # classes.json 의 레이블링 기준 (그대로)
    basis: str            # 규칙의 근거
    max_regions: int | None = None      # U1: 한 레이어에 넓은 영역 이 수까지로만 놓인다 (None = 이 규칙이 없다)
    min_bed_share: float | None = None  # U2: 그 결함이 놓이면 베드 (판 — 맵 전체) 의 이 몫 이상을 덮는다 (None = 이 규칙이 없다). 켠 결함에만 건다
    from_edge: bool = False             # U3: 영역이 판의 가장자리에서 굽은 경계로 들어온다 (판 한가운데의 덩어리가 아니다)
    exposes_parts: bool = False         # U4: 이 결함의 범위 안에 든 부품은 분말에 덮이지 않는다 — 도포 직후 사진에서 드러나고, 라벨은 `EXPOSED_PART_ABBR` (SE) 다


RULES: dict[str, DefectRule] = {r.abbr: r for r in (
    DefectRule("IS", "Incomplete Spreading", "deposition", "powder", "area", "erase", False,
               "파우더 영역에 덮이다 만 미세한 자국(라인)이 남음",
               "정의가 '파우더 영역'. 부품 위의 덮이지 않은 자리는 SE 다 (TAXONOMY §4.3). "
               "넓은 영역 한두 군데로 생긴다 — 자잘하게 여러 군데가 아니다. 베드 전체의 40% 이상이 안 덮이는 경우다 — 40% 이상으로 생성한다. "
               "판 가장자리에서 굽은 경계로 들어온다 (사용자, 2026-12-13). "
               "범위 안에 든 부품은 덮이지 않아 도포 직후 사진에서 드러난다 — 그 부품은 SE 로 칠한다 (사용자, 2026-12-15)",
               max_regions=2, min_bed_share=0.40, from_edge=True, exposes_parts=True),
    DefectRule("PS", "Powder Slumping", "both", "powder", "area", "erase", False,
               "Incomplete Spreading 와 다르게 그림자가 지고 경사면이 있음",
               "분말이 무너져 내린 형상 (TAXONOMY §3 의 Powder Collapse) — 분말의 결함. 사람 GT 에서 부품 안쪽의 PS 칸 0.0%. "
               "IS 처럼 넓은 영역 한두 군데로 생긴다 — IS 보다는 덜 넓다. 베드의 20% 이상으로 생성한다 (사용자, 2026-12-13 — 처음에는 \"10% 정도\" 라 했고 규칙으로 걸며 20% 이상으로 정했다). "
               "IS 와 같이 판 가장자리에서 굽은 경계로 들어온다 (사용자, 2026-12-13). "
               "IS 와 같이 범위 안에 든 부품은 도포 직후 사진에서 드러난다 — SE 로 칠한다 (사용자, 2026-12-15)",
               max_regions=2, min_bed_share=0.20, from_edge=True, exposes_parts=True),
    DefectRule("RS", "Recoater Streaking", "both", "any", "line_parallel", "erase", False,
               "리코팅 방향 줄무늬. 완전한 직선",
               "리코팅 방향과 평행한 완전한 직선 (TAXONOMY §4.1) — 분말과 부품을 가리지 않고 지나간다 (사람 GT 의 RS 칸의 5.8% 가 부품 안쪽)"),
    DefectRule("RH", "Recoater Hopping", "both", "any", "line_perpendicular", "erase", False,
               "리코팅 방향과 수직인 줄무늬. 살짝 꼬불꼬불함",
               "리코팅 방향과 수직인 반복 줄무늬 (TAXONOMY §4.1). 맵에서는 줄이 뭉친 띠로 칠해진 것이 많아 모양은 점검만 한다 (RULES.md §2 의 T2)"),
    DefectRule("SE", "Super Elevation", "deposition", "part", "area", "erase", True,
               "Deposition 에서 파우더에 안덮힌 모든 출력물 부분을 표시하면 됨",
               "파트가 파우더 위로 돌출된 것 — 부품 위 (TAXONOMY §4.3). 떨어져 나온 조각은 DB 다 (CLASS_UPDATE §3.3)"),
    DefectRule("SP", "Spatter", "scanning", "powder", "spots", "relabel:OM", False,
               "파우더 영역 에 재가 날린 것처럼 보이는 거뭇한 형상",
               "거뭇한 자국이 분말 위면 SP, 부품 위면 OM (TAXONOMY §4.2 — 영역으로 가른다)"),
    DefectRule("OM", "Over Melting", "scanning", "part", "area", "relabel:SP", True,
               "파트 영역 위에 거뭇하게 탄 자국이 보임",
               "거뭇한 자국이 부품 위면 OM, 분말 위면 SP (TAXONOMY §4.2)"),
    DefectRule("DB", "Debris", "both", "powder", "blob", "erase", False,
               "파우더면에 불규칙한 덩어리나 조각 이 포착됨",
               "정의가 '파우더면'. 제자리의 파트가 드러난 것은 SE, 떨어져 나온 조각이 DB (CLASS_UPDATE §3.3)"),
)}

# ── T1 자리 ──
REGION_MARGIN = 1          # 부품의 테두리에서 이만큼 (칸) 은 양쪽 결함 모두 봐준다. 사람 GT: 부품 결함 (SE · OM) 이 부품에서 1 칸 넘게 나간 칸 0.0%,
                           # 분말 결함 (IS · PS · SP · DB) 이 부품에서 1 칸 넘게 들어간 칸 0.0 – 0.6%

# ── T2 줄 (RS) ──  사람 GT 의 RS: 칸의 절반이 길이 493 칸 (판 너비 512) 이상의 줄에 있다 · 긴 변 / 짧은 변이 3 에 못 미치는 조각은 칸의 0.1%
LINE_JOIN_GAP = 48         # 같은 줄 위에서 이보다 짧게 끊긴 틈은 잇는다 (모델은 줄을 토막 내 그린다 — 칸 가중 길이의 중앙값 150)
LINE_MIN_LEN = 48          # 이은 뒤에도 이보다 짧은 조각은 줄이 아니다 — 지운다 (사람 GT 의 RS 칸의 1.3% 가 이런 조각에 있다)
LINE_MIN_ASPECT = 3.0      # 긴 변 / 짧은 변이 이보다 작은 조각도 지운다

# ── D1 같은 쪽 (SE · OM) ──  사람 GT: SE 가 여러 부품에 있는 레이어에서 부품마다의 "결함 무게중심 − 부품 무게중심" 방향이 거의 같다 (일치도 중앙값 0.89 – 0.95),
#                            같은 공정이면 층이 달라도 같고, SE 와 OM 의 쪽도 같다. 모델은 부품마다 무작위로 놓는다 (0.26 – 0.31).
#                            적용: 쪽 (방향) 을 받아 부품마다 결함을 좌우 · 상하로 뒤집어 그 쪽을 보게 한다 (`apply.face_side`)
SIDE_MIN_CELLS = 3          # 부품 안의 결함이 이만큼은 돼야 쪽을 본다
SIDE_MIN_OFFSET = 0.15      # 결함의 무게중심이 부품 (테두리 상자) 한가운데에서 이만큼 (상자 반 너비 = 1) 은 치우쳐야 쪽이 있다고 본다 — 그 아래는 건드리지 않는다
SIDE_AXIS_MIN = 0.2         # 쪽의 방향이 한 축에 거의 나란하면 (다른 축 성분이 이 값 미만) 그 다른 축으로는 뒤집지 않는다
SIDE_AXIS_OFFSET = 0.05     # 한 축으로 뒤집으려면 그 축으로 이만큼은 치우쳐 있어야 한다
SIDE_AGREE_MIN = 0.6       # 사람 GT 의 레이어를 "같은 쪽" 으로 치는 일치도 — 쪽의 표 (`side_directions.json`) 에서 이 값을 넘는 레이어만 방향을 준다

# ── U1 넓은 영역 한두 군데 (IS · PS) ──  사용자: "IS 는 넓은 영역이 한두 군데 정도만 생기지, 자잘자잘하게 여러 군데가 생기지 않는다" · "PS 도 똑같다.
#                                  그런데 PS 는 IS 보다는 조금 덜 넓은 영역일 수도 있다 — IS 가 베드 전체에서 40% 이상 안 덮이는 경우라면 PS 는 10% 정도" (2026-12-13).
#                                  사람 GT: IS (51 장) 영역 수의 중앙값 1 · 큰 영역 둘이 칸의 99%, PS (64 장) 2 · 100%. 모델 (guidance 4): IS 17 – 21 영역 · PS 15 – 17 영역.
#                                  적용: 큰 영역 `max_regions` 개만 남기고 나머지를 지운 뒤, 지운 만큼 남긴 영역을 넓힌다 (`apply.limit_regions`).
#                                  규모는 U2 가 건다 (아래) — U1 만으로는 넓이를 요구하지 않고 레이어의 양을 모델이 그린 그대로 둔다
REGION_BRIDGE = 4           # 사이가 이만큼 (칸) 이하로 떨어진 조각은 한 영역으로 센다 (가는 부품 · RS 줄이 가로지른 것)
REGION_MIN_CELLS = 16       # 이보다 작은 영역은 가장 큰 것이어도 지운다 (4 × 4 칸 — 점 같은 것은 "넓은 영역" 이 아니다. 스위치를 끈 맵에 남는 1 – 5 칸짜리가 이것이다)
REGION_SECOND_MIN = 0.1     # 둘째 영역은 첫째의 이만큼은 돼야 남긴다 (그보다 작으면 한 군데만 — 사람 GT 에서 둘째 / 첫째의 중앙값이 0.01 이다)
REGION_KEEP_AMOUNT = True   # 지운 조각의 칸 수만큼 남긴 영역을 넓혀 레이어의 양을 지킨다 (False = 지우기만 — 만든 맵의 IS 가 절반으로 준다)

# ── U2 규모 (IS · PS) ──  사용자: "IS 는 40% 이상, PS 는 20% 이상으로 생성되도록 규모도 규칙으로 걸어줘" (2026-12-13 저녁. 그 전의 말: "IS 가 베드 전체에서 40% 이상
#                      안 덮이는 경우라면 PS 는 10% 정도" — 그때는 적어만 두고 걸지 않았다). 값은 결함마다 `DefectRule.min_bed_share` (IS 0.40 · PS 0.20) — 베드 = 맵 전체.
#                      적용: U1 로 남긴 영역을 그 결함의 칸 수가 맵의 그 몫에 닿을 때까지 넓힌다 (`apply.limit_regions` — U1 의 넓히기와 같은 방법: 결함 없는 분말 칸만 칠한다).
#                      스위치를 켠 결함에만 건다 (끈 결함의 남은 조각을 판의 40% 로 키우지 않는다). 모델이 그 결함을 그리지 않은 맵에는 만들어 넣지 않는다.
#                      **사람 GT 의 라벨은 이 규모가 아니다** (맵 전체에 대한 몫의 중앙값: IS 3.0% · PS 13.4%. IS 40% 이상은 51 장 가운데 2 장) — 사용자의 결정으로 건다.
#                      만든 맵에서는 그 결함의 칸의 대부분이 규칙이 넓힌 칸이다 (모델이 그리는 IS 는 판의 1 – 5% — 자리는 모델이, 넓이는 규칙이 정한다)
REGION_ENFORCE_SIZE = True  # 규모의 규칙을 건다 (False = U1 만 — 영역 수만 맞추고 양은 모델이 그린 그대로)

# ── U3 모양 (IS · PS) ──  사용자: "판 가장자리에서 굽은 경계로 들어오도록 모양도 규칙으로 걸어줘" (2026-12-13 밤). 걸리는 결함은 `DefectRule.from_edge` (IS · PS).
#                      사람 GT: 가장 큰 영역이 판의 가장자리에 닿은 맵 — IS 71% (HBNU) · 78% (기존 GT), PS 81% · 100%. 가장 많이 덮은 가장자리는 **왼쪽** 이 가장 많고
#                      (IS 38 – 44% · PS 24 – 32%) 오른쪽은 거의 없다 (IS 0% · PS 3 – 12%), 그 가장자리는 영역의 무게중심에서 가장 가까운 가장자리다 (77 – 100%).
#                      경계는 곧은 띠가 아니다 — 가장자리에서 잰 깊이의 평균 / 최대가 0.5 – 0.8 (반타원이면 0.79).
#                      적용 (`apply.limit_regions` 의 shape): U1 로 남긴 영역마다 **그 영역에서 가장 가까운 가장자리** 의, 영역의 무게중심을 그 가장자리에 내린 자리에서
#                      반타원꼴 (경계가 물결치는) 의 영역이 판 안으로 들어오게 다시 놓는다 — 칸 수 (모델이 그린 양, U2 를 걸면 판의 그 몫) 는 그대로, 결함 없는 분말 칸만 칠한다.
#                      모델이 그린 덩어리는 "어느 가장자리의 어디쯤에서 들어오는가" 만 정하고 지워진다 — **영역의 모양은 전부 규칙이 만든 것이다**
REGION_FROM_EDGE = True                     # 모양의 규칙을 건다 (False = U1 · U2 만 — 남긴 영역을 제자리에서 팔각형으로 넓힌다. 모양을 넣기 전과 같다)
REGION_EDGES = ("left", "top", "bottom")    # 영역이 들어올 수 있는 가장자리. 맵의 틀 (리코팅 축이 가로) 에서 — 사람 GT 에서 오른쪽은 거의 없다.
                                            # 뺀 가장자리 (오른쪽) 에 가장 가까운 덩어리는 맞은편 (왼쪽) 으로 옮겨 놓는다 — 학습의 좌우 반전 증강이 왼쪽 · 오른쪽을 섞어 놓았다 (D1 과 같은 까닭)
FRONT_ASPECT = (1.0, 1.8)                   # 반타원의 "가장자리를 따라간 반 너비 / 판 안으로 들어온 깊이" — 영역마다 이 범위에서 하나 (영역의 자리에서 정해지는 값 — 같은 맵이면 같다)
FRONT_WAVE = 0.22                           # 경계의 물결 — 반타원의 반지름을 방향마다 이만큼까지 (±) 늘이고 줄인다
FRONT_WAVE_FREQ = (2.0, 5.0, 9.0)           # 물결의 굵기 (가장자리의 한쪽 끝에서 다른 쪽 끝까지 도는 사이의 굽이 — 큰 굽이 하나 · 중간 · 잔 것)
FRONT_WAVE_MIX = (0.5, 0.3, 0.2)            # 그 셋의 몫

# ── U4 드러난 부품 (IS · PS) ──  사용자: "IS 나 PS 범위에 파트영역이 포함될 경우, Deposition 이미지에서는 그 겹쳐진 영역의 파트 부분은 드러나야 정상" ·
#                           "드러난 부품을 Super Elevation 으로 다시 칠해줘" (2026-12-15 — 생성 데이터셋의 사진을 보고). 걸리는 결함은 `DefectRule.exposes_parts` (IS · PS).
#                           사람 GT: 넓은 IS · PS 영역에 깊이 든 부품은 도포 직후 사진에서 용융 직후만큼 보인다 (드러난 정도 0.9 – 1.1 — 영역 밖의 부품은 0.02 – 0.25).
#                           그 부품을 기존 GT 는 SE 로 칠했고 (95 – 100%) HBNU 는 대부분 Printed 로 두었다 — SE 로 칠하는 것은 사용자의 결정이고 SE 의 레이블링 기준과 맞는다.
#                           범위 = U3 이 영역을 놓을 때의 순서 값이 "칠해진 칸의 가장 큰 값" 이하인 칸 — 부품 · 다른 결함 · 버린 조각까지 든 한 덩어리 (`limit_regions(extents=…)`).
#                           결함 자체는 전처럼 분말 칸에만 칠한다 (T1). 적용: `apply.exposed_zone` 이 범위 안의 부품 칸을 돌려주고, 그 칸의 Printed 를 SE 로 바꾸는 것과
#                           도포 직후 사진을 고치는 것은 그 맵으로 사진까지 만드는 쪽 (`gen_dataset`) 이 한다 — 결함 맵만 그리는 모델의 시트 (`--rules`) 에는 걸리지 않는다
EXPOSED_PART_ABBR = "SE"                    # 드러난 부품의 라벨

GT_SIDE_TABLE = "side_directions.json"      # 사람 GT 에서 잰 레이어별 쪽 (SE). `apply.pick_side` 가 읽는다
