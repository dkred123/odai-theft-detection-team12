# 최종 확인 보고서 — v8.1 · v8.2 · v9 · v10 · v13 · v14 (같은 클립 · 확인한 라벨)

점수 = 정답 +1 · UNKNOWN +0.5 · 오경보 −0.5 · 놓침 −1 · 시각 틀림 0 (evaluate.py 기본 가중치) · 판정 지연 = 사라진 시각(t_take) → 판정 (제약 P95 < 5 s) · 메모리 = 보드 전체 RAM 최대 (제약 < 7 GB)

## 1. 최종 구성 고르기 (P, 4세트 143클립)

| 버전 | 새1 (20, 처음 보는 장면) | 새2 (39, 처음 보는 장면) | 녹화 (52) | 예전 (32) | 합계 | 놓침 | 오경보 | 시각 틀림 | UNKNOWN | 점수 | 판정 지연 P95 | VLM 호출 | 메모리 MB | 제약 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v8.1 | 15/20 | 19/39 | 51/52 | 32/32 | **117/143** | 9 | 6 | 9 | 2 | 106.0 | 4.24 | 93 | 4277 | ✓ |
| v8.2 | 17/20 | 36/39 | 51/52 | 31/32 | **135/143** | 5 | 2 | 1 | 0 | 129.0 | 4.07 | 553 | 4082 | ✓ |
| v9 | 17/20 | 36/39 | 51/52 | 31/32 | **135/143** | 5 | 2 | 1 | 0 | 129.0 | 4.00 | 557 | 4134 | ✓ |
| v10 | 17/20 | 37/39 | 51/52 | 31/32 | **136/143** | 4 | 2 | 1 | 0 | 131.0 | 4.00 | 542 | 4206 | ✓ |
| v13 | 20/20 | 39/39 | 51/52 | 31/32 | **141/143** | 0 | 1 | 1 | 0 | 140.5 | 4.00 | 521 | 4129 | ✓ |
| v14 | 20/20 | 39/39 | 51/52 | 32/32 | **142/143** | 0 | 0 | 1 | 0 | 142.0 | 4.00 | 358 | 4077 | ✓ |

**고른 버전: v14** — 제약 통과 버전 중 점수가 가장 높음 (같으면 VLM 호출이 적은 쪽, 그래도 같으면 새 버전). v8.2: 제약 통과, 점수 129.0, VLM 553회 · v9: 제약 통과, 점수 129.0, VLM 557회 · v10: 제약 통과, 점수 131.0, VLM 542회 · v13: 제약 통과, 점수 140.5, VLM 521회 · v14: 제약 통과, 점수 142.0, VLM 358회

## 2. 실험군 — v14 (v8.1과 같은 클립 비교)

| 세트 | 버전 | 실험군 | 정답 | 도난 | 주인 | hard(T2–T5) | 놓침 | 오경보 | 시각 틀림 | UNKNOWN | VLM 호출 | 판정 지연 P95 | E2E P95 (실시간=벽시계) | 메모리 MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 새1 (20, 처음 보는 장면) | v8.1 | B1 | 15/20 | 5/10 | 10/10 | 3/8 | 5 | 0 | 0 | 0 | 0 | 3.71 | 3.71 | 1886 |
| 새1 (20, 처음 보는 장면) | v8.1 | P | 15/20 | 5/10 | 10/10 | 3/8 | 5 | 0 | 0 | 0 | 14 | 3.71 | 3.97 | 4097 |
| 새1 (20, 처음 보는 장면) | v8.1 | B3 | 15/20 | 5/10 | 10/10 | 3/8 | 5 | 0 | 0 | 0 | 29 | 3.71 | 4.38 | 4032 |
| 새1 (20, 처음 보는 장면) | v8.1 | P 실시간 | 15/20 | 5/10 | 10/10 | 3/8 | 5 | 0 | 0 | 0 | 14 | 4.11 | 4.32 | 4073 |
| 새1 (20, 처음 보는 장면) | v14 | B1 | 16/20 | 6/10 | 10/10 | 4/8 | 4 | 0 | 0 | 0 | 0 | 3.47 | 3.65 | 1900 |
| 새1 (20, 처음 보는 장면) | v14 | P | 20/20 | 10/10 | 10/10 | 8/8 | 0 | 0 | 0 | 0 | 51 | 3.47 | 3.74 | 4075 |
| 새1 (20, 처음 보는 장면) | v14 | B3 | 20/20 | 10/10 | 10/10 | 8/8 | 0 | 0 | 0 | 0 | 69 | 3.47 | 3.75 | 4033 |
| 새1 (20, 처음 보는 장면) | v14 | P 실시간 | 20/20 | 10/10 | 10/10 | 8/8 | 0 | 0 | 0 | 0 | 50 | 3.70 | 3.88 | 4080 |
| 새2 (39, 처음 보는 장면) | v8.1 | B1 | 19/39 | 7/20 | 12/19 | 7/15 | 4 | 6 | 8 | 2 | 0 | 4.64 | 4.64 | 1924 |
| 새2 (39, 처음 보는 장면) | v8.1 | P | 19/39 | 7/20 | 12/19 | 7/15 | 4 | 6 | 8 | 2 | 33 | 4.64 | 4.64 | 4104 |
| 새2 (39, 처음 보는 장면) | v8.1 | B3 | 19/39 | 7/20 | 12/19 | 7/15 | 4 | 6 | 8 | 2 | 93 | 4.64 | 4.92 | 4109 |
| 새2 (39, 처음 보는 장면) | v8.1 | P 실시간 | 20/39 | 8/20 | 12/19 | 8/15 | 2 | 5 | 9 | 3 | 16 | 5.16 | 5.38 | 4277 |
| 새2 (39, 처음 보는 장면) | v14 | B1 | 37/39 | 19/20 | 18/19 | 14/15 | 1 | 1 | 0 | 0 | 0 | 3.09 | 3.13 | 1907 |
| 새2 (39, 처음 보는 장면) | v14 | P | 39/39 | 20/20 | 19/19 | 15/15 | 0 | 0 | 0 | 0 | 104 | 3.09 | 4.06 | 4077 |
| 새2 (39, 처음 보는 장면) | v14 | B3 | 39/39 | 20/20 | 19/19 | 15/15 | 0 | 0 | 0 | 0 | 156 | 3.09 | 5.44 | 4081 |
| 새2 (39, 처음 보는 장면) | v14 | P 실시간 | 39/39 | 20/20 | 19/19 | 15/15 | 0 | 0 | 0 | 0 | 103 | 4.39 | 4.60 | 4124 |
| 녹화 (52) | v8.1 | B1 | 46/52 | 17/23 | 29/29 | 13/19 | 5 | 0 | 1 | 0 | 0 | 4.27 | 4.27 | 1910 |
| 녹화 (52) | v8.1 | P | 51/52 | 22/23 | 29/29 | 18/19 | 0 | 0 | 1 | 0 | 20 | 4.27 | 4.54 | 4152 |
| 녹화 (52) | v8.1 | B3 | 51/52 | 22/23 | 29/29 | 18/19 | 0 | 0 | 1 | 0 | 84 | 4.27 | 4.79 | 4396 |
| 녹화 (52) | v8.1 | P 실시간 | 51/52 | 22/23 | 29/29 | 18/19 | 0 | 0 | 1 | 0 | 14 | 4.55 | 4.74 | 4350 |
| 녹화 (52) | v14 | B1 | 46/52 | 17/23 | 29/29 | 13/19 | 5 | 0 | 1 | 0 | 0 | 4.05 | 4.17 | 1937 |
| 녹화 (52) | v14 | P | 51/52 | 22/23 | 29/29 | 18/19 | 0 | 0 | 1 | 0 | 121 | 4.05 | 4.79 | 4075 |
| 녹화 (52) | v14 | B3 | 51/52 | 22/23 | 29/29 | 18/19 | 0 | 0 | 1 | 0 | 188 | 4.05 | 5.38 | 4068 |
| 녹화 (52) | v14 | P 실시간 | 50/52 | 22/23 | 28/29 | 18/19 | 0 | 1 | 1 | 0 | 116 | 4.64 | 4.85 | 4155 |
| 예전 (32) | v8.1 | P | 32/32 | 16/16 | 16/16 | 11/11 | 0 | 0 | 0 | 0 | 26 | 3.15 | 3.37 | 4277 |
| 예전 (32) | v14 | P | 32/32 | 16/16 | 16/16 | 11/11 | 0 | 0 | 0 | 0 | 82 | 3.15 | 3.62 | 4061 |

### 합계 (v14, 새1 + 새2 + 녹화 = 111클립)

| 실험군 | 정답 | hard(T2–T5) | 놓침 | 오경보 | VLM 호출 | 판정 지연 P95 | E2E P95 | 메모리 MB |
|---|---|---|---|---|---|---|---|---|
| B1 | 99/111 | 31/42 | 10 | 1 | 0 | 4.01 | 4.12 | 1937 |
| P | 110/111 | 41/42 | 0 | 0 | 276 | 4.01 | 4.51 | 4077 |
| B3 | 110/111 | 41/42 | 0 | 0 | 413 | 4.01 | 5.36 | 4081 |
| P 실시간 | 109/111 | 41/42 | 0 | 1 | 269 | 4.47 | 4.70 | 4155 |

## 3. 유형별 정답 (P, 4세트)

| 유형 | v8.1 | v8.2 | v9 | v10 | v13 | v14 |
|---|---|---|---|---|---|---|
| T1 | 10/15 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 |
| T2 | 8/11 | 9/11 | 9/11 | 9/11 | 11/11 | 11/11 |
| T3 | 11/15 | 14/15 | 14/15 | 14/15 | 15/15 | 15/15 |
| T4 | 12/16 | 15/16 | 15/16 | 16/16 | 16/16 | 16/16 |
| T5 | 8/11 | 9/11 | 9/11 | 9/11 | 10/11 | 10/11 |
| T6 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| N1 | 19/23 | 21/23 | 21/23 | 21/23 | 22/23 | 23/23 |
| N2 | 20/21 | 21/21 | 21/21 | 21/21 | 21/21 | 21/21 |
| N3 | 7/9 | 9/9 | 9/9 | 9/9 | 9/9 | 9/9 |
| N4 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| N5 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| N6 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |

## 4. 틀린 클립과 원인 (v14, P · B3)

- **P · 새1 (20, 처음 보는 장면)**: 없음
- **P · 새2 (39, 처음 보는 장면)**: 없음
- **P · 녹화 (52)**: c020_T5_on(T5) THEFT — 도난 시각 틀림 (가려진 채 집음 · 들었다 놓기)
- **P · 예전 (32)**: 없음
- **B3 · 새1 (20, 처음 보는 장면)**: 없음
- **B3 · 새2 (39, 처음 보는 장면)**: 없음
- **B3 · 녹화 (52)**: c020_T5_on(T5) THEFT — 도난 시각 틀림 (가려진 채 집음 · 들었다 놓기)

### v8.1 → v14 에서 결과가 바뀐 클립 (P)

- 새1 (20, 처음 보는 장면): c002_T2_on miss → correct · c004_T4_on miss → correct · c012_T2_on miss → correct · c014_T4_on miss → correct · c015_T5_on miss → correct
- 새2 (39, 처음 보는 장면): c002 false_alarm → correct · c003 unknown → correct · c005 time_miss → correct · c007 time_miss → correct · c009 miss → correct · c011 false_alarm → correct · c012 time_miss → correct · c014 miss → correct · c017 time_miss → correct · c019 false_alarm → correct · c020 time_miss → correct · c021 time_miss → correct · c023 unknown → correct · c025 false_alarm → correct · c032 time_miss → correct · c033 miss → correct · c035 time_miss → correct · c036 false_alarm → correct · c037 false_alarm → correct · c039 miss → correct

## 5. 제약 → 최종 구성 문장 (공지 Week 14)

- 메모리 4.08 GB < 7 GB · 판정 지연 P95 4.01 s < 5 s · 실시간 벽시계 E2E P95 4.70 s · hard set P 41/42 vs B1 31/42 · B3 110/111 (413회) vs P 110/111 (276회)
- 문장(안): "최종 구성은 v14 P(경량 판정 → 애매할 때만 옷차림 상태 카드)이며, 메모리 · 판정 지연 · hard > B1 제약을 통과하고 B3와 같은 수준의 정확도(110 vs 110/111)를 VLM 호출 276회(B3 413회)로 내기 때문이다."

## 6. 카드 칸 값 (v14 B3, 칸별 [주인, 반출자] P(yes) · 재식별 비율 · 기준값 근거)

| 세트 | 클립 | 정답 | 유형 | 칸 결과 | 칸 값 | 재식별 | 경량 | 판정 |
|---|---|---|---|---|---|---|---|---|
| nc1 | c001_T1_on | THEFT | T1 | sleeve:same, bagdet:same, armcolor:differ, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.321, 0.11], "scarf": [0.376, 0.072]} | 2.154 | 0.997 | THEFT correct |
| nc1 | c002_T2_on | THEFT | T2 | sleeve:same, bagdet:same, armcolor:same, band:unknown, topband:differ, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.152, 0.322], "scarf": [0.196, 0.258]} | 1.358 | 0.129 | THEFT correct |
| nc1 | c003_T3_on | THEFT | T3 | sleeve:same, bagdet:same, armcolor:same, band:unknown, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.117, 0.245], "scarf": [0.208, 0.295]} | 1.243 | 0.663 | THEFT correct |
| nc1 | c004_T4_on | THEFT | T4 | sleeve:same, bagdet:same, armcolor:same, band:unknown, topband:same, bag:differ, scarf:same | {"bagdet": [0.0, 0.04], "bag": [0.141, 0.927], "scarf": [0.339, 0.381]} | 1.089 | 0.261 | THEFT correct |
| nc1 | c005_T5_on | THEFT | T5 | sleeve:same, bagdet:same, armcolor:differ, band:unknown, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.423, 0.076], "scarf": [0.22, 0.069]} | 2.448 | 0.997 | THEFT correct |
| nc1 | c006_N1_on | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:unknown, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.207, 0.18], "scarf": [0.103, 0.299]} | 0.999 | 0.135 | OWNER correct |
| nc1 | c011_T1_on | THEFT | T1 | sleeve:unknown, bagdet:same, armcolor:differ, band:unknown, topband:differ, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.16, 0.175], "scarf": [0.257, 0.116]} | 2.135 | 0.955 | THEFT correct |
| nc1 | c012_T2_on | THEFT | T2 | sleeve:unknown, bagdet:same, armcolor:same, band:unknown, topband:differ, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.08, 0.129], "scarf": [0.491, 0.35]} | 1.513 | 0.65 | THEFT correct |
| nc1 | c013_T3_on | THEFT | T3 | sleeve:same, bagdet:same, armcolor:same, band:unknown, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.185, 0.097], "scarf": [0.345, 0.21]} | 1.143 | 0.789 | THEFT correct |
| nc1 | c014_T4_on | THEFT | T4 | sleeve:same, bagdet:same, armcolor:same, band:unknown, topband:same, bag:differ, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.274, 0.916], "scarf": [0.223, 0.277]} | 1.359 | 0.126 | THEFT correct |
| nc1 | c015_T5_on | THEFT | T5 | sleeve:unknown, bagdet:same, armcolor:same, band:unknown, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.156, 0.372], "scarf": [0.178, 0.35]} | 1.534 | 0.65 | THEFT correct |
| nc1 | c016_N1_on | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:unknown, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.293, 0.147], "scarf": [0.222, 0.236]} | 1.001 | 0.141 | OWNER correct |
| nc2 | c001 | THEFT | T3 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.24, 0.0], "bag": [0.822, 0.806], "scarf": [0.077, 0.088]} | 2.213 | 0.929 | THEFT correct |
| nc2 | c003 | THEFT | T5 | sleeve:differ, bagdet:same, armcolor:unknown, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.045, 0.054], "scarf": [0.131, 0.084]} | 2.287 | 0.942 | THEFT correct |
| nc2 | c004 | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.792, 0.703], "scarf": [0.065, 0.061]} | 1.051 | 0.163 | OWNER correct |
| nc2 | c005 | THEFT | T3 | sleeve:differ, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.19, 0.086], "scarf": [0.115, 0.173]} | 1.39 | 0.741 | THEFT correct |
| nc2 | c006 | THEFT | T2 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.1, 0.0], "bag": [0.885, 0.868], "scarf": [0.079, 0.224]} | 1.444 | 0.736 | THEFT correct |
| nc2 | c007 | THEFT | T4 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:differ, bag:differ, scarf:same | {"bagdet": [0.0, 0.18], "bag": [0.048, 0.923], "scarf": [0.137, 0.288]} | 1.229 | 0.673 | THEFT correct |
| nc2 | c008 | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.16, 0.0], "bag": [0.84, 0.785], "scarf": [0.134, 0.112]} | 1.024 | 0.12 | OWNER correct |
| nc2 | c009 | THEFT | T3 | sleeve:same, bagdet:same, armcolor:differ, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.1, 0.0], "bag": [0.919, 0.659], "scarf": [0.09, 0.486]} | 1.221 | 0.455 | THEFT correct |
| nc2 | c010 | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.094, 0.075], "scarf": [0.136, 0.214]} | 1.099 | 0.122 | OWNER correct |
| nc2 | c011 | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same_veto, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.065, 0.088], "scarf": [0.201, 0.187]} | 1.035 | 0.617 | OWNER correct |
| nc2 | c012 | THEFT | T1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.066, 0.083], "scarf": [0.264, 0.264]} | 1.278 | 0.828 | THEFT correct |
| nc2 | c014 | THEFT | T3 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:differ, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.701, 0.537], "scarf": [0.226, 0.153]} | 1.877 | 0.971 | THEFT correct |
| nc2 | c016 | THEFT | T2 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:differ, scarf:same | {"bagdet": [0.06, 0.0], "bag": [0.189, 0.778], "scarf": [0.085, 0.177]} | 1.686 | 0.96 | THEFT correct |
| nc2 | c017 | THEFT | T1 | sleeve:same, bagdet:same, armcolor:differ, band:same, topband:differ, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.083, 0.074], "scarf": [0.041, 0.08]} | 2.093 | 0.998 | THEFT correct |
| nc2 | c019 | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same_veto, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.101, 0.087], "scarf": [0.225, 0.27]} | 0.972 | 0.475 | OWNER correct |
| nc2 | c020 | THEFT | T1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.068, 0.121], "scarf": [0.103, 0.146]} | 1.237 | 0.848 | THEFT correct |
| nc2 | c021 | THEFT | T3 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.02, 0.0], "bag": [0.644, 0.744], "scarf": [0.12, 0.062]} | 1.356 | 0.656 | THEFT correct |
| nc2 | c022 | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.01, 0.0], "bag": [0.433, 0.625], "scarf": [0.112, 0.075]} | 0.991 | 0.203 | OWNER correct |
| nc2 | c023 | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.073, 0.324], "scarf": [0.07, 0.131]} | 2.006 | 0.15 | OWNER correct |
| nc2 | c024 | THEFT | T3 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.053, 0.1], "scarf": [0.087, 0.14]} | 2.822 | 0.969 | THEFT correct |
| nc2 | c026 | THEFT | T5 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.036, 0.049], "scarf": [0.097, 0.062]} | 3.071 | 0.977 | THEFT correct |
| nc2 | c027 | THEFT | T2 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.17, 0.0], "bag": [0.865, 0.837], "scarf": [0.402, 0.145]} | 1.215 | 0.672 | THEFT correct |
| nc2 | c028 | THEFT | T3 | sleeve:differ, bagdet:same, armcolor:unknown, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.086, 0.105], "scarf": [0.122, 0.071]} | 1.568 | 0.908 | THEFT correct |
| nc2 | c029 | OWNER | N1 | sleeve:same, bagdet:same, armcolor:unknown, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.066, 0.061], "scarf": [0.11, 0.069]} | 1.014 | 0.301 | OWNER correct |
| nc2 | c031 | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:unknown, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.196, 0.127], "scarf": [0.092, 0.211]} | 1.178 | 0.15 | OWNER correct |
| nc2 | c032 | THEFT | T1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:differ, bag:differ, scarf:same | {"bagdet": [0.02, 0.0], "bag": [0.151, 0.659], "scarf": [0.108, 0.168]} | 1.492 | 0.877 | THEFT correct |
| nc2 | c033 | THEFT | T4 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:differ, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.079, 0.784], "scarf": [0.08, 0.098]} | 1.309 | 0.571 | THEFT correct |
| nc2 | c034 | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:unknown, topband:same, bag:same, scarf:same | {"bagdet": [0.03, 0.0], "bag": [0.268, 0.085], "scarf": [0.104, 0.122]} | 1.352 | 0.412 | OWNER correct |
| nc2 | c035 | THEFT | T2 | sleeve:differ, bagdet:same, armcolor:differ, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.177, 0.188], "scarf": [0.143, 0.143]} | 2.53 | 0.99 | THEFT correct |
| nc2 | c037 | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.831, 0.511], "scarf": [0.188, 0.111]} | 1.094 | 0.491 | OWNER correct |
| nc2 | c039 | THEFT | T1 | sleeve:unknown, bagdet:same, armcolor:same, band:unknown, topband:same, bag:same, scarf:unknown | {"bagdet": [0.0, 0.0], "bag": [0.872, 0.788]} |  | 0.957 | THEFT correct |
| rec | c001_T3_on | THEFT | T3 | sleeve:differ, bagdet:same, armcolor:unknown, band:unknown, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.054, 0.059], "scarf": [0.066, 0.113]} | 1.184 | 0.321 | THEFT correct |
| rec | c002_T3_on | THEFT | T3 | sleeve:differ, bagdet:same, armcolor:unknown, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.095, 0.122], "scarf": [0.091, 0.145]} | 1.154 | 0.477 | THEFT correct |
| rec | c003_T4_on | THEFT | T4 | sleeve:same, bagdet:same, armcolor:same, band:unknown, topband:differ, bag:differ, scarf:same | {"bagdet": [0.4, 0.0], "bag": [0.896, 0.086], "scarf": [0.144, 0.048]} | 1.687 | 0.992 | THEFT correct |
| rec | c004_T4_on | THEFT | T4 | sleeve:same, bagdet:same, armcolor:same, band:differ, topband:same, bag:differ, scarf:same | {"bagdet": [0.0, 0.42], "bag": [0.093, 0.834], "scarf": [0.084, 0.099]} | 1.522 | 0.986 | THEFT correct |
| rec | c005_T4_on | THEFT | T4 | sleeve:same, bagdet:differ, armcolor:same, band:unknown, topband:differ, bag:differ, scarf:same | {"bagdet": [0.65, 0.0], "bag": [0.953, 0.129], "scarf": [0.102, 0.094]} | 1.428 | 0.815 | THEFT correct |
| rec | c006_T4_on | THEFT | T4 | sleeve:same, bagdet:same, armcolor:unknown, band:unknown, topband:differ, bag:differ, scarf:same | {"bagdet": [0.0, 0.13], "bag": [0.1, 0.911], "scarf": [0.093, 0.113]} | 1.544 | 0.916 | THEFT correct |
| rec | c007_T4_on | THEFT | T4 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:differ | {"bagdet": [0.0, 0.0], "bag": [0.152, 0.109], "scarf": [0.74, 0.108]} | 1.55 | 0.903 | THEFT correct |
| rec | c008_T4_on | THEFT | T4 | sleeve:same, bagdet:same, armcolor:same, band:differ, topband:same, bag:same, scarf:differ | {"bagdet": [0.0, 0.0], "bag": [0.045, 0.196], "scarf": [0.065, 0.62]} | 1.323 | 0.357 | THEFT correct |
| rec | c009_T1_on | THEFT | T1 | sleeve:same, bagdet:same, armcolor:differ, band:differ, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.084, 0.211], "scarf": [0.119, 0.104]} | 2.264 | 0.998 | THEFT correct |
| rec | c010_T1_on | THEFT | T1 | sleeve:same, bagdet:same, armcolor:differ, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.043, 0.093], "scarf": [0.186, 0.043]} | 2.298 | 0.998 | THEFT correct |
| rec | c011_T4_on | THEFT | T4 | sleeve:same, bagdet:differ, armcolor:same, band:same, topband:same, bag:differ, scarf:same | {"bagdet": [0.57, 0.0], "bag": [0.888, 0.292], "scarf": [0.123, 0.102]} | 1.638 | 0.886 | THEFT correct |
| rec | c012_T1_on | THEFT | T1 | sleeve:same, bagdet:same, armcolor:same, band:differ, topband:differ, bag:differ, scarf:same | {"bagdet": [0.71, 0.11], "bag": [0.934, 0.25], "scarf": [0.081, 0.101]} | 1.342 | 0.795 | THEFT correct |
| rec | c013_T2_on | THEFT | T2 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:differ, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.047, 0.034], "scarf": [0.17, 0.128]} | 1.651 | 0.94 | THEFT correct |
| rec | c014_T2_on | THEFT | T2 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.074, 0.046], "scarf": [0.051, 0.338]} | 2.104 | 0.866 | THEFT correct |
| rec | c015_T4_on | THEFT | T4 | sleeve:same, bagdet:same, armcolor:differ, band:same, topband:differ, bag:differ, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.035, 0.917], "scarf": [0.137, 0.379]} | 2.085 | 0.985 | THEFT correct |
| rec | c016_T4_on | THEFT | T4 | sleeve:same, bagdet:differ, armcolor:same, band:same, topband:differ, bag:differ, scarf:same | {"bagdet": [0.85, 0.0], "bag": [0.951, 0.17], "scarf": [0.199, 0.171]} | 2.074 | 0.975 | THEFT correct |
| rec | c017_T5_on | THEFT | T5 | sleeve:same, bagdet:same, armcolor:differ, band:same, topband:same, bag:differ, scarf:same | {"bagdet": [0.01, 0.0], "bag": [0.056, 0.948], "scarf": [0.302, 0.046]} | 1.626 | 0.996 | THEFT correct |
| rec | c018_T5_on | THEFT | T5 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:differ, bag:differ, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.934, 0.118], "scarf": [0.047, 0.136]} | 1.369 | 0.969 | THEFT correct |
| rec | c019_T5_on | THEFT | T5 | sleeve:same, bagdet:same, armcolor:differ, band:differ, topband:differ, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.097, 0.104], "scarf": [0.303, 0.2]} | 1.769 | 0.989 | THEFT correct |
| rec | c020_T5_on | THEFT | T5 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:differ, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.013, 0.162], "scarf": [0.066, 0.355]} | 2.094 | 0.917 | THEFT time_miss |
| rec | c021_N1_on | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:unknown, topband:same_veto, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.041, 0.1], "scarf": [0.073, 0.052]} | 0.925 | 0.12 | OWNER correct |
| rec | c022_N1_on | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.062, 0.1], "scarf": [0.105, 0.11]} | 1.221 | 0.49 | OWNER correct |
| rec | c023_N1_on | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same_veto, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.075, 0.102], "scarf": [0.088, 0.102]} | 1.046 | 0.455 | OWNER correct |
| rec | c024_N1_on | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.104, 0.199], "scarf": [0.092, 0.048]} | 1.325 | 0.358 | OWNER correct |
| rec | c044_N2_on | OWNER | N2 | sleeve:same, bagdet:same, armcolor:same, band:unknown, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.369, 0.374], "scarf": [0.124, 0.125]} | 0.989 | 0.163 | OWNER correct |
| rec | c047_T3_on | THEFT | T3 | sleeve:differ, bagdet:same, armcolor:unknown, band:unknown, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.08, 0.046], "scarf": [0.119, 0.13]} | 1.256 | 0.146 | THEFT correct |
| rec | c048_T3_on | THEFT | T3 | sleeve:differ, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.11, 0.081], "scarf": [0.105, 0.198]} | 1.433 | 0.56 | THEFT correct |
| rec | c049_N1_on | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.104, 0.078], "scarf": [0.133, 0.147]} | 1.206 | 0.269 | OWNER correct |
| rec | c050_N1_on | OWNER | N1 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:same, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.042, 0.09], "scarf": [0.093, 0.154]} | 1.234 | 0.249 | OWNER correct |
| rec | c052_T6_on | THEFT | T6 | sleeve:same, bagdet:same, armcolor:same, band:same, topband:same, bag:differ, scarf:same | {"bagdet": [0.0, 0.0], "bag": [0.109, 0.582], "scarf": [0.072, 0.124]} | 2.309 | 0.887 | THEFT correct |
