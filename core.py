# -*- coding: utf-8 -*-
"""
도난 감지 파이프라인 핵심부 (odai: OpenCV + numpy, torch 없음)

  S0 변화 감지   : 시작 빈 화면(기준)과 비교 · 프레임 간 움직임 → 게이트(YOLO를 부를지)
  S1 사람 검출·추적 : detector.Detector + IoU 추적기 (Track ID는 화면에 있는 동안만 유지)
  S2 이벤트 FSM   : EMPTY → PLACED(주인 등록) → OWNER_AWAY → TAKEN(반출자) → 판정
  S3 주인/타인 판정 : 경량(옷 색·질감·소매) → 애매할 때만 VLM 속성 비교 (mode: B1 / P / B3 / B2)

물건 종류·위치는 코드에 넣지 않는다. 빈 화면 대비 새로 생겨 그 자리에 머무는 것을 스스로 찾는다.
얼굴 인식은 하지 않는다. 사람 크롭의 옷 영역(상의·하의)만 쓴다.
"""
import copy, json, math, time
import cv2
import numpy as np

CFG = dict(
    # ---- 공통
    fps=30.0, stride=2,                 # stride=2 → 15 fps로 분석
    work_w=640,                         # S0·특징 계산 해상도 (가로)
    # ---- S0 변화 감지 / 게이트
    bg_sec=2.0,                         # 시작 N초 중앙값 = 빈 화면 기준 (공지: 시작 3초 이상 빈 책상)
    diff_thr=26,                        # 기준 대비 차이 (0.6|ΔL| + |Δa| + |Δb|)
    gate=True,                          # False면 매 분석 프레임 YOLO (Ablation: 게이트)
    motion_thr=0.004,                   # 이전 분석 프레임 대비 바뀐 픽셀 비율 → 움직임
    idle_yolo_every=8,                  # 사람이 있는데 움직임이 없을 때도 N번에 한 번 YOLO
    det_conf=0.35,
    # ---- 물체 상태 판단
    static_sec=1.2,                     # 이 시간 이상 그대로인 새 영역 = 놓인 물체
    min_obj_area=0.0004, max_obj_area=0.10,   # 화면 대비 면적 비율 (0.0004 ≈ 2~3m 거리의 휴대폰)
    person_pad=0.06,                    # 사람 박스 여유 (가림 판단)
    occl_min=0.35,                      # 물체 영역 중 보이는 비율이 이보다 작으면 '가림'
    present_thr=0.55, missing_thr=0.60,
    debounce_sec=1.0,                   # 사라짐 확정 시간 (Ablation: debounce) — v6.7: 1.5 → 1.0 (v6.6 보드 ablation: 0.5·1.0·1.5 정확도 같음, N2·N4 오경보 0/17. 상위 판정을 0.5초 빨리 시작)
    adapt_thr=True,                     # v6: 어두운 장면이면 S0 변화 기준(diff_thr·움직임)을 장면 밝기에 비례해 낮춤 (물체·배경 대비가 같이 줄어드므로)
    adapt_ref_L=115.0,                  #     빈 화면 평균 밝기(Lab L)가 이보다 어두울 때만 비례 축소 (하한 0.45배)
    det_lift=True,                      # v6: 어두운 장면이면 YOLO 입력만 밝게(감마) — 판정 특징은 원본 픽셀 그대로 (새 장소·조명 대비)
    det_lift_target=105,                # 장면 평균 밝기(Lab L, 0–255)가 이보다 어두우면 이 값까지 감마로 올림
    take_rule='soft', soft_obj=0.2, soft_bg=0.45, soft_lead=0.5, soft_back=0.55, sharp_rule=False, sharp_low=0.3, sharp_high=0.5, take_gap=1.5, take_back=0.3, take_fwd=0.4,   # v8.2 soft: 가려진 채로 물체 모양 < soft_obj · 빈 배경 ≥ soft_bg 가 처음 보인 프레임 = 들린 순간 (없으면 mid) · 이전 기본 mid = (자리에서 마지막으로 보인 시각 + 빈자리가 처음 보인 시각)/2
                                        # (12/03 새 40클립·예전 클립 45개 비교: hybrid 39/45 → mid 44/45, 가려진 채 들고 간 경우에 강함)
    confirm_sec=0.6,                    # 주변(사람 키 × confirm_near 안)에 아무도 없는 상태로 이만큼 보여야 '놓인 물체'로 확정
    confirm_near=0.6,                   #   → 사람이 서 있는 동안 생긴 그림자·잔상은 사람과 함께 사라지므로 확정되지 않음
    light_norm=True,                    # 조명 보정: 배경(사람·물체 제외) 픽셀로 채널별 밝기 비율을 재서 기준 화면 조명으로 되돌림 (Ablation 가능)
    shadow_suppress=False,              # True: 밝기만 낮아지고 색은 같은 픽셀(그림자)을 변화로 안 봄 (회색 물체를 놓칠 수 있어 기본 끔)
    merge_sec=2.0, merge_gap=0.5,       # 생긴 지 2초 안, 물체 높이의 0.5배 안에 붙은 조각은 같은 물체로 합침
    relocate_ratio=None,                # 옮김 거리 제한 (물체 대각선 × 비율). None = 화면 안 어디든 (12/03: 거리 무관)
    reloc_area=(0.5, 2.0),              # 옮김: 새 물체 면적 / 원래 물체 면적 이 범위면 '같은 크기'
    reloc_color=24.0,                   # 옮김: 평균 색 거리(0.6·ΔL + Δa + Δb, Lab 0~255) 이하면 '같은 색'
    reloc_after_decision=True,          # 이미 '도난'으로 판정한 뒤에 같은 물건이 화면 안에 다시 놓여도 '옮김 → 주인'으로 정정
    min_obj_side=12,                    # 물체 후보의 짧은 변 최소 (원본 px) — 문틀 그림자 같은 가는 띠 제외 (v6.4)
    parts_check=True,                   # v6.3 부위 체크: 관절로 팔뚝을 찾아 소매 상태(가림/맨살)가 다르면 THEFT (같은 옷 계열 대응)
    sleeve_covered=0.15, sleeve_bare=0.30,   # 팔뚝 피부 비율 중앙값: 한 사람 ≤ covered, 다른 사람 ≥ bare 이면 '소매 다름'
    sleeve_min_views=2,                 # 사람마다 팔뚝이 보인 크롭이 이 수 이상일 때만
    skin_wb=True,                       # v8: 피부 검출 전에 장면 화이트밸런스·밝기 보정 (빈 화면 기준) — 개발 PC 시험: 보정 없으면 따뜻한/차가운 색 변형에서 소매 4/4 → 0/4
    face_blur=True,                     # v6.6: VLM에 보내는 사람 크롭의 얼굴(코·눈·귀 관절 주변)을 흐림 — 판정 근거를 옷차림으로 제한
    attr_vlm=('bag', 'scarf'),  # v8.2: 주인 쪽 미리 질문(attr_owner_pre)에 쓰는 칸 = 카드 VLM 칸 · (v6.5: 아직 OWNER 쪽이면 VLM에 부위 질문 (목·어깨 크롭 → "머플러?") — VLM 없는 B1에서는 건너뜀
    attr_delta=0.45, attr_min_max=0.40, attr_min_views=3,   # 두 사람 P(yes) 중앙값 차이 ≥ delta, 큰 쪽 ≥ min_max, 사람마다 답 ≥ min_views
                                        #   v6.7: delta 0.35 → 0.45 (얼굴 흐림 후 보드 측정 84클립: 같은 사람 차이 최대 0.28(4장)·0.35(3장), 머플러 최소 0.72·0.65 → 가운데쯤)
    attr_views=3,                       # v6.7: 사람마다 부위 질문에 쓰는 크롭 수 (v6.6 = 4) — 3장이어도 측정 84클립 오판 0
    attr_seq=True,                      # v6.7: 주인·반출자를 번갈아 묻다가 결론이 정해지면 멈춤 (중앙값 범위로 판단, 호출 수 ↓)
    attr_collage=2,                     # N ≥ 2 이면 한 사람의 크롭 N장을 한 이미지로 이어 붙여 1회만 질문. v8.1: 보드 측정(12/5, 얼굴 흐림)으로 2장 채택 — 여유 +0.23(머플러 아닌 쌍 최대 0.32 · 머플러 쌍 최소 0.56), 3·4장은 분리 안 됨, 크롭별 3장은 여유 +0.44지만 사람당 3회라 E2E 마감 안에 못 끝남
    attr_collage_for=('scarf', 'bag', 'print'),
    detail_check=True,                  # v12: 관절 부위 상태 칸 — 팔뚝(덮인 천) 색 · 어깨띠(목·어깨) 대비 (CPU)
    detail_views=4, band_de=18.0, armcolor_de=30.0, band_same=5.0, band_diff=12.0, top_delta=0.25, top_min_max=0.3,
    detail_veto=1.09,                   # 재식별 비율 ≤ 이 값이면 부위 상태 칸의 '다름'을 세지 않음 (실제 장면 도난 최소 1.11)
    band_veto=1.26,                     # v14.1: 어깨띠 칸만 더 엄격 — 재식별 비율 < 이 값이면 띠 '다름'을 세지 않음. 띠 대비는 크롭에 가장 민감한 칸
                                        #   (보드 v14 실시간 rec c022_N1: 프레임 50장 버려진 크롭으로 띠만 다름 · 비율 1.221(개발 PC 1.201) → 오경보).
                                        #   보드 v14 P · B3 4세트에서 띠가 다름이었던 판정은 모두 비율 ≥ 1.323(c008, 개발 PC 1.295 · VLM 머플러 칸도 다름)
                                        #   → 두 값 사이 1.26 (양쪽 여유 ≈ 0.04 · 보드 TRT FP16과 개발 PC OpenCV 비율 차 ≈ 0.02–0.03). 오프라인 보드 결과는 그대로
    bag_det=True,                       # v11: YOLO가 가방 종류(배낭·핸드백·여행가방)도 찾아 사람마다 '가방을 메고/들고 있나' (CPU 카드 칸, VLM 없음)
    bag_classes=(24, 26, 28), bag_conf=0.25, bagdet_on=0.5, bagdet_off=0.1, bagdet_min_n=5,
    reid=True,                          # v10 새 접근: 재식별(re-ID) 임베딩 (fast-reid BoT R50-IBN, MSMT17 공개 가중치 → ONNX → 보드 TensorRT FP16). 얼굴 흐린 크롭으로 주인·반출자 '같은 옷차림인가'를 시점·자세에 덜 흔들리게 비교
    reid_views=6,                       #   사람마다 크롭 수 (1초 칸 크롭 풀에서 좋은 것, 0.5초 이상 간격)
    reid_min_views=2,
    dark_reid=1.40, dark_L=20.0, dark_self_max=0.90,        # v13: 두 사람 모두 검정 옷(상의 L ≤ 20)이면 재식별 비율 ≥ 1.40 → 다른 옷차림 (검정 옷은 색 분포가 눌려 경량이 '같음'으로만 나옴 · 실제 장면 검정 옷 주인 복귀 최대 1.36)
    reid_self_max=0.95,                 # v14: 같은 사람 크롭끼리 코사인이 이보다 높으면(합성 장면) 재식별을 결합하지 않음
    reid_same=1.06,                     # v11: 재식별 비율이 이 값 이하 = 같은 사람 확인 → P 즉시 THEFT를 막고, 카드 칸이 모두 같으면 주인 (실제 장면 도난 최소 1.11 · 주인 복귀 0.92–1.09 다수)
    reid_backend='auto',                #   'auto' = TensorRT 엔진(없으면 만듦) → 안 되면 OpenCV DNN · 'cv2' · 'ort'(개발 PC)
    reid_fuse={'a': 1.0, 'b': 0.0, 'c': 0.0},   #   경량 확률 결합: z = a·logit(색 경량) + b·log(재식별 비율) + c (models/reid_fuse.json 이 있으면 그 값)
    reid_fuse_path='models/reid_fuse.json',
    reg_cut_top=False,                  # (v9 시험 후 끔) 머리가 잘린 박스의 상의 칸을 맨 위부터 + 세로줄 채움 — 새1 흰 어깨·깃 경량 0.01 → 0.3 이지만 새2 도난 2개를 놓치고 녹화 주인 복귀 3개가 0.45↑ (92쌍 세트 LOSO 73 → 72/92) → 버림
    crop_pool=True,                     # v8.2: 트랙마다 1초 칸 크롭 풀 (구간·방향별 크롭 고르기용)
    attr_view_match=('print',),         # v8.2: 이 칸은 같은 방향(앞·뒤·옆) 크롭끼리만 비교 (없으면 묻지 않음)
    attr_window_for=('bag',),           # v8.2: 이 칸은 주인=놓은 뒤 · 반출자=집기 전 크롭끼리 비교 (가방을 놓고 가져가는 경우)
    attr_owner_pre=True,                # v8.2: 주인이 자리를 비울 때 주인 쪽 카드 질문을 미리 (사람당 1회 × 칸) → 판정 때는 반출자 쪽만 묻고 마감 안에 3칸이 들어감 (호출은 클립마다 칸 수만큼 늘어남) · (v6.7: 주인이 자리를 비울 때(OWNER_AWAY) 주인 부위 질문을 미리 해 둠 (판정 지연 ↓, 호출 ↑ — 애매하지 않아도 부르므로 P 정의와 어긋남, 비교용)
    attr_in_vote=False,                 # v6.7: P에서 애매(다수결) 경로에도 부위 질문을 할지. 다수결이 이미 VLM으로 전체 옷차림을 비교하므로 기본 끔 (E2E ↓)
    cpu_pre=True,                       # v6.7: 주인이 자리를 비울 때 주인 크롭의 관절(CPU)을 미리 계산 (VLM 호출 아님, 판정 때 재사용) — 임베딩은 judge='vote'일 때만
    owner_away_ratio=2.0,               # 주인 박스와 물체 거리 > 물체 대각선 × 비율 → 자리 비움
    track_lost_sec=1.0,
    # ---- v6.7 판정 시점 · E2E 지연 (공지 Week 14: E2E = 물건이 사라진 순간 → 판정이 나온 순간, P95 < 5 s)
    decide_on='exit',                   # 'exit' = 반출자가 화면에서 나가면 판정 / 'leave' = 반출자가 물건 자리를 떠나면(또는 나가면) 판정
    exit_edge_sec=0.3,                  # 화면 왼쪽·오른쪽 끝에 닿은 채 안 보이면 이만큼 만에 '나감' (그 외는 track_lost_sec). None = 끔
    edge_frac=0.02,                     #   끝 = 화면 너비의 2 % 안
    leave_hold=0.4,                     # 'leave': 물건 자리에서 (물체 대각선 × owner_away_ratio) 넘게 떨어진 상태가 이만큼 계속되면
    decide_max=4.0,                     # v9: 사라진 시각 + 이 초가 지나면 반출자가 아직 화면에 있어도 판정 (v8.1 새 영상 실시간: 반출자가 오래 머문 c011 6.1 s · c004 5.5 s → P95 5.38 s ✗). 판정 뒤 제자리·다른 곳에 다시 놓으면 '옮김'으로 정정 (None = 끔)
    pending_yolo=True,                  # 판정 대기(반출자가 나가길 기다림) 중에는 매 프레임 YOLO → 나간 것을 빨리 알아챔
    putback_sec=8.0,                    # v8.2: 사라진 지 이 시간 안에 원래 자리에 다시 생긴 물체 = 다시 놓음(돌려 놓아 모양이 달라도) → 주인 (None = 끔)
    place_near=1.0,                     # v8.2: 놓인 시각 -3~+1.5초에 물체까지 '사람 키 × 이 값' 안에 간 사람이 없으면 새 물체 아님(조명·노출 변화) (None = 끔)
    reject_sliver=True,                 # v8.2: 높이 > 폭×3.5 · 폭 ≤ 60px 가는 띠(벽 모서리 밝기 변화)는 물체 아님 → 배경으로 흡수
    sliver_keep_near=True,              # v8.2: 사람 곁의 가는 띠는 흡수하지 않음 (밀어 넣는 중인 물건 — 다 놓이면 넓은 영역으로 잡힘)
    allow_bottom_edge=True,             # v8.2: 화면 아래 가장자리에 걸친 물체 허용
    vis_by_look=True, present_all=0.75, missing_all=0.85,   # v8.2: 사람 박스가 덮어도 물체 영역 모양으로 있음/없음 판단
    view_guard=True, view_ratio=1.35, view_wratio=1.5, pal_same=0.90, pal_diff=0.80,   # v8.2 시점 가드 (반출자 박스 모양·폭이 주인과 크게 다르면 몸 전체 색 포함률로 '다름' 확신 낮춤)
    merge_at_confirm=True,              # v8.2: 확정 때 붙은 조각 합치기
    reloc_hold=2.2,                     # 판정 직전, 크기·색이 같은 새 변화 영역(아직 물체로 확정 전)이 있으면 옮김인지 볼 때까지 최대 이만큼 판정 보류 (0 = 끔)
    upper_at='missing',                 # 상위 판정 시작: 'missing' = 빈자리가 처음 보인 순간(확정 전, 다시 보이면 버림) / 'taken' = 사라짐 확정 즉시 / 'decide' = 판정 때(v6.6)
    upper_async=False,                  # True: 미리 계산을 별도 스레드에서 (실시간 재생·라이브) — 메인 루프는 프레임 처리를 계속
    # ---- v6.7 입력 고장 처리 (공지 Week 14: 카메라가 끊기면? → UNKNOWN · 안전 상태)
    fault_guard=True,                   # 검은 화면·멈춘 화면 구간은 판단에 쓰지 않고, 그 구간에 물건이 사라졌으면 UNKNOWN (fail-safe)
    fault_black=12.0,                   #   검은 화면: 축소 흑백 평균 < 이 값이고 표준편차 < 6
    fault_freeze_sec=1.0, fault_freeze_diff=0.002,  # 멈춘 화면: 축소 흑백이 사실상 똑같은(차이 < 0.002) 프레임이 이 시간 넘게 (녹화 52클립 최소 차이 0.05+, 예전 클립 0.005+ → 오탐 없음. 합성 클립은 완전히 같아 기록될 수 있음)
    # ---- S3
    mode='P',                           # B1 경량만 / P 애매할 때만 / B3 반출 때 항상 / B2 항상 전부
    lo=0.45, hi=0.65, lo_color=0.25,                   # v8.2: lo 0.25 → 0.45 (가운데 0.45 → 0.55): 새 장면 포함 92쌍(5장면)에서 경량 0.45~0.55는 주인 2 · 도난 0 (같은 사람이 열린 겉옷으로 몸을 돌림) · 카드에서는 lo가 가운데(경량 결론 기준)만 정함 · 이전 설명: 경량 판정 확률 임계값 (THEFT 놓침이 오경보보다 감점이 커서 lo를 낮게: 확실히 같은 옷일 때만 즉시 OWNER) (v4: 0~1, 애매 구간 = lo~hi, Ablation: 폭). B1은 (lo+hi)/2
    light_model='models/light_model.json',   # train_light.py가 dev 클립으로 학습한 가중치 (없으면 코드 기본값)
    min_samples=3,                      # 주인·반출자 샘플이 이보다 적으면 판정 보류(UNKNOWN)
    confident_samples=6,                # P: 이보다 적으면 경량 확률이 커도/작아도 즉시 결정하지 않고 상위 판정으로
    vlm_views=2,                        # 주인·반출자 각각 VLM에 보낼 크롭 수 (자기 일관성 확인)
    b2_interval=2.0,                    # B2: N초마다 화면의 모든 사람 VLM
    unknown_fallback=None,              # None | 'light' : VLM이 UNKNOWN이면 경량 점수로 결정할지
    features='v5',                      # 'v5' = 순위 기반 색 분포 거리(KS·분위수 히스토그램)를 '같은 사람 변동'으로 나눈 비율 → 학습한 로지스틱 / 'v4' = 고정 칸 Lab 히스토그램 / 'v3' = 규칙 (Ablation: 특징)
    train_jitter=0.05,                  # 학습 데이터 모을 때 박스를 ±5% 흔든 샘플도 추가 (검출기·백엔드가 달라도 버티게)
    vlm_mode='calib',                   # v6 기본 'calib' = 나란히 붙인 쌍의 '같은 옷' 확률(logprob)을 좌우 바꿔 2회 평균 + 주인끼리 쌍을 기준점으로, 보정된 기준값과 비교
                                        # (v5 비교용) 'pair' = "같은 옷인가" yes/no 1회 / 'pair2' = 좌우 바꿔 2회 / 'attr' = 사람마다 속성 JSON 후 코드 비교 / 'both'
    vlm_calib='models/vlm_calib.json',  # 이전 방식(다수결)의 VLM 규칙·기준값 — 개발 때 dev 클립 LOO로 고름 (없으면 확률 0.5 기준)
    judge='card',                       # v8 상위 판정: 'card' = 옷차림 상태 카드(기본) / (비교용) 'vote' = v6 다수결(경량 기울기·VLM 쌍 비교·임베딩) · 'vlm' · 'emb'
    card_vlm=('bag', 'scarf'),          # v14: 보드 v10 결과 — 가방(새1 c004 · c014 검정 배낭) · 머플러(녹화 c008)는 결론을 바꿈, 무늬는 143클립에서 한 번도 '다름'이 없어 뺌  # v8.2: 새 장면 시험(검정 옷 + 검정 백팩은 경량이 못 잡음, 무늬·로고·안쪽 옷 차이) → 가방 칸을 다시 넣고 무늬 칸 추가 (공지 유형 T4 소지품 · T2 무늬). 순서 = 마감 안에서 먼저 물을 칸 (v8.1: ('scarf',))
    card_vlm_sleeve=False,              # 관절로 팔뚝을 못 볼 때 VLM 소매 칸 — 뺌: 쓰인 쌍 2/52 · 결론을 바꾼 적 0 · 주인 쌍 최대 차이 0.12 vs 기준 0.20(같은 클립으로 정한 기준, 여유 작음)
    card_pre_margin=0.10,               # P: 경량 ≥ 0.45면 VLM 칸을 묻지 않음(결론이 이미 THEFT). 미리 계산 때는 일부 샘플 확률이라 0.45+이 값 이상일 때만 생략
    attr_delta_q={'scarf': 0.40, 'bag': 0.45, 'print': 0.45, 'sleeve': 0.20},   # 칸별 '주인 대비 P(yes) 차이' 기준. 머플러 0.40 = 2장 이어 붙이기 보드 측정의 가운데((0.56+0.32)/2, 0.05 내림) · 가방·소매는 비교용(기본 카드에 없음)
    e2e_budget=4.8,                     # P: 상위 판정 질문 마감 = 사라진 시각 + 이 값(초). 넘길 것 같으면 더 묻지 않고 지금까지 근거로 판정 → E2E < 5 s를 구조로 보장 (None = 끔, B3는 항상 끔). v8.1: 4.3 → 4.8 — 보드에서 4.3은 실시간 c008 머플러 질문을 잘라 놓침, 마감 끔이어도 E2E 최대 4.62 s
    emb_calib='models/emb_calib.json',  # 이전 방식(다수결 · 임베딩)의 기준값 — 개발 때 dev 클립 LOO로 고름
    vlm_fail='auto',                    # 상위 판정 실패(timeout·형식 오류·좌우 답 불일치) 시: 'light' = 경량 결과 / 'unknown' = 보류 / 'auto' = 경량 확률이 0.4~0.6이면 보류, 아니면 경량
    vlm_timeout=3.0,                    # 상위 판정 1회 제한 시간(초) — 넘으면 경량 결과로 fallback (v6.7: 8 → 3, 공지 Week 14 예 '3 s 초과 → 취소'. 보통 1회 약 0.9 s)
    collect_train=False,                # True: finish()에 학습용 거리(같은 사람 앞/뒤 절반 · 주인-반출자) 포함 (train_light.py)
    collect_vlm=False,                  # True: calib 모드에서 기준점(주인끼리) 확률도 항상 물음 (calib_vlm.py)
    probe=False,                        # True: 판정 때 쓴 주인·반출자 트랙(크롭 포함)을 pipe.probe_tracks에 남김 (측정용, 메모리에서만 사용)
    aug=None,                           # 견고성 검사용 입력 변형 이름 (aug.py) — 판정 로직은 그대로, 입력 영상만 바꿈
    keyframes=False,                    # True: 핵심 장면 띠용 축소 프레임 저장 (pipeline.py)
)


import threading as _threading
_DNN_LOCK = _threading.RLock()


def cfg_with(**over):
    c = copy.deepcopy(CFG)
    for k, v in over.items():
        if k not in c:
            raise KeyError(f'알 수 없는 설정: {k}')
        c[k] = v
    return c


# ====================================================================== 유틸
def box_dist(b, o):
    """박스 b와 물체 박스 o 사이 거리 (겹치면 0)"""
    dx = max(o[0] - b[2], b[0] - o[2], 0.0)
    dy = max(o[1] - b[3], b[1] - o[3], 0.0)
    return math.hypot(dx, dy)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def lab_dist(x, y):
    d = np.abs(x.astype(np.int16) - y.astype(np.int16))
    return 0.6 * d[..., 0] + d[..., 1] + d[..., 2]


# ====================================================================== S1 추적
class Track:
    def __init__(self, tid, box, t):
        self.id, self.box, self.t_first, self.t_last = tid, np.asarray(box, float), t, t
        self.hist = [(t, self.box.copy())]
        self.samples = []      # 옷 특징 (경량)
        self.crops = []        # (score, t, jpg bytes) — VLM용 원본 해상도 크롭
        self.pool = {}         # v8.2: 1초 칸마다 가장 좋은 크롭 {칸: (score, t, jpg)} — 시간 구간(놓은 뒤 / 가져가기 전) 크롭을 고르기 위해
        self.vlm = []          # (t, attrs) — B2/P/B3에서 얻은 속성
        self.alive = True

    def box_at(self, t):
        best = min(self.hist, key=lambda h: abs(h[0] - t))
        return best[1]


class Tracker:
    def __init__(self, lost_sec=1.0, edge_sec=None, W=None, edge_frac=0.02):
        self.tracks, self.next_id, self.lost_sec = [], 1, lost_sec
        self.edge_sec, self.W, self.edge_frac = edge_sec, W, edge_frac     # v6.7: 화면 끝에서 사라진 트랙은 빨리 '나감'

    def update(self, boxes, t):
        live = [tr for tr in self.tracks if tr.alive]
        pairs = []
        for i, tr in enumerate(live):
            for j, b in enumerate(boxes):
                v = iou(tr.box, b)
                if v < 0.2:   # IoU가 작으면 중심 거리로 보조 (빠르게 움직일 때)
                    cx1, cy1 = (tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2
                    cx2, cy2 = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    h = max(tr.box[3] - tr.box[1], b[3] - b[1], 1)
                    dn = math.hypot(cx1 - cx2, cy1 - cy2) / h
                    v = 0.19 - dn * 0.4 if dn < 0.45 else -1
                if v > 0:
                    pairs.append((v, i, j))
        used_t, used_b = set(), set()
        for v, i, j in sorted(pairs, reverse=True):
            if i in used_t or j in used_b:
                continue
            used_t.add(i); used_b.add(j)
            tr = live[i]
            tr.box = np.asarray(boxes[j], float); tr.t_last = t; tr.hist.append((t, tr.box.copy()))
        for j, b in enumerate(boxes):
            if j not in used_b:
                tr = Track(self.next_id, b, t); self.next_id += 1
                self.tracks.append(tr)
        for tr in live:
            if not tr.alive:
                continue
            lost = self.lost_sec
            if self.edge_sec is not None and self.W and (tr.box[0] <= self.edge_frac * self.W or tr.box[2] >= (1 - self.edge_frac) * self.W):
                lost = min(lost, self.edge_sec)          # 마지막 박스가 화면 끝에 닿음 = 화면 밖으로 나가는 중
            if t - tr.t_last > lost:
                tr.alive = False
                tr.t_dead = t
        return [tr for tr in self.tracks if tr.alive and tr.t_last == t]

    def alive(self):
        return [tr for tr in self.tracks if tr.alive]

    def get(self, tid):
        for tr in self.tracks:
            if tr.id == tid:
                return tr
        return None


# ====================================================================== S3 경량 특징 (옷)
REG = {'upper': (0.18, 0.50), 'lower': (0.55, 0.92)}
HAT = (0.0, 0.07)        # 머리 꼭대기 = 모자가 덮는 부분 (얼굴은 포함하지 않음)


REG_CUT = {'upper': (0.0, 0.42), 'lower': (0.50, 0.92)}   # v9: 머리가 화면 위로 잘린 박스 — 박스 맨 위가 어깨·가슴 (가방끈·깃·어깨 배색이 여기 있음)


def person_features(lab, fg, box, full_bgr_small, cut_aware=False):
    """작업 해상도 Lab 영상에서 사람 박스의 상의·하의 특징. 얼굴은 쓰지 않는다.
    v4: 영역마다 사람 픽셀(기준 화면과 다른 픽셀) 표본을 함께 저장 → 사람 단위로 모아 Lab 3D 히스토그램을 만든다."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    H, W = lab.shape[:2]
    x1, x2 = max(0, x1), min(W, x2)
    y1, y2 = max(0, y1), min(H, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 8 or bh < 24:
        return None
    feat = {}
    rng = np.random.default_rng(x1 * 7919 + y1)
    regs = REG_CUT if (cut_aware and y1 <= 0.02 * H) else REG
    for name, (a, b) in regs.items():
        ya, yb = y1 + int(a * bh), y1 + int(b * bh)
        xa, xb = x1 + int(0.18 * bw), x2 - int(0.18 * bw)
        reg = lab[ya:yb, xa:xb]
        m = fg[ya:yb, xa:xb]
        if reg.size == 0:
            return None
        if cut_aware and m.size:
            # v9: 세로줄마다 사람 픽셀의 맨 위~맨 아래 사이는 사람으로 채움 — 배경(흰 벽)과 비슷한 흰 가방끈·깃·배색이 '배경'으로 빠지던 것
            #     (머리가 잘린 박스의 맨 위 칸은 화면 위 끝까지 몸이므로 위쪽 1/4 안에서 시작하면 위 끝부터)
            col = m.any(0)
            if col.any():
                top = np.argmax(m, 0)
                bot = m.shape[0] - 1 - np.argmax(m[::-1], 0)
                if regs is REG_CUT and a == 0.0:
                    top = np.where(top <= 0.25 * m.shape[0], 0, top)
                rr = np.arange(m.shape[0])[:, None]
                m = m | (col[None, :] & (rr >= top[None, :]) & (rr <= bot[None, :]))
        if m.mean() < 0.15:          # 사람 픽셀(기준 화면과 다른 곳)이 너무 적으면 영역 전체 사용
            m = np.ones_like(m, bool)
        px = reg[m]
        med = np.median(px, axis=0)
        hist = cv2.calcHist([reg], [1, 2], m.astype(np.uint8), [12, 12], [0, 256, 0, 256])
        hist = cv2.normalize(hist, None, 1.0, 0, cv2.NORM_L1)
        L = reg[..., 0]
        edges = cv2.Canny(L, 40, 120) > 0
        bgr = full_bgr_small[ya:yb, xa:xb]
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        skin = (ycc[..., 1] >= 135) & (ycc[..., 1] <= 173) & (ycc[..., 2] >= 77) & (ycc[..., 2] <= 127)
        sub = px if len(px) <= PX_PER_SAMPLE else px[rng.choice(len(px), PX_PER_SAMPLE, replace=False)]
        # v5 질감: 영역 안에서 밝기를 늘인 뒤(2~98% → 0~1) 경계 비율 — 어두운 옷의 체크·줄무늬도 보이게
        Lf = L.astype(np.float32)
        p2, p98 = np.percentile(Lf[m], 2), np.percentile(Lf[m], 98)
        Ls = np.clip((Lf - p2) / max(4.0, p98 - p2), 0, 1)
        mag = np.hypot(cv2.Sobel(Ls, cv2.CV_32F, 1, 0), cv2.Sobel(Ls, cv2.CV_32F, 0, 1))
        feat[name] = {'med': med.astype(float), 'hist': hist, 'edge': float(edges[m].mean()),
                      'lstd': float(px[:, 0].std()), 'skin': float(skin[m].mean()), 'px': sub.astype(np.uint8),
                      'edge_s': float((mag[m] > 0.5).mean())}
    # 머리 꼭대기(모자 자리): 머리가 화면 위로 잘린 박스(y1≈0)에서는 몸통이 잡히므로 쓰지 않는다
    if y1 > 0.02 * H:
        ya, yb = y1, y1 + max(2, int(HAT[1] * bh))
        xa, xb = x1 + int(0.30 * bw), x2 - int(0.30 * bw)
        reg = lab[ya:yb, xa:xb]
        m = fg[ya:yb, xa:xb]
        if reg.size and m.sum() >= 6:
            px = reg[m]
            feat['hat'] = {'med': np.median(px, axis=0).astype(float)}
    # v8.2 몸 전체 색 표본(팔레트): 영역 나누기와 무관 — 가까이·뒤돌아·숙임으로 상·하의 칸이 어긋나도 '보이는 색이 주인 옷 색 안에 있나'를 본다
    ya = y1 + (int(0.15 * bh) if y1 > 0.02 * H else 0)          # 머리가 보이면 머리·얼굴 줄은 뺀다
    xa, xb = x1 + int(0.10 * bw), x2 - int(0.10 * bw)
    reg = lab[ya:y2, xa:xb]
    m = fg[ya:y2, xa:xb]
    if reg.size:
        if m.mean() < 0.15:
            m = np.ones_like(m, bool)
        px = reg[m]
        sub = px if len(px) <= 2 * PX_PER_SAMPLE else px[rng.choice(len(px), 2 * PX_PER_SAMPLE, replace=False)]
        feat['full'] = {'px': sub.astype(np.uint8)}
    feat['geo'] = (x1, y1, x2, y2, W, H)
    feat['h'] = bh
    return feat


# ---------------------------------------------------------------- v4 경량 판정 (학습한 로지스틱)
PX_PER_SAMPLE = 400
HB, HR = [8, 8, 8], [0, 256, 80, 176, 80, 176]       # Lab 3D 히스토그램 (L 포함: 검정 vs 회색도 구분)
LIGHT_KEYS = ['upper_dE', 'upper_bh', 'lower_dE', 'lower_bh', 'tex', 'sleeve', 'hat']
# models/light_model.json이 없을 때 쓰는 기본값 (train_light.py를 개발 PC에서 실제 9 + 합성 14 클립으로 돌린 결과)
DEFAULT_LIGHT_MODEL = {
    'keys': LIGHT_KEYS,
    'scale': {'upper_dE': 4.0, 'upper_bh': 0.1695, 'lower_dE': 4.0, 'lower_bh': 0.1436, 'tex': 0.0556, 'sleeve': 0.1, 'hat': 4.0},
    'w': {'upper_dE': 1.6925, 'upper_bh': 2.3327, 'lower_dE': 0.9794, 'lower_bh': 1.9287, 'tex': 1.4108, 'sleeve': 0.0652, 'hat': 1.6661},
    'b': -6.1126, 'source': 'default (개발 PC, cv2 backend: 실제 9 + 합성 14 클립)'}


def person_profile(samples):
    """한 사람의 샘플들 → 영역별 Lab 3D 히스토그램 · 중앙값 · 질감 · 피부 비율 · 모자 색"""
    if not samples:
        return None
    P = {}
    for r in REG:
        px = np.concatenate([s[r]['px'] for s in samples if len(s[r]['px'])])
        h = cv2.calcHist([px.reshape(-1, 1, 3)], [0, 1, 2], None, HB, HR)
        h = (h / max(1.0, float(h.sum()))).astype(np.float32)
        P[r] = {'hist': h, 'med': np.median([s[r]['med'] for s in samples], axis=0),
                'edge': float(np.median([s[r]['edge'] for s in samples])),
                'lstd': float(np.median([s[r]['lstd'] for s in samples])),
                'skin': float(np.median([s[r]['skin'] for s in samples]))}
    hats = [s['hat']['med'] for s in samples if 'hat' in s]
    P['hat'] = np.median(hats, axis=0) if len(hats) >= 2 else None
    P['n'] = len(samples)
    return P


def profile_dist(A, B):
    """두 사람 프로필의 거리 성분 (작을수록 같은 옷)"""
    c = {}
    for r in REG:
        dm = A[r]['med'] - B[r]['med']
        c[r + '_dE'] = float(math.sqrt(dm[0] ** 2 + dm[1] ** 2 + dm[2] ** 2))
        c[r + '_bh'] = float(cv2.compareHist(A[r]['hist'], B[r]['hist'], cv2.HISTCMP_BHATTACHARYYA))
    c['tex'] = abs(A['upper']['edge'] - B['upper']['edge']) + abs(A['upper']['lstd'] - B['upper']['lstd']) / 100.0
    c['sleeve'] = abs(A['upper']['skin'] - B['upper']['skin'])
    if A['hat'] is not None and B['hat'] is not None:
        d = A['hat'] - B['hat']
        c['hat'] = float(math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2))
    else:
        c['hat'] = 0.0
    return c


def light_prob(comp, model):
    """거리 성분 → THEFT 확률 (같은 사람 변동 폭으로 나눈 뒤 log1p, 가중치는 모두 0 이상 = 거리가 멀수록 THEFT)"""
    z = sum(model['w'][k] * math.log1p(comp[k] / model['scale'][k]) for k in model['keys'])
    return 1.0 / (1.0 + math.exp(-(z + model['b'])))


def load_light_model(path):
    import os
    if path and not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    try:
        with open(path) as f:
            m = json.load(f)
        if m.get('version') == 5:
            assert m['names'] == V5_NAMES
        else:
            assert set(m['keys']) <= set(LIGHT_KEYS)
        return m
    except Exception:  # noqa
        return DEFAULT_LIGHT_MODEL_V5


# v6: 상위 판정 규칙 (개발 때 dev 클립 LOO로 고른 결과를 models/vlm_calib.json · models/emb_calib.json에 저장)
#   VLM 'calib' : '같은 옷' 확률(logprob). prompts = 물을 질문(same / diff=뒤집음 / 둘 다 평균), views = 주인·반출자 쌍 수(1: 좌우 바꿔 2회, 2: + 두 번째 크롭 쌍)
#                 feature 'z' = -logit(쌍 평균 확률), 'd' = logit(같은 사람 쌍 평균) - logit(쌍 평균), anchor = 같은 사람 쌍 (oo: 주인끼리, oott: + 반출자끼리)
#                 값 ≥ tau → THEFT. reliable=False(보정에서 상수 답보다 못함)면 결과를 쓰지 않고 vlm_fail 정책으로
#   임베딩 'emb' : CNN 특징 key의 log(주인-반출자 거리 / 같은 사람 거리) ≥ tau → THEFT
DEFAULT_VLM_CALIB = {'version': 6, 'judge': 'vlm', 'prompts': ['same', 'diff'], 'views': 1, 'feature': 'z', 'anchor': 'oo',
                     'tau': 0.0, 'band': 0.0, 'reliable': True, 'source': 'default (보정 안 됨: 확률 0.5 기준)'}
DEFAULT_EMB_CALIB = {'version': 6, 'judge': 'emb', 'key': 'm8_all', 'feature': 'ratio', 'tau': 1.0, 'band': 0.0,
                     'reliable': True, 'source': 'default (보정 안 됨)'}


def _load_calib(path, default):
    import os
    if path and not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    try:
        with open(path) as f:
            m = json.load(f)
        assert m.get('version') == 6 and m.get('judge') == default['judge'] and isinstance(m['tau'], (int, float))
        return dict(default, **m)
    except Exception:  # noqa
        return dict(default)


def load_vlm_calib(path):
    return _load_calib(path, DEFAULT_VLM_CALIB)


def load_emb_calib(path):
    return _load_calib(path, DEFAULT_EMB_CALIB)


def logit(p, eps=0.02):
    p = min(max(float(p), eps), 1 - eps)
    return math.log(p / (1 - p))


def calib_value(pp, prompts, views=1, feature='z', anchor='oo'):
    """질의별·질문별 '같은 옷' 확률 pp = {'ab': {'same': p, 'diff': p}, 'ba':..., 'ab2':..., 'oo':..., 'tt':...} → (판정 값 | None, 쓴 확률)
    질문 여러 개면 평균 (same과 뒤집은 diff의 평균 = 질문과 상관없는 답 쏠림 상쇄)"""
    def avg(name):
        v = [pp.get(name, {}).get(q) for q in prompts]
        v = [x for x in v if x is not None]
        return sum(v) / len(v) if v else None
    p = {k: avg(k) for k in ('ab', 'ba', 'ab2', 'oo', 'tt')}
    pair = [p[k] for k in (('ab', 'ba', 'ab2') if views == 2 else ('ab', 'ba')) if p[k] is not None]
    if not pair:
        return None, p
    s = sum(pair) / len(pair)
    if feature == 'z':
        return -logit(s), p
    anc = [p[k] for k in (('oo', 'tt') if anchor == 'oott' else ('oo',)) if p[k] is not None]
    if not anc:
        return None, p
    return logit(sum(anc) / len(anc)) - logit(s), p


def split_half_dists(samples, min_n=8):
    """같은 사람(한 트랙)의 앞 절반 vs 뒤 절반 거리 — 학습용 '같은 옷' 예시"""
    if len(samples) < min_n:
        return None
    ss = sorted(samples, key=lambda s: s['t'])
    h = len(ss) // 2
    A, B = person_profile(ss[:h]), person_profile(ss[h:])
    return profile_dist(A, B) if A and B else None


def color_name(lab_med):
    """Lab(OpenCV 8비트) 중앙값 → 색 이름 (표시용)"""
    L = lab_med[0] * 100.0 / 255.0
    a, b = lab_med[1] - 128.0, lab_med[2] - 128.0
    ch = math.hypot(a, b)
    if L < 22:                                   # 아주 어두운 옷(역광 등): 밝기에 비해 색이 남아 있으면 색 계열로 (v6: 표시용, 판정과 무관)
        if ch < max(2.5, 0.6 * (L + 2.0)):
            return 'black'
    elif ch < 9:
        return 'gray' if L < 75 else 'white'
    h = math.degrees(math.atan2(b, a)) % 360
    if L < 22:                                   # 아주 어두운 옷(역광 등): 색 계열만 표시
        return 'dark ' + ('red' if h < 45 or h >= 340 else 'brown' if h < 105 else 'green' if h < 200 else 'blue' if h < 290 else 'purple')
    if h < 45 or h >= 340:
        return 'pink' if L > 65 and ch < 35 else 'red'
    if h < 75:
        return 'brown' if L < 50 else ('beige' if ch < 30 else 'orange')
    if h < 105:
        return 'olive' if L < 50 else ('beige' if ch < 25 else 'yellow')
    if h < 200:
        return 'green'
    if h < 290:
        return 'navy' if L < 35 else 'blue'
    return 'purple'


def light_attrs(samples):
    """경량 특징에서 읽은 옷 속성 (VLM 없이 출력에 쓰는 요약)"""
    if not samples:
        return {}
    up = np.median([s['upper']['med'] for s in samples], axis=0)
    lo = np.median([s['lower']['med'] for s in samples], axis=0)
    edge = float(np.median([s['upper']['edge'] for s in samples]))
    skin = float(np.median([s['upper']['skin'] for s in samples]))
    return {'top_color': color_name(up), 'top_pattern': 'patterned' if edge > 0.12 else 'plain',
            'sleeve': 'short' if skin > 0.15 else 'long', 'bottom_color': color_name(lo)}


# ---------------------------------------------------------------- v5 경량 판정 (장면 밝기에 무관한 순위 기반 거리 · 사람 내부 변동 대비 비율)
V5_KEYS = ['u_ksL', 'u_ksC', 'u_qbh', 'u_dE', 'l_ksL', 'l_ksC', 'l_qbh', 'l_dE', 'tex', 'sleeve', 'hat']
V5_FLOOR = {'u_ksL': .05, 'u_ksC': .05, 'u_qbh': .05, 'u_dE': 3.0, 'l_ksL': .05, 'l_ksC': .05, 'l_qbh': .05, 'l_dE': 3.0,
            'tex': .02, 'sleeve': .05, 'hat': 3.0}
V5_RK = {'upper': 'u', 'lower': 'l'}


def profile5(samples):
    """사람 샘플 → 영역별 사람 픽셀 모음(Lab) · 질감 · 피부 비율 · 모자 색"""
    if not samples or len(samples) < 2:
        return None
    P = {}
    for r in REG:
        P[r] = {'px': np.concatenate([s[r]['px'] for s in samples]).astype(np.float32),
                'med': np.median([s[r]['med'] for s in samples], axis=0),
                'edge_s': float(np.median([s[r].get('edge_s', 0.0) for s in samples])),
                'skin': float(np.median([s[r]['skin'] for s in samples]))}
    hats = [s['hat']['med'] for s in samples if 'hat' in s]
    P['hat'] = np.median(hats, axis=0) if len(hats) >= 2 else None
    return P


def ks_stat(x, y):
    """두 표본 Kolmogorov–Smirnov 통계량 (순위만 씀 → 노출·밝기 수준과 무관)"""
    x, y = np.sort(x), np.sort(y)
    v = np.concatenate([x, y])
    return float(np.max(np.abs(np.searchsorted(x, v, 'right') / len(x) - np.searchsorted(y, v, 'right') / len(y))))


def quantile_bh(A, B, nb=(5, 4, 4)):
    """두 사람 픽셀을 합친 분위수로 칸을 나눈 Lab 3D 히스토그램의 Bhattacharyya 거리 (어두운 장면에서도 칸이 고르게 찬다)"""
    allp = np.concatenate([A, B])
    edges = [np.unique(np.quantile(allp[:, c], np.linspace(0, 1, n + 1))) for c, n in enumerate(nb)]
    shape = [max(1, len(e) - 1) for e in edges]
    def h(P):
        idx = tuple(np.clip(np.searchsorted(e[1:-1], P[:, c], 'right'), 0, sh - 1) for c, (e, sh) in enumerate(zip(edges, shape)))
        H = np.zeros(shape)
        np.add.at(H, idx, 1)
        return H / max(1.0, H.sum())
    return float(np.sqrt(max(0.0, 1.0 - float(np.sum(np.sqrt(h(A) * h(B)))))))


def dist5(A, B):
    c = {}
    for r, k in V5_RK.items():
        a, b = A[r]['px'], B[r]['px']
        c[k + '_ksL'] = ks_stat(a[:, 0], b[:, 0])
        c[k + '_ksC'] = max(ks_stat(a[:, 1], b[:, 1]), ks_stat(a[:, 2], b[:, 2]))
        c[k + '_qbh'] = quantile_bh(a, b)
        dm = A[r]['med'] - B[r]['med']
        c[k + '_dE'] = float(np.sqrt((dm ** 2).sum()))
    c['tex'] = abs(A['upper']['edge_s'] - B['upper']['edge_s'])
    c['sleeve'] = abs(A['upper']['skin'] - B['upper']['skin'])
    c['hat'] = float(np.sqrt(((A['hat'] - B['hat']) ** 2).sum())) if A['hat'] is not None and B['hat'] is not None else 0.0
    return c


def within5(samples, min_n=6):
    """같은 사람 앞 절반 vs 뒤 절반 거리 = 이 장면·이 사람의 '같은 옷인데도 생기는 차이'"""
    if len(samples) < min_n:
        return None
    ss = sorted(samples, key=lambda s: s['t'])
    h = len(ss) // 2
    A, B = profile5(ss[:h]), profile5(ss[h:])
    return dist5(A, B) if A and B else None


def v5_vector(between, within, model):
    """학습 특징: [가장 큰 '사람 내부 변동 대비 비율', 가장 큰 '전역 척도 대비 값'] + 성분별 비율"""
    ra, ab = [], []
    for k in V5_KEYS:
        den = (within[k] if within else model['scale'][k]) + V5_FLOOR[k]
        ra.append(math.log1p(between[k] / den))
        ab.append(math.log1p(between[k] / model['scale'][k]))
    return [max(ra), max(ab)] + ra


V5_NAMES = ['max_ratio', 'max_abs'] + [k + '_ratio' for k in V5_KEYS]
# models/light_model.json이 없을 때 쓰는 기본값 (train_light.py 결과로 교체됨)
DEFAULT_LIGHT_MODEL_V5 = {'version': 5, 'names': V5_NAMES,
                          'scale': {'u_ksL': 0.1536, 'u_ksC': 0.1571, 'u_qbh': 0.2266, 'u_dE': 3.5107, 'l_ksL': 0.0822, 'l_ksC': 0.1002, 'l_qbh': 0.1112, 'l_dE': 3.0, 'tex': 0.0386, 'sleeve': 0.0999, 'hat': 3.0},
                          'w': [1.3526, 1.0938, 1.235, 1.2156, 0.2308, 0.2951, 0.1801, 0.439, 0.04, 0.5302, 0.0, 0.0, 0.1931], 'b': -6.2064,
                          'source': 'default: train_light.py on 개발 PC (cv2), 실제 9 + 합성 14 클립'}


def light5(owner_samples, taker_samples, model):
    A, B = profile5(owner_samples), profile5(taker_samples)
    bt = dist5(A, B)
    wo, wt = within5(owner_samples), within5(taker_samples)
    wi = {k: max((x or {}).get(k, 0.0) for x in (wo, wt)) for k in V5_KEYS} if (wo or wt) else None
    x = v5_vector(bt, wi, model)
    z = sum(w * v for w, v in zip(model['w'], x)) + model['b']
    p = 1.0 / (1.0 + math.exp(-z))
    comp = {k: round(bt[k], 3) for k in V5_KEYS}
    comp['ratio'] = {k: round(v, 2) for k, v in zip(V5_KEYS, x[2:])}
    return float(p), comp


def aggregate(samples):
    out = {}
    for r in REG:
        meds = np.array([s[r]['med'] for s in samples])
        out[r] = {'med': np.median(meds, axis=0), 'hist': np.mean([s[r]['hist'] for s in samples], axis=0).astype(np.float32),
                  'edge': float(np.median([s[r]['edge'] for s in samples])),
                  'lstd': float(np.median([s[r]['lstd'] for s in samples])),
                  'skin': float(np.median([s[r]['skin'] for s in samples]))}
    return out


def view_stats(samples):
    """v8.2 박스 모양(가로/세로)·화면 대비 폭 중앙값 — 주인·반출자가 비슷한 거리·자세로 찍혔는지 보기 위함"""
    g = np.array([s['geo'] for s in samples if 'geo' in s], float)
    if len(g) < 3:
        return None
    x1, y1, x2, y2, W, H = g.T
    return float(np.median((x2 - x1) / np.maximum(1.0, y2 - y1))), float(np.median((x2 - x1) / W))


def palette_hist(samples):
    """v8.2 몸 전체 색 표본(full)의 Lab 3D 히스토그램 (L 16칸 × a·b 24칸, 합 1)"""
    px = [s['full']['px'] for s in samples if 'full' in s and len(s['full']['px'])]
    if not px:
        return None
    px = np.concatenate(px).astype(np.int32)
    L = np.clip(px[:, 0] // 16, 0, 15)
    a = np.clip((px[:, 1] - 80) // 4, 0, 23)
    b = np.clip((px[:, 2] - 80) // 4, 0, 23)
    h = np.bincount((L * 24 + a) * 24 + b, minlength=16 * 24 * 24).astype(np.float64)
    return (h / max(1.0, h.sum())).reshape(16, 24, 24)


def palette_cover(ht, ho, thr=0.003):
    """ht 색 중 ho에 (이웃 칸 포함) 있는 비율 — '이 사람에게 보인 색이 저 사람 옷 색 안에 있나'"""
    occ = ho >= thr
    o2 = occ.copy()
    for dl in (-1, 0, 1):
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                if dl or da or db:
                    o2 |= np.roll(np.roll(np.roll(occ, dl, 0), da, 1), db, 2)
    return float(ht[o2].sum())


def light_score(owner_samples, taker_samples, features='v4', model=None):
    """v4: THEFT 확률(0~1)과 거리 성분 / v3: 규칙 점수(0에 가까우면 같은 옷, 1 이상이면 다름)와 성분"""
    if features == 'v5':
        return light5(owner_samples, taker_samples, model if model and model.get('version') == 5 else DEFAULT_LIGHT_MODEL_V5)
    if features == 'v4':
        if model is None or model.get('version') == 5:
            model = DEFAULT_LIGHT_MODEL
        comp = profile_dist(person_profile(owner_samples), person_profile(taker_samples))
        p = light_prob(comp, model or DEFAULT_LIGHT_MODEL)
        return float(p), {k: round(float(v), 3) for k, v in comp.items()}
    if features == 'v3':
        features = 'full+hat'
    A, B = aggregate(owner_samples), aggregate(taker_samples)
    comp = {}
    for r in REG:
        dm = A[r]['med'] - B[r]['med']
        dE = math.sqrt((0.5 * dm[0]) ** 2 + dm[1] ** 2 + dm[2] ** 2)
        bh = float(cv2.compareHist(A[r]['hist'], B[r]['hist'], cv2.HISTCMP_BHATTACHARYYA))
        comp[r] = max(dE / 30.0, bh / 0.55)
    comp['texture'] = abs(A['upper']['edge'] - B['upper']['edge']) / 0.06 + abs(A['upper']['lstd'] - B['upper']['lstd']) / 40.0
    ha = [s['hat']['med'] for s in owner_samples if 'hat' in s]
    hb = [s['hat']['med'] for s in taker_samples if 'hat' in s]
    if len(ha) >= 2 and len(hb) >= 2:
        dm = np.median(ha, axis=0) - np.median(hb, axis=0)
        comp['hat'] = math.sqrt((0.5 * dm[0]) ** 2 + dm[1] ** 2 + dm[2] ** 2) / 30.0
    else:
        comp['hat'] = 0.0
    comp['sleeve'] = abs(A['upper']['skin'] - B['upper']['skin']) / 0.15
    keys = ['upper', 'lower'] + (['texture', 'sleeve'] if features in ('full', 'full+hat') else []) + (['hat'] if features == 'full+hat' else [])
    score = max(comp[k] for k in keys)
    return float(score), {k: round(float(v), 3) for k, v in comp.items()}


# ====================================================================== S0 장면 · 물체
class Obj:
    def __init__(self, oid, x, y, w, h, mask, template, ref, t_placed):
        self.id = oid
        self.x, self.y, self.w, self.h = x, y, w, h
        self.mask, self.template, self.ref = mask, template, ref
        self.t_placed = t_placed
        self.owner = None
        self.status = 'present'
        self.last_present = t_placed
        self.first_missing = None
        self.taken = None            # dict(t_take, t_confirm, taker)
        self.confirmed = False
        self.alone_since = None
        self.history = []

    @property
    def box(self):
        return np.array([self.x, self.y, self.x + self.w, self.y + self.h], float)

    @property
    def diag(self):
        return math.hypot(self.w, self.h)


class Scene:
    def __init__(self, cfg, W, H):
        self.cfg = cfg
        self.W, self.H = W, H
        self.w = cfg['work_w']
        self.h = int(round(H * self.w / W))
        self.sx = self.w / W
        self.bg_buf, self.ref = [], None
        self.bgr_buf, self.ref_bgr = [], None
        self.light = (1.0, 1.0, 1.0)
        self.prev_lab, self.prev_small = None, None
        self.counter = None
        self.objs, self.next_oid = [], 1
        fps_eff = cfg['fps'] / cfg['stride']
        self.static_n = max(2, int(round(cfg['static_sec'] * fps_eff)))

    def prep(self, frame):
        small = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_AREA)
        blur = cv2.GaussianBlur(small, (5, 5), 0)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
        self._blur = blur
        return small, lab

    def normalize(self, small, pmask):
        """조명 보정 (von Kries): 사람·물체를 뺀 배경에서 채널별 '기준/현재' 비율의 중앙값을 구해 곱한다.
        반환: (보정된 small BGR, 보정된 Lab). 변화가 작으면 그대로."""
        excl = pmask.copy()
        for o in self.objs:
            excl[o.y:o.y + o.h, o.x:o.x + o.w] = True
        sel = ~excl[::4, ::4]
        if sel.sum() < 300:
            return small, None
        cur = self._blur[::4, ::4][sel].astype(np.float32) + 1.0
        ref = self.ref_bgr[::4, ::4][sel].astype(np.float32) + 1.0
        g = np.median(ref / cur, axis=0)
        self.light = tuple(float(x) for x in g)
        if np.all(np.abs(g - 1.0) < 0.03):
            return small, None
        blur_c = np.clip(self._blur.astype(np.float32) * g, 0, 255).astype(np.uint8)
        small_c = np.clip(small.astype(np.float32) * g, 0, 255).astype(np.uint8)
        return small_c, cv2.cvtColor(blur_c, cv2.COLOR_BGR2LAB)

    def motion(self, lab):
        g = cv2.resize(lab[..., 0], (160, int(160 * self.h / self.w)), interpolation=cv2.INTER_AREA)
        if self.prev_small is None:
            self.prev_small = g
            return 1.0
        frac = float((cv2.absdiff(g, self.prev_small) > max(8.0, 18 * getattr(self, 'thr_scale', 1.0))).mean())
        self.prev_small = g
        return frac

    def feed_bg(self, lab, t):
        if self.ref is None:
            self.bg_buf.append(lab)
            self.bgr_buf.append(self._blur)
            if t >= self.cfg['bg_sec'] and len(self.bg_buf) >= 3:
                self.ref = np.median(np.stack(self.bg_buf), axis=0).astype(np.uint8)
                self.ref_bgr = np.median(np.stack(self.bgr_buf), axis=0).astype(np.uint8)
                self.counter = np.zeros(self.ref.shape[:2], np.int16)
                self.bg_buf, self.bgr_buf = [], []
                mL = float(self.ref[..., 0].mean())
                self.thr_scale = min(1.0, max(0.45, mL / self.cfg['adapt_ref_L'])) if self.cfg.get('adapt_thr') else 1.0
                self.cfg = dict(self.cfg, diff_thr=self.cfg['diff_thr'] * self.thr_scale)     # 이 장면 전용 사본 (전역 CFG는 그대로)
        return self.ref is not None

    def person_mask(self, boxes_full):
        m = np.zeros((self.h, self.w), bool)
        p = self.cfg['person_pad']
        for b in boxes_full:
            x1, y1, x2, y2 = (np.asarray(b) * self.sx)
            bw, bh = x2 - x1, y2 - y1
            x1, x2 = int(max(0, x1 - p * bw)), int(min(self.w, x2 + p * bw))
            y1, y2 = int(max(0, y1 - p * bh)), int(min(self.h, y2 + p * bh))
            m[y1:y2, x1:x2] = True
        return m

    def update_static(self, lab, d_ref, pmask, t):
        """새로 놓인 물체 후보를 찾는다. 반환: 새 영역 목록 [(x,y,w,h,mask)]"""
        thr = self.cfg['diff_thr']
        fg = (d_ref > thr) & ~pmask
        if self.cfg['shadow_suppress']:
            fg &= ~self.shadow(lab)
        for o in self.objs:
            if o.taken is None:
                fg[o.y:o.y + o.h, o.x:o.x + o.w] &= ~o.mask
        still = lab_dist(lab, self.prev_lab) < thr if self.prev_lab is not None else np.ones_like(fg)
        cand = fg & still
        self.counter = np.where(cand, np.minimum(self.counter + 1, 1000), np.maximum(self.counter - 2, 0)).astype(np.int16)
        stable = (self.counter >= self.static_n).astype(np.uint8)
        stable = cv2.morphologyEx(stable, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        stable = cv2.morphologyEx(stable, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(stable, 8)
        area_all = self.w * self.h
        out = []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if not (self.cfg['min_obj_area'] * area_all <= a <= self.cfg['max_obj_area'] * area_all):
                continue
            if x <= 1 or y <= 1 or x + w >= self.w - 1:                            # 화면 왼쪽·오른쪽·위 가장자리에 붙은 것(입·퇴장 중 잘린 사람 등) 제외
                continue
            if y + h >= self.h - 1 and (not self.cfg.get('allow_bottom_edge', True) or h > 0.5 * self.h):
                continue                                                           # v8.2: 아래 가장자리는 허용 (낮은 카메라에서 탁자 위 물건이 화면 아래로 잘림). 사람은 이미 pmask로 빠짐
            if min(w, h) < self.cfg['min_obj_side'] * self.sx:                     # 원본 기준 12px보다 가는 띠(문틀 그림자·조각) 제외
                continue
            out.append((int(x), int(y), int(w), int(h), lbl[y:y + h, x:x + w] == i))
        return out

    def shadow(self, lab):
        """그림자: 기준보다 밝기만 0.45~0.92배로 낮고 색(a,b)은 거의 같은 픽셀"""
        L, Lr = lab[..., 0].astype(np.float32), self.ref[..., 0].astype(np.float32) + 1.0
        ratio = L / Lr
        dab = np.abs(lab[..., 1].astype(np.int16) - self.ref[..., 1]) + np.abs(lab[..., 2].astype(np.int16) - self.ref[..., 2])
        return (ratio > 0.45) & (ratio < 0.92) & (dab < 10)

    def add_obj(self, x, y, w, h, mask, lab, t_placed):
        o = Obj(self.next_oid, x, y, w, h, mask, lab[y:y + h, x:x + w].copy(), self.ref[y:y + h, x:x + w].copy(), t_placed)
        self.next_oid += 1
        self.objs.append(o)
        self.counter[y:y + h, x:x + w][mask] = 0
        return o

    def merge_obj(self, o, x, y, w, h, mask, lab):
        """같은 물체가 여러 조각으로 잡혔을 때(하이라이트·손잡이·그림자 경계) 하나로 합친다"""
        x1, y1 = min(o.x, x), min(o.y, y)
        x2, y2 = max(o.x + o.w, x + w), max(o.y + o.h, y + h)
        m = np.zeros((y2 - y1, x2 - x1), bool)
        m[o.y - y1:o.y - y1 + o.h, o.x - x1:o.x - x1 + o.w] |= o.mask
        m[y - y1:y - y1 + h, x - x1:x - x1 + w] |= mask
        o.x, o.y, o.w, o.h, o.mask = x1, y1, x2 - x1, y2 - y1, m
        o.template = lab[y1:y2, x1:x2].copy()
        o.ref = self.ref[y1:y2, x1:x2].copy()
        self.counter[y:y + h, x:x + w][mask] = 0
        return o

    def obj_status(self, o, lab, pmask):
        sl = (slice(o.y, o.y + o.h), slice(o.x, o.x + o.w))
        if self.cfg.get('vis_by_look', True):
            # v8.2: 사람 박스가 물체를 덮어도(사람이 물체 뒤에 섬) 물체 영역이 물체 모양 그대로면 '있음', 빈 배경 그대로면 '없음'
            cur_all = lab[sl]
            f_all = float((lab_dist(cur_all, o.template)[o.mask] < self.cfg['diff_thr']).mean())
            o.look = (f_all, 0.0)
            if f_all >= self.cfg.get('present_all', 0.75):
                return 'present', 1.0, f_all, 0.0
            b_all = float((lab_dist(cur_all, o.ref)[o.mask] < self.cfg['diff_thr']).mean())
            o.look = (f_all, b_all)
            if b_all >= self.cfg.get('missing_all', 0.85):
                return 'missing', 1.0, f_all, b_all
        vis = o.mask & ~pmask[sl]
        vf = vis.sum() / max(1, o.mask.sum())
        if vf < self.cfg['occl_min']:
            return 'occluded', vf, 0.0, 0.0
        cur = lab[sl]
        thr = self.cfg['diff_thr']
        f_obj = float((lab_dist(cur, o.template)[vis] < thr).mean())
        f_bg = float((lab_dist(cur, o.ref)[vis] < thr).mean())
        if f_obj >= self.cfg['present_thr']:
            return 'present', vf, f_obj, f_bg
        if f_bg >= self.cfg['missing_thr']:
            return 'missing', vf, f_obj, f_bg
        return 'changed', vf, f_obj, f_bg


# ====================================================================== 파이프라인 (FSM)

def _as_list(v):
    """설정값을 칸 이름 목록으로: None → [] · 'scarf,bag' → ['scarf', 'bag'] (--set 으로 쉼표 글자열을 넣어도 됨) · 튜플/리스트 → 리스트"""
    if not v:
        return []
    if isinstance(v, str):
        return [x.strip() for x in v.split(',') if x.strip()]
    return list(v)

class Pipeline:
    """step(frame, t)를 프레임마다 부르고 finish()로 결과를 받는다. 오프라인 클립·실시간 데모 공용."""

    def __init__(self, cfg, detector, vlm=None, W=1280, H=720, log_frames=False):
        self.cfg, self.det, self.vlm = cfg, detector, vlm
        self.scene = Scene(cfg, W, H)
        self.tracker = Tracker(cfg['track_lost_sec'], cfg.get('exit_edge_sec'), W, cfg.get('edge_frac', 0.02))
        self.faults, self._fault, self._prev_tiny, self._same_since, self._prev_t = [], None, None, None, 0.0    # v6.7 입력 고장 구간
        self.wall0 = None                                          # 실시간 재생: 영상 0초에 해당하는 벽시계(perf_counter) — run_clip이 넣음
        self._attr_memo = {}                                       # v6.7 부위 질문 답 (크롭 → P(yes)) — 미리 계산한 것 재사용
        self.state = 'EMPTY'
        self.events = []
        self.n_analysed, self.n_yolo, self.since_yolo = 0, 0, 999
        self.last_boxes = np.zeros((0, 4), np.float32)
        self.t_ms = {'s0': 0.0, 'yolo': 0.0, 'track': 0.0, 'feat': 0.0, 'vlm': 0.0}
        self.decision = None
        self.pending = None           # (obj) TAKEN 후 반출자 퇴장을 기다리는 중
        self.vlm_calls = 0
        self.last_b2 = -1e9
        self.timeline = [] if log_frames else None
        self.t_now = 0.0
        self.light_model = load_light_model(cfg.get('light_model'))
        self.vlm_calib = load_vlm_calib(cfg.get('vlm_calib'))
        self.emb_calib = load_emb_calib(cfg.get('emb_calib'))
        self.keyframes = {} if cfg.get('keyframes') else None     # 교수님 예시처럼 핵심 장면 띠 (empty · person 1 · placed · person 2 · after)
        self.vlm_log = []                                          # 상위 판정 기록 (출력용)
        self._rng = np.random.default_rng(0)

    # ---------------------------------------------------------------- 기록
    def _keep(self, name, t, frame=None):
        """핵심 장면 축소본 저장 (keyframes=True일 때만)"""
        if self.keyframes is None or name in self.keyframes:
            return
        f = frame if frame is not None else self._cur_frame
        if f is None:
            return
        th = cv2.resize(f, (384, int(384 * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA)
        self.keyframes[name] = (round(t, 2), cv2.imencode('.jpg', th, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())

    def ev(self, t, kind, **kw):
        e = {'t': round(t, 2), 'event': kind, **kw}
        self.events.append(e)
        return e

    # ---------------------------------------------------------------- 메인 루프
    def _det_input(self, frame, lab):
        """v6: 어두운 장면(역광·저조도)에서는 YOLO가 사람을 놓치거나 박스가 흔들림 → 검출 입력만 감마로 밝힘.
        밝기는 지금 프레임(축소 Lab)의 평균 → 클립 중 조명이 바뀌어도 따라감. 판정에 쓰는 크롭·특징은 원본 그대로."""
        c = self.cfg
        if not c.get('det_lift'):
            return frame
        m = float(lab[..., 0].mean())
        tgt = float(c['det_lift_target'])
        if m >= tgt - 5 or m < 3:
            return frame
        g = round(max(0.35, math.log(tgt / 255.0) / math.log(max(m, 4.0) / 255.0)) * 20) / 20     # 0.05 단위로 묶어 LUT 재사용
        lut = self._lift_luts.get(g) if hasattr(self, '_lift_luts') else None
        if lut is None:
            self._lift_luts = getattr(self, '_lift_luts', {})
            lut = np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8)
            self._lift_luts[g] = lut
        self.det_lift_gamma = g
        return cv2.LUT(frame, lut)

    def step(self, frame, t):
        c = self.cfg
        self.t_now = t
        self._cur_frame = frame if self.keyframes is not None else None
        if self.keyframes is not None and 'empty' not in self.keyframes:
            self._keep('empty', t)
        t0 = time.perf_counter()
        if c.get('fault_guard') and self._input_fault(frame, t):
            self.t_ms['s0'] += (time.perf_counter() - t0) * 1e3
            return                                              # 고장 프레임: 기준·물체·FSM을 갱신하지 않음
        small, lab = self.scene.prep(frame)
        ready = self.scene.feed_bg(lab, t)
        mot = self.scene.motion(lab)
        self.t_ms['s0'] += (time.perf_counter() - t0) * 1e3
        if not ready:
            self.scene.prev_lab = lab
            return
        self.n_analysed += 1
        # ---- 게이트: YOLO를 부를지
        alive = self.tracker.alive()
        run = (not c['gate']) or mot >= c['motion_thr'] or (alive and self.since_yolo >= c['idle_yolo_every']) \
            or (c.get('pending_yolo') and self.pending is not None and alive)     # v6.7: 판정 대기 중엔 매 프레임 (나감을 빨리 앎)
        fresh = False
        if run:
            t1 = time.perf_counter()
            d = self.det(self._det_input(frame, lab))
            self.t_ms['yolo'] += (time.perf_counter() - t1) * 1e3
            self.n_yolo += 1
            self.since_yolo = 0
            boxes = d['boxes']
            cls_ = d.get('cls')
            if cls_ is not None and len(cls_):
                # v11: 같은 YOLO가 가방 종류(배낭 24 · 핸드백 26 · 여행가방 28)도 찾음 → 사람 박스는 사람 기준 신뢰도로 다시 거름
                cls_ = np.asarray(cls_); sc_ = np.asarray(d['scores'])
                if c.get('bag_det'):
                    self.last_bags = boxes[np.isin(cls_, list(c.get('bag_classes') or ())) & (sc_ >= c.get('bag_conf', 0.25))]
                boxes = boxes[(cls_ == 0) & (sc_ >= c['det_conf'])]
            elif c.get('bag_det'):
                self.last_bags = None
            self.last_boxes = boxes
            fresh = True
        else:
            self.since_yolo += 1
        t2 = time.perf_counter()
        # YOLO를 건너뛴 프레임: 트랙은 마지막 위치에 그대로 있다고 보되, t_last는 실제로 검출된 시각만 기록한다
        # (사람이 있으면 idle_yolo_every마다 YOLO가 다시 돌아 확인한다)
        tracks = self.tracker.update(self.last_boxes, t) if fresh else self.tracker.alive()
        self.t_ms['track'] += (time.perf_counter() - t2) * 1e3
        if fresh and c.get('bag_det'):
            self._bag_flags(tracks, t)
        # ---- S0: 사람 마스크, (조명 보정), 기준 대비 차이, 정지 물체
        t3 = time.perf_counter()
        pmask = self.scene.person_mask(self.last_boxes)
        self._pmask = pmask
        if c['light_norm']:
            small_c, lab_c = self.scene.normalize(small, pmask)
            if lab_c is not None:
                small, lab = small_c, lab_c
        d_ref = lab_dist(lab, self.scene.ref)
        self._lab = lab
        new_regions = self.scene.update_static(lab, d_ref, pmask, t)
        # 물체 주변(박스 2배)이 큰 변화로 덮였는지 기록 → 사람이 검출되지 않아도 '무언가가 다가와 가렸다'는 근거
        for o in self.scene.objs:
            if o.confirmed and o.taken is None:
                x0, y0 = int(max(0, o.x - o.w)), int(max(0, o.y - o.h))
                reg = d_ref[y0:int(o.y + 2 * o.h), x0:int(o.x + 2 * o.w)]
                if reg.size and float((reg > self.scene.cfg['diff_thr']).mean()) > 0.45:
                    o.near_motion_t = t
        self.t_ms['s0'] += (time.perf_counter() - t3) * 1e3
        # ---- 옷 특징 샘플 (YOLO가 새로 본 프레임만)
        if fresh:
            t4 = time.perf_counter()
            fg = d_ref > self.scene.cfg['diff_thr']
            self._sample_people(frame, small, lab, fg, tracks, t)
            self.t_ms['feat'] += (time.perf_counter() - t4) * 1e3
        # ---- 물체 생성 / 이동 처리
        for (x, y, w, h, m) in new_regions:
            self._on_new_region(x, y, w, h, m, lab, t)
        # ---- 물체 상태 · FSM
        for o in list(self.scene.objs):
            if o.taken is not None and o.taken.get('cancelled') is not True and o.taken.get('decided'):
                continue
            st, vf, fo, fb = self.scene.obj_status(o, lab, pmask)
            o.status = st
            # v8.2 들린 순간(시각 추정용): 가려진 채라도 물체 모양은 거의 없고(< soft_obj) 빈 배경이 절반쯤(≥ soft_bg) 보이기 시작한 첫 프레임
            if st == 'present':
                o.soft_t, o.back_since, o.sharp_t = None, None, None
                o.__dict__.setdefault('_fa_hist', []).append((t, 1.0))
            elif st != 'missing' and getattr(o, 'look', None) is not None and o.first_missing is None:   # 빈자리 확정 프레임 자체는 제외 (그 앞에 증거가 있을 때만)
                fa, ba = o.look
                # 가려진 채로 물체 모양이 꽤(≥ soft_back) 0.5초 넘게 보이면 = 다시 놓였거나 아직 그 자리 → '대략 보임' 시각 갱신, 들림 증거 지움 (들었다 다시 놓기)
                if fa >= c.get('soft_back', 0.55):
                    o.back_since = getattr(o, 'back_since', None) or t
                    if t - o.back_since >= 0.5:
                        o.soft_seen, o.soft_t, o.sharp_t = t, None, None
                else:
                    o.back_since = None
                if getattr(o, 'soft_t', None) is None and fa < c.get('soft_obj', 0.2) and ba >= c.get('soft_bg', 0.45):
                    o.soft_t = t
                    o.soft_prev = getattr(o, '_t_prev', t)
                # v12: 물체 모양이 0.3초 안에 0.5↑ → 0.3↓로 뚝 떨어진 첫 프레임 (손·팔이 덮으며 집음). 다시 0.5초 넘게 보이면 지움(위 soft_seen)
                hist = o.__dict__.setdefault('_fa_hist', [])
                hist.append((t, fa))
                del hist[:-12]
                if getattr(o, 'sharp_t', None) is None and fa < c.get('sharp_low', 0.3) and any(f0 >= c.get('sharp_high', 0.5) for t0, f0 in hist if t - t0 <= 0.35):
                    o.sharp_t = t
            o._t_prev = t
            if not o.confirmed:
                self._confirm(o, st, t)
                continue
            self._fsm(o, st, t)
        # ---- B2: 게이트 없이 N초마다 모든 사람 VLM
        if c['mode'] == 'B2' and self.vlm is not None and t - self.last_b2 >= c['b2_interval']:
            self.last_b2 = t
            for tr in self.tracker.alive():
                if tr.crops:
                    self._vlm_track(tr, n=1, latest=True)
        # ---- 반출자가 나감(또는 자리를 떠남) → 판정
        if self.pending is not None:
            self._check_trigger(t)
        self.scene.prev_lab = lab
        if self.timeline is not None:
            self.timeline.append({'t': round(t, 2), 'state': self.state, 'mot': round(mot, 4), 'yolo': fresh,
                                  'light': [round(x, 3) for x in self.scene.light],
                                  'n_person': len(self.last_boxes),
                                  'objs': [(o.id, o.status) for o in self.scene.objs]})

    # ---------------------------------------------------------------- 사람 샘플
    def _sample_people(self, frame, small, lab, fg, tracks, t):
        sx = self.scene.sx
        H = frame.shape[0]
        boxes = [tr.box for tr in tracks]
        for tr in tracks:
            if any(iou(tr.box, b) > 0.05 for b in boxes if b is not tr.box):
                continue                       # 다른 사람과 겹친 프레임은 특징이 섞이므로 건너뜀
            bh = tr.box[3] - tr.box[1]
            bw = tr.box[2] - tr.box[0]
            if bh < 0.25 * H:
                continue
            side = tr.box[0] <= 2 or tr.box[2] >= frame.shape[1] - 3
            if bw < 0.2 * bh or (side and bw < 0.45 * bh):
                continue                       # 화면 옆에 걸쳐 일부만 보이는 박스(입·퇴장 중)는 배경이 섞임
            f = person_features(lab, fg, tr.box * sx, small, self.cfg.get('reg_cut_top', True))
            if f is None:
                continue
            f['t'] = t
            tr.samples.append(f)
            if self.cfg.get('collect_train') and self.cfg.get('train_jitter'):
                j = self.cfg['train_jitter']
                b = tr.box.astype(np.float64)
                d = self._rng.uniform(-j, j, 4) * np.array([b[2] - b[0], b[3] - b[1]] * 2)
                fj = person_features(lab, fg, (b + d) * sx, small, self.cfg.get('reg_cut_top', True))
                if fj is not None:
                    fj['t'] = t
                    tr.samples_j = getattr(tr, 'samples_j', [])
                    tr.samples_j.append(fj)
            if len(tr.samples) > 80:
                tr.samples = tr.samples[::2]
            # VLM용 원본 크롭: 박스 높이가 클수록, 화면에 잘리지 않을수록 좋음
            x1, y1, x2, y2 = tr.box
            cut = (y1 <= 2) + (y2 >= H - 3)
            score = bh * (0.6 if cut else 1.0)
            if self.cfg.get('crop_pool', True):
                kb = int(t // 1.0)
                cur = tr.pool.get(kb)
                if cur is None or score > 1.1 * cur[0]:
                    pw, ph = 0.05 * (x2 - x1), 0.03 * bh
                    xa, ya = int(max(0, x1 - pw)), int(max(0, y1 - ph))
                    xb, yb = int(min(frame.shape[1], x2 + pw)), int(min(H, y2 + ph))
                    tr.pool[kb] = (score, t, cv2.imencode('.jpg', frame[ya:yb, xa:xb], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
                    if len(tr.pool) > 40:
                        del tr.pool[min(tr.pool)]
            if not tr.crops or score > min(cs[0] for cs in tr.crops) or len(tr.crops) < 4:
                if all(abs(t - cs[1]) >= 0.5 for cs in tr.crops):
                    pw, ph = 0.05 * (x2 - x1), 0.03 * bh
                    xa, ya = int(max(0, x1 - pw)), int(max(0, y1 - ph))
                    xb, yb = int(min(frame.shape[1], x2 + pw)), int(min(H, y2 + ph))
                    jpg = cv2.imencode('.jpg', frame[ya:yb, xa:xb], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
                    tr.crops.append((score, t, jpg))
                    tr.crops = sorted(tr.crops, key=lambda z: -z[0])[:4]
                    if self.keyframes is not None:
                        th = cv2.resize(frame, (384, int(384 * H / frame.shape[1])), interpolation=cv2.INTER_AREA)
                        tr.thumbs = getattr(tr, 'thumbs', {})
                        tr.thumbs[round(t, 2)] = cv2.imencode('.jpg', th, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()

    # ---------------------------------------------------------------- 물체
    def _same_object(self, o, pix, area, x, y, w, h):
        """옮김 판정용: 원래 물체 o와 새 영역(pix = 그 영역의 Lab 픽셀들)이 크기·색이 같은가"""
        ar = area / max(1, int(o.mask.sum()))
        c0 = o.template[o.mask].reshape(-1, 3).astype(np.float32).mean(0)
        c1 = pix.reshape(-1, 3).astype(np.float32).mean(0)
        dc = float(0.6 * abs(c0[0] - c1[0]) + abs(c0[1] - c1[1]) + abs(c0[2] - c1[2]))
        far = math.hypot(x + w / 2 - (o.x + o.w / 2), y + h / 2 - (o.y + o.h / 2)) / max(1.0, o.diag)
        d0, d1 = sorted((o.w, o.h)), sorted((w, h))                  # 회전(눕힘·세움) 허용: 짧은 변끼리·긴 변끼리
        box_ok = all(0.6 <= b / max(1, a) <= 1.7 for a, b in zip(d0, d1)) and ar >= 0.25   # 박스 크기가 같고 마스크가 일부라도 잡힘
        size_ok = self.cfg['reloc_area'][0] <= ar <= self.cfg['reloc_area'][1] or box_ok
        ok = size_ok and dc <= self.cfg['reloc_color']
        if self.cfg['relocate_ratio'] is not None and far > self.cfg['relocate_ratio']:
            ok = False
        return ok, {'area': round(ar, 2), 'box_ok': bool(box_ok), 'color': round(dc, 1), 'dist': round(far, 1)}

    def _reloc_on_confirm(self, p, t):
        """새 물체 p가 확정되는 순간, 원래 자리에서 안 보이는 물체(사라짐 대기·도난 대기·판정 후)와 크기·색이 같으면
        p를 새로 등록하지 않고 원래 물체를 p 자리로 옮긴다 (주인 유지). 조각이 여러 번에 걸쳐 합쳐진 경우를 잡기 위함."""
        cands = []
        for o in self.scene.objs:
            if o is p or not o.confirmed:
                continue
            if o.taken is None and o.first_missing is None and o.status == 'present':
                continue
            if o.taken is not None and o.taken.get('decided') and not self.cfg['reloc_after_decision']:
                continue
            ok, info = self._same_object(o, p.template[p.mask], int(p.mask.sum()), p.x, p.y, p.w, p.h)
            self.ev(t, 'RELOC_CHECK', obj=o.id, cand=p.id, ok=ok, on_confirm=True, **info)
            if ok:
                cands.append((info['color'], o))
        if not cands:
            return False
        o = min(cands, key=lambda z: z[0])[1]
        self.scene.objs.remove(p)
        self.ev(t, 'MERGED_INTO', obj=o.id, cand=p.id)
        lab = getattr(self, '_lab', None)
        self._relocate(o, p.x, p.y, p.w, p.h, p.mask, lab if lab is not None else self.scene.ref, t, via='confirm')
        return True

    def _absorb_fragments(self, o, t, lab):
        """옮긴 물체 o에 붙어 있는, 방금 생긴(확정 전) 조각 물체들을 합친다 (한 물건이 여러 조각으로 잡히는 경우)"""
        changed = True
        while changed:
            changed = False
            for p in list(self.scene.objs):
                if p is o or p.confirmed or p.taken is not None or t - getattr(p, 't_created', -1e9) > self.cfg['merge_sec'] + 1.5:
                    continue
                gap = max(3.0, self.cfg['merge_gap'] * max(o.h, p.h))
                if p.x <= o.x + o.w + gap and o.x <= p.x + p.w + gap and p.y <= o.y + o.h + gap and o.y <= p.y + p.h + gap:
                    self.scene.objs.remove(p)
                    self.scene.merge_obj(o, p.x, p.y, p.w, p.h, p.mask, lab)
                    self.ev(t, 'MERGED_INTO', obj=o.id, cand=p.id)
                    changed = True

    def _relocate(self, o, x, y, w, h, m, lab, t, via):
        """o를 (x,y,w,h,m) 위치로 옮긴다. 도난 대기·확정·판정이 있었으면 취소/정정 (주인은 그대로)"""
        prev = [int(v / self.scene.sx) for v in o.box]
        prev_box, prev_fm, prev_h = o.box.copy(), o.first_missing, o.h
        o.x, o.y, o.w, o.h, o.mask = x, y, w, h, m
        o.template = lab[y:y + h, x:x + w].copy()
        o.ref = self.scene.ref[y:y + h, x:x + w].copy()
        self.scene.counter[y:y + h, x:x + w][m] = 0
        o.first_missing = None
        o.last_present = t
        o.status = 'present'
        o.t_created = t                                   # 뒤따라 잡히는 조각을 이 물체에 합치도록
        tk = o.taken
        if tk is not None:
            if self.pending is o:
                self.pending = None
            if tk.get('decided') and self.decision is not None:
                old = {k: self.decision.get(k) for k in ('answer', 'route', 't_take', 'light')}
                self.decision = {'answer': 'OWNER', 't_take': None, 'route': 'relocated', 'retracted': old,
                                 'owner': self.decision.get('owner')}
                self.ev(t, 'RETRACTED', obj=o.id, was=old.get('answer'))
            o.taken = None
            if not tk.get('decided'):
                self._drop_upper(o, t, 'relocated')
            if self.state in ('TAKEN', 'DONE'):
                self.state = 'OWNER_AWAY'
        self._absorb_fragments(o, t, lab)
        self.ev(t, 'RELOCATED', obj=o.id, via=via, frm=prev, to=[int(v / self.scene.sx) for v in o.box])
        # v6.7: 같은 물건의 다른 조각(붙어 있던 물체가 비슷한 때 함께 사라짐)도 같이 옮겨진 것 → 도난 대기 취소
        if prev_fm is not None:
            for p in list(self.scene.objs):
                if p is o or p.taken is None or p.taken.get('decided') or p.first_missing is None:
                    continue
                gap = box_dist(p.box, prev_box)
                if abs(p.first_missing - prev_fm) <= 2.0 and gap <= 0.5 * max(prev_h, p.h):
                    self.scene.objs.remove(p)
                    if self.pending is p:
                        self.pending = None
                        if self.state == 'TAKEN':
                            self.state = 'OWNER_AWAY'
                    self.ev(t, 'MERGED_INTO', obj=o.id, cand=p.id, why='fragment_relocated')

    def _on_new_region(self, x, y, w, h, m, lab, t):
        sx = self.scene.sx
        # 옮김 (N2: 들었다 놓기) — 원래 자리에서 안 보이는(사라짐 대기·도난 확정·판정 후) 물체와 크기·색이 같은
        # 물체가 화면 안 어디든 새로 놓이면, 새 물체를 만들지 않고 원래 물체를 그 자리로 옮긴다 (주인은 원래 놓은 사람 그대로)
        cands = []
        for o in self.scene.objs:
            if not o.confirmed:
                continue
            decided = o.taken is not None and o.taken.get('decided')
            if decided and not self.cfg['reloc_after_decision']:
                continue
            if o.taken is None and o.first_missing is None and o.status == 'present':
                continue                                   # 원래 자리에 그대로 보이는 물체는 옮겨진 게 아님
            ok, info = self._same_object(o, lab[y:y + h, x:x + w][m], int(m.sum()), x, y, w, h)
            self.ev(t, 'RELOC_CHECK', obj=o.id, ok=ok, **info)
            if ok:
                cands.append((info['color'], o))
        if cands:
            o = min(cands, key=lambda z: z[0])[1]
            self._relocate(o, x, y, w, h, m, lab, t, via='new_region')
            return
        # v8.2 제자리에 다시 놓음 (N2: 들었다 놓기 — 돌려 놓거나 세워 놓아 크기·모양이 달라져도): 사라진 지 putback_sec 안에
        # 원래 자리(처음 놓인 박스)에 새 물체가 생기면 같은 물건을 다시 놓은 것 → 원래 물체를 그 자리로 옮김 (도난 대기·판정 취소)
        if self.cfg.get('putback_sec'):
            nb = np.array([x, y, x + w, y + h], float)
            for o in self.scene.objs:
                if not o.confirmed:
                    continue
                fm = o.first_missing if o.first_missing is not None else ((o.taken or {}).get('first_missing'))
                if fm is None or t - fm > self.cfg['putback_sec']:
                    continue
                if o.taken is not None and o.taken.get('decided') and not self.cfg['reloc_after_decision']:
                    continue
                b0 = np.asarray(o.box0, float) * sx if getattr(o, 'box0', None) is not None else np.asarray(o.box, float)
                cx, cy = x + w / 2, y + h / 2
                if iou(nb, b0) >= 0.2 or (b0[0] <= cx <= b0[2] and b0[1] <= cy <= b0[3]):
                    self.ev(t, 'PUT_BACK', obj=o.id, box=[int(v / sx) for v in nb])
                    self._relocate(o, x, y, w, h, m, lab, t, via='put_back')
                    return
        # 방금(merge_sec 안에) 생긴 물체 바로 옆에 붙은 조각이면 같은 물체로 합친다
        # (실제 영상: 컵 하나가 하이라이트·손잡이 때문에 2~4조각으로 잡혀 t_take가 조각마다 달라지던 문제)
        for o in self.scene.objs:
            if o.taken is not None or o.first_missing is not None:
                continue
            if t - getattr(o, 't_created', -1e9) > self.cfg['merge_sec']:
                continue
            gap = max(3.0, self.cfg['merge_gap'] * max(o.h, h))
            if (x <= o.x + o.w + gap and o.x <= x + w + gap and y <= o.y + o.h + gap and o.y <= y + h + gap):
                self.scene.merge_obj(o, x, y, w, h, m, lab)
                self.ev(t, 'MERGED', obj=o.id, box=[int(v) for v in o.box / sx])
                return
        if any(o.taken is None for o in self.scene.objs) and self.state not in ('EMPTY',):
            # 이미 감시 중인 물체가 있으면 추가 물체는 기록만 (클립당 시나리오 1개)
            pass
        t_place = t - self.cfg['static_sec']
        # v8.2 새 물체로 보지 않을 영역 → 기준 배경으로 흡수 (같은 자리에서 다시 생기지 않게)
        ob_new = np.array([x, y, x + w, y + h], float) / sx
        why = None
        if self.cfg.get('reject_sliver', True) and h > 3.5 * w and w / sx <= 60:
            why = 'sliver'                                # 높이가 폭의 3.5배 넘는 가는 띠 (문틀·벽 모서리 밝기 변화). 실제 물건은 병도 2.3배 이하
        elif self.cfg.get('place_near') is not None:
            dmin = self._nearest_person(ob_new, t_place - 3.0, t_place + 1.5)
            if dmin is None or dmin > self.cfg['place_near']:
                why = 'no_person'                         # 놓인 시각 전후에 가까이 간 사람이 없음 = 조명·노출 변화, 그림자
        if why == 'sliver' and self.cfg.get('sliver_keep_near', True):
            dmin = self._nearest_person(ob_new, t_place - 3.0, t + 0.5)
            if dmin is not None and dmin <= self.cfg.get('place_near', 1.0):
                # 사람이 옆에 있으면 물건이 밀려 들어오는 중일 수 있음 → 흡수하지 않고 넘김 (다 놓이면 넓은 영역으로 다시 잡힘)
                if t - getattr(self, '_last_sliver_ev', -1e9) > 1.0:
                    self.ev(t, 'CANDIDATE_DEFERRED', why='sliver_near_person', box=[int(v) for v in ob_new])
                    self._last_sliver_ev = t
                return
        if why:
            self.scene.ref[y:y + h, x:x + w][m] = lab[y:y + h, x:x + w][m]
            self.scene.counter[y:y + h, x:x + w][m] = 0
            self.ev(t, 'CANDIDATE_REJECTED', why=why, box=[int(v) for v in ob_new])
            return
        o = self.scene.add_obj(x, y, w, h, m, lab, t_place)
        o.t_created = t
        # 주인 = 놓인 시점 전후에 물체에 가장 가까웠던 사람
        best, bd = None, 1e9
        ob = o.box / sx
        for tr in self.tracker.tracks:
            if tr.t_last < t_place - 1.5 or tr.t_first > t:
                continue
            b = tr.box_at(t_place)
            d = box_dist(b, ob) / max(1.0, b[3] - b[1])
            if d < bd:
                best, bd = tr, d
        if best is None:
            best = self._owner_fallback(ob, t_place, t)
        o.owner = best.id if best is not None else None
        o.box0 = ob                                       # 처음 놓인 자리 (옮겨도 주인 찾기는 여기 기준)
        self.ev(t, 'CANDIDATE', obj=o.id, t_placed=round(t_place, 2), owner=o.owner)

    def _nearest_person(self, ob, t0, t1):
        """[t0, t1] 동안 물체 박스 ob(원본 좌표)에 가장 가까웠던 사람까지 거리 / 그 사람 키. 사람이 없으면 None"""
        best = None
        for tr in self.tracker.tracks:
            if tr.t_last < t0 or tr.t_first > t1:
                continue
            hs = [b for (tt, b) in tr.hist if t0 <= tt <= t1] or ([tr.box] if tr.t_first <= t1 and tr.t_last >= t0 else [])
            for b in hs:
                d = box_dist(b, ob) / max(1.0, b[3] - b[1])
                best = d if best is None else min(best, d)
        return best

    def _owner_fallback(self, ob, t_place, t_now, back=8.0):
        """놓은 순간 근처에 검출된 사람이 없을 때(검출이 끊김·빨리 퇴장): 놓기 전 back초 안에 있었던 트랙 중
        물체에 가장 가까이 갔던 사람을 주인으로 (공지: 한 번에 한 명씩 등장)"""
        best, bd = None, 1e9
        for tr in self.tracker.tracks:
            if tr.t_last < t_place - back or tr.t_first > t_now:
                continue
            hs = [b for (tt, b) in tr.hist if t_place - back <= tt <= t_place + 1.0] or [tr.box]
            d = min(box_dist(b, ob) / max(1.0, b[3] - b[1]) for b in hs)
            if d < bd:
                best, bd = tr, d
        return best

    def _confirm(self, o, st, t):
        """후보 물체 확정: 근처에 사람이 없는 상태에서 confirm_sec 동안 그대로 보이면 확정.
        그 전에 사라지면 그림자·사람 잔상으로 보고 버린다."""
        sx = self.scene.sx
        if o not in self.scene.objs:                       # v8.2: 같은 프레임에서 다른 물체에 합쳐진 조각
            return
        if st == 'missing':
            self.scene.objs.remove(o)
            self.ev(t, 'CANDIDATE_DROPPED', obj=o.id)
            return
        near = any(box_dist(tr.box * sx, o.box) < self.cfg['confirm_near'] * (tr.box[3] - tr.box[1]) * sx
                   for tr in self.tracker.alive())
        if st == 'present' and not near:
            if o.alone_since is None:
                o.alone_since = t
            if t - o.alone_since >= self.cfg['confirm_sec']:
                if self._reloc_on_confirm(o, t):          # 확정되는 새 물체가 사라진 물체와 같으면 = 옮김 (조각이 다 모인 뒤 다시 확인, v6.4)
                    return
                if self.cfg.get('merge_at_confirm', True):  # v8.2: 겹치거나 붙어 있는 확정 전 조각을 합쳐 물건 전체를 감시 (한 조각만 감시하면 돌려 놓기·만지기에 '사라짐'으로 오판)
                    def touch(a, b):
                        gap = max(3.0, self.cfg['merge_gap'] * max(a.h, b.h))
                        return b.x <= a.x + a.w + gap and a.x <= b.x + b.w + gap and b.y <= a.y + a.h + gap and a.y <= b.y + b.h + gap
                    # 이미 확정된 같은 주인 물체와 붙어 있으면 = 같은 물건의 나머지 조각 → 그 물체에 합침 (클립당 물건 1개)
                    host = next((q for q in self.scene.objs if q is not o and q.confirmed and q.taken is None and q.first_missing is None
                                 and (q.owner == o.owner or o.owner is None) and touch(q, o)), None)
                    if host is not None:
                        self.scene.objs.remove(o)
                        self.scene.merge_obj(host, o.x, o.y, o.w, o.h, o.mask, self._lab)
                        self.ev(t, 'MERGED_INTO', obj=host.id, cand=o.id, why='confirmed_neighbor')
                        return
                    grown = True
                    while grown:                                 # 합쳐서 커지면 다시 훑음 (순서 때문에 못 합친 조각이 없게)
                        grown = False
                        for p in list(self.scene.objs):
                            if p is o or p.confirmed or p.taken is not None:
                                continue
                            if touch(o, p):
                                self.scene.objs.remove(p)
                                self.scene.merge_obj(o, p.x, p.y, p.w, p.h, p.mask, self._lab)
                                self.ev(t, 'MERGED_INTO', obj=o.id, cand=p.id, why='at_confirm')
                                grown = True
                o.confirmed = True
                o.last_present = t
                if self.state == 'EMPTY':
                    self.state = 'PLACED'
                self._keep('object placed', t)
                self.ev(t, 'PLACED', obj=o.id, t_placed=round(o.t_placed, 2), owner=o.owner,
                        box=[int(v / sx) for v in o.box])
                ow = self.tracker.get(o.owner) if o.owner else None
                if self.state == 'PLACED' and (ow is None or not ow.alive):
                    self.state = 'OWNER_AWAY'
                    self.ev(t, 'OWNER_AWAY', obj=o.id)
                    self._owner_pre(o, t)
        else:
            o.alone_since = None

    def _fsm(self, o, st, t):
        c = self.cfg
        sx = self.scene.sx
        # 주인 자리 비움
        if self.state == 'PLACED' and o.owner is not None:
            ow = self.tracker.get(o.owner)
            if ow is None or not ow.alive or box_dist(ow.box * sx, o.box) > c['owner_away_ratio'] * o.diag:
                self.state = 'OWNER_AWAY'
                self.ev(t, 'OWNER_AWAY', obj=o.id)
                self._owner_pre(o, t)
        if o.taken is not None:
            if st == 'present' and not o.taken.get('decided'):    # 확정 후 다시 보임 → 취소
                o.taken = None; o.first_missing = None; o.last_present = t
                self._drop_upper(o, t, 'take_cancelled')
                if self.pending is o:
                    self.pending = None
                self.state = 'OWNER_AWAY'
                self.ev(t, 'TAKE_CANCELLED', obj=o.id)
            return
        if st == 'present':
            if o.first_missing is not None:
                self._drop_upper(o, t, 'reappeared')
            o.last_present, o.first_missing = t, None
        elif st == 'missing':
            if o.first_missing is None:
                o.first_missing = t
                self.ev(t, 'MISSING', obj=o.id)
                if c.get('upper_at') == 'missing' and c['mode'] in ('P', 'B3'):
                    self._start_upper_provisional(o, t)
            if t - o.first_missing >= c['debounce_sec']:
                self._on_taken(o, t)

    def _find_taker(self, o):
        """사라질 무렵(마지막으로 보인 때 −0.5초 ~ 빈자리가 보인 때 +1초) 물체에 가장 가까이 있던 사람 트랙"""
        ob = o.box / self.scene.sx
        best, bd = None, 1e9
        for tr in self.tracker.tracks:
            if tr.t_last < o.last_present - 0.5 or tr.t_first > o.first_missing + 1.0:
                continue
            ts = [h for h in tr.hist if o.last_present - 0.5 <= h[0] <= o.first_missing + 1.0]
            if not ts:
                continue
            d = min(box_dist(b, ob) / max(1.0, b[3] - b[1]) for _, b in ts)
            if d < bd:
                best, bd = tr, d
        return best

    def _start_upper_provisional(self, o, t):
        """upper_at='missing': 빈자리가 처음 보인 순간(사라짐 확정 전) 그때까지의 반출자 후보로 상위 판정을 미리 시작.
        다시 보이면(들었다 놓기) 버리고, 확정 때 반출자가 같으면 그대로 쓴다."""
        tr = self._find_taker(o)
        if tr is None:
            return
        tk = {'t_take': round(self._estimate_t_take(o), 2), 'taker': tr.id, 'last_present': round(o.last_present, 2),
              'first_missing': round(o.first_missing, 2), 't_confirm': None}
        self._start_upper(o, t, tk=tk)
        self.ev(t, 'UPPER_EARLY', obj=o.id, taker=tr.id)

    def _drop_upper(self, o, t, why):
        up = getattr(o, 'upper', None)
        if up is not None:
            self.ev(t, 'UPPER_DROPPED', obj=o.id, why=why, pieces=list(up['pieces']), dur=round(up['dur'], 2))
            o.upper = None
            o.upper_thread = None

    def _estimate_t_take(self, o):
        lp, fm = o.last_present, o.first_missing
        rule = self.cfg['take_rule']
        if rule == 'first_missing':
            return fm
        if rule == 'last_present':
            return lp
        if rule == 'mid':
            return (lp + fm) / 2
        if rule == 'soft':
            # v8.2: 가려진 동안 '빈 배경이 보이기 시작한' 프레임이 있으면 그 직전 프레임과의 가운데 = 들린 순간. 없으면 mid
            #       (가려진 채 물체 모양이 0.5초 넘게 다시 보였으면 그 마지막 시각을 '마지막으로 보인 시각'으로 — 들었다 다시 놓은 뒤 가져감)
            sv = getattr(o, 'soft_seen', None)
            if sv is not None and lp < sv < fm:
                lp = sv
            st_ = getattr(o, 'soft_t', None)
            if st_ is not None and lp < st_ <= fm - self.cfg.get('soft_lead', 0.5):   # 빈자리 확정 바로 앞(0.5초 안)은 사람이 비켜서는 중 → 증거로 안 씀
                return (max(lp, getattr(o, 'soft_prev', st_)) + st_) / 2
            sh = getattr(o, 'sharp_t', None)
            if self.cfg.get('sharp_rule', True) and sh is not None and fm - lp > self.cfg['take_gap'] and lp - 0.2 <= sh <= lp + 0.6:
                return sh + 0.1                     # v12: 오래 가려졌고 가려지는 순간 물체 모양이 뚝 떨어짐 = 덮으며 집음
            return (lp + fm) / 2
        if rule == 'early':
            # v8.2: 오래 가려졌다가 빈자리가 보이면 집은 순간은 가려지기 시작한 직후 (손이 덮고 → 들고 → 몸·가방이 그 자리를 계속 가림)
            return (lp + fm) / 2 if fm - lp <= self.cfg['take_gap'] else lp + self.cfg.get('take_fwd', 0.4)
        return (lp + fm) / 2 if fm - lp <= self.cfg['take_gap'] else fm - self.cfg['take_back']

    def _on_taken(self, o, t):
        sx = self.scene.sx
        late = []
        for p in self.scene.objs:
            if p is o or p.taken is not None or getattr(p, 't_created', -1e9) < o.last_present - 1.0:
                continue
            ok, info = self._same_object(o, p.template[p.mask], int(p.mask.sum()), p.x, p.y, p.w, p.h)
            self.ev(t, 'RELOC_CHECK', obj=o.id, cand=p.id, ok=ok, late=True, **info)
            if ok:
                late.append((info['color'], p))
        if late:
            p = min(late, key=lambda z: z[0])[1]
            self.scene.objs.remove(p)
            self.ev(t, 'MERGED_INTO', obj=o.id, cand=p.id)
            o.x, o.y, o.w, o.h, o.mask = p.x, p.y, p.w, p.h, p.mask
            o.template, o.ref = p.template, p.ref
            o.first_missing, o.last_present, o.status = None, t, 'present'
            o.t_created = t
            if getattr(self, '_lab', None) is not None:
                self._absorb_fragments(o, t, self._lab)
            self.ev(t, 'RELOCATED', obj=o.id, via='late', to=[int(v / sx) for v in o.box])
            return
        tt = self._estimate_t_take(o)
        best = self._find_taker(o)
        near = getattr(o, 'near_motion_t', None)
        if best is None and near is not None and near >= o.last_present - 1.0:
            # 사람은 검출되지 않았지만 사라지기 직전 큰 물체(사람)가 덮었다 → 검출 실패로 보고 반출로 처리(판정은 근거 부족 → UNKNOWN)
            self.ev(t, 'TAKEN_UNDETECTED_PERSON', obj=o.id, near_motion_t=round(near, 2))
        elif best is None:
            # 사라질 때 주변에 사람도 큰 변화도 없었다 = 사람이 가져간 것이 아님(그림자·조명 잔상·오검출) → 물체 목록에서 지운다
            self.scene.objs.remove(o)
            self.ev(t, 'VANISHED_NO_PERSON', obj=o.id, last_present=round(o.last_present, 2))
            if not any(x.confirmed for x in self.scene.objs):
                self.state = 'EMPTY'
            return
        o.taken = {'t_take': round(tt, 2), 't_confirm': round(t, 2), 'taker': best.id if best else None,
                   'last_present': round(o.last_present, 2), 'first_missing': round(o.first_missing, 2)}
        self.state = 'TAKEN'
        fw = self.faults + ([tuple(self._fault)] if self._fault else [])
        hit = [(a, b) for a, b in fw if a <= o.first_missing + 0.5 and b >= o.last_present - 0.5]
        if hit:
            o.taken['fault'] = [round(hit[0][0], 2), round(hit[0][1], 2)]   # 사라진 순간이 카메라 고장 구간과 겹침 → 판정 보류(UNKNOWN)
        if self.pending is None or self.pending is o:   # 먼저 사라진 물체의 판정을 나중 것이 덮어쓰지 않게 (v6.4)
            self.pending = o
        self.ev(t, 'TAKEN', obj=o.id, **o.taken)
        if self.cfg.get('reid') and best is not None:
            try:
                self._reid_embs(best, 'taker')                 # v10: 반출자 재식별 특징을 사라짐 확정 순간에 미리 (판정 때는 새로 생긴 크롭만)
            except Exception as e:  # noqa
                self.ev(t, 'REID_PRE_FAIL', error=repr(e)[:100])
        c = self.cfg
        if self.pending is o and c['mode'] in ('P', 'B3') and not o.taken.get('fault') and c.get('upper_at') in ('taken', 'missing'):
            up = getattr(o, 'upper', None)
            if up is not None and up.get('taker') == o.taken['taker']:
                self.ev(t, 'UPPER_KEPT', obj=o.id)              # 빈자리가 보인 순간 시작한 계산을 그대로 씀 (반출자 같음)
                th = getattr(o, 'upper_thread', None)
                if th is None or not th.is_alive():             # 확정 순간 경량 확률로 필요한 조각이 더 있으면 지금 보충 (있는 조각은 재사용)
                    up['ready_at'] = max(up['ready_at'], t)
                    try:
                        self._judge(o, t, prepare=True, up=up)
                    except Exception as e:  # noqa
                        up['error'] = repr(e)[:120]
            else:
                self._drop_upper(o, t, 'taker_changed')
                self._start_upper(o, t)
        elif o.taken.get('fault'):
            self._drop_upper(o, t, 'fault')

    # ---------------------------------------------------------------- S3 판정
    def _vlm_track(self, tr, n=2, latest=False):
        if self.vlm is None or not tr.crops:
            return []
        crops = sorted(tr.crops, key=lambda z: -z[1])[:n] if latest else tr.crops[:n]
        out = []
        for _, t, jpg in crops:
            img = self._for_vlm(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR))
            t0 = time.perf_counter()
            attrs, info = self.vlm.attributes(img)
            self.t_ms['vlm'] += (time.perf_counter() - t0) * 1e3
            self.vlm_calls += 1
            tr.vlm.append((t, attrs))
            out.append(attrs)
        return out

    def _judge(self, o, t, prepare=False, tk=None, up=None):
        """판정 계산 (v6.7: _decide에서 분리). prepare=True면 사라짐 확정(TAKEN) 순간에 미리 불러 상위 판정 조각(다수결·부위 체크·부위 질문)을
        o.upper에 계산해 두기만 한다 — 반출자가 화면을 나가는 동안 계산이 끝나므로 판정 순간에는 재사용만 (E2E 지연 ↓).
        판정 순간(prepare=False)에는 전체 샘플로 경량 확률을 다시 내고, 필요한 조각이 미리 있으면 쓰고 없으면 그때 계산한다."""
        from vlm import compare
        c = self.cfg
        tk = tk or o.taken
        up_ = up if prepare else getattr(o, 'upper', None)
        res = {'obj': o.id, 't_take': tk['t_take'], 'owner': o.owner, 'taker': tk['taker']}
        if tk.get('fault'):
            res.update(answer='UNKNOWN', route='camera_fault', fault=tk['fault'])
            return res
        owner, taker = self.tracker.get(o.owner) if o.owner else None, self.tracker.get(tk['taker']) if tk['taker'] else None
        if owner is None:
            owner = self._owner_fallback(getattr(o, 'box0', o.box / self.scene.sx), o.t_placed, o.t_placed + 2.0)
            if owner is not None and taker is not None and owner.id == taker.id:
                owner = None
            if owner is not None:
                o.owner = res['owner'] = owner.id
                self.ev(t, 'OWNER_FALLBACK', obj=o.id, owner=owner.id)
        if owner is not None and taker is not None and owner.id == taker.id:
            res['same_track'] = True           # 기록만. 판정은 아래 옷 비교로 (공지: 주인/타인 구분은 ID가 아니라 옷차림)
        # 검출이 끊겨 한 사람이 여러 트랙으로 쪼개진 경우: 같은 시간대(놓을 때 / 가져갈 때)에 있던 트랙 조각의 샘플을 합친다
        # (공지: 촬영 시 한 명씩만 등장 → 그 시간대의 사람은 한 사람)
        if owner is not None and taker is not None and owner.id != taker.id:
            owner = self._merged(owner, o.t_placed - 3.0, o.t_placed + 1.0, exclude=taker.id)
            taker = self._merged(taker, tk['last_present'] - 1.0, tk['first_missing'] + 1.5, exclude=owner.id)
            if len(owner.samples) < c['min_samples']:          # 주인 샘플이 모자라면 놓기 전 더 넓은 시간대 조각까지
                owner = self._merged(owner, o.t_placed - 8.0, o.t_placed + 2.0, exclude=taker.id)
        if c.get('probe'):
            self.probe_tracks = (owner, taker)
        if owner is None or taker is None or len(owner.samples) < c['min_samples'] or len(taker.samples) < c['min_samples']:
            res.update(answer='UNKNOWN', route='no_evidence',
                       n_owner=len(owner.samples) if owner else 0, n_taker=len(taker.samples) if taker else 0)
        else:
            score, comp = light_score(owner.samples, taker.samples, c['features'], self.light_model)
            if c.get('view_guard', True):
                # v8.2 시점 가드: 반출자가 주인보다 훨씬 가까이·넓게만 찍힘(카메라 바로 앞에서 등을 보임 등) → 상의·하의 칸이 몸의 다른 곳을 잡아
                # 칸별 색 비교가 틀어짐 → 그때만 칸 나누기 없는 몸 전체 색(팔레트) 포함률로 다시 봄 (보인 색이 서로의 옷 색 안에 있으면 '다름' 확신을 거둠)
                vo, vt = view_stats(owner.samples), view_stats(taker.samples)
                if vo and vt and (vt[0] / vo[0] > c.get('view_ratio', 1.35) or vt[1] / vo[1] > c.get('view_wratio', 1.5)):   # 반출자 쪽만 (주인은 놓을 때 숙이는 등 여러 자세 샘플이 있음)
                    ho, ht = palette_hist(owner.samples), palette_hist(taker.samples)
                    if ho is not None and ht is not None:
                        mc = min(palette_cover(ht, ho), palette_cover(ho, ht))
                        ps_, pd_ = c.get('pal_same', 0.90), c.get('pal_diff', 0.80)
                        pal = 0.15 + 0.80 * min(1.0, max(0.0, (ps_ - mc) / max(1e-6, ps_ - pd_)))
                        res['view'] = {'asp': [round(vo[0], 2), round(vt[0], 2)], 'wid': [round(vo[1], 2), round(vt[1], 2)], 'pal_cover': round(mc, 3), 'light_raw': round(score, 3)}
                        score = min(score, pal)
            if c.get('reid'):
                # v10 재식별: 색 분포(경량)와 다른 종류의 근거 — 옷 모양·배색·소지품을 함께 본 특징 거리. 시점 가드가 작동한 경우(반출자만 카메라 바로 앞)는
                # 크롭이 몸 일부라 재식별도 같은 이유로 틀어지므로 쓰지 않음
                rr = self._piece(up_, 'reid', lambda: self._reid_ratio(owner, taker), prepare)
                if rr and max(rr.get('self') or [0]) > c.get('reid_self_max', 0.95):
                    rr = dict(rr, skipped='self_high')      # v14: 같은 사람 크롭끼리 거의 똑같음(합성 장면) → 비율이 부풀어 결합하지 않음 (보드 v10 예전 r12_N1 오경보)
                    res['reid'] = rr
                    rr_use = None
                else:
                    rr_use = rr
                self._last_reid = rr_use if (rr_use and not res.get('view')) else None
                if rr_use and not res.get('view'):
                    f_ = self._fuse_params()
                    pl = min(1 - 1e-4, max(1e-4, score))
                    z = f_['a'] * math.log(pl / (1 - pl)) + f_['b'] * math.log(max(1e-3, rr['ratio'])) + f_['c']
                    res['reid'] = dict(rr, light_color=round(score, 3))
                    score = 1.0 / (1.0 + math.exp(-z))
                    if c.get('dark_reid'):
                        # v13: 두 사람 모두 거의 검정 옷(상의 밝기 중앙값 ≤ dark_L)이면 색 분포가 눌려 정보가 없음 → 재식별 비율이 dark_reid 이상이면 다른 옷차림
                        uo = float(np.median([s_['upper']['med'][0] for s_ in owner.samples]))
                        ut = float(np.median([s_['upper']['med'][0] for s_ in taker.samples]))
                        if max(uo, ut) <= c.get('dark_L', 20.0) and max(rr['self']) <= c.get('dark_self_max', 0.90):   # 같은 사람 크롭끼리 거의 똑같으면(합성 장면) 비율이 부풀어 쓰지 않음
                            res['reid']['dark'] = [round(uo), round(ut)]
                            if rr['ratio'] >= c['dark_reid']:
                                score = max(score, c['hi'])
                elif rr_use:
                    res['reid'] = dict(rr, skipped='view_guard')
            res.update(light=round(score, 3), comp=comp,
                       owner_light=light_attrs(owner.samples), taker_light=light_attrs(taker.samples))
            fused = bool(res.get('reid')) and not res['reid'].get('skipped')
            # v14: 가운데 = 재식별과 결합한 확률이면 (lo+hi)/2 = 0.55 · 색 경량만이면(재식별 없음 · 시점 가드 · 합성 장면) 예전 기준 (lo_color+hi)/2 = 0.45
            #      (0.55는 v8.2에서 색 경량만으로 생긴 주인 복귀 오경보 c019 · c037 때문에 올린 값 — 그 클립들은 이제 재식별 결합이 처리. 보드 v14: 합성 r08_T4 색 0.468 놓침)
            mid = (c['lo'] + c['hi']) / 2 if (fused or c.get('lo_color') is None) else (c['lo_color'] + c['hi']) / 2
            disagree = c['features'] == 'v3' and (comp['upper'] >= mid) != (comp['lower'] >= mid)
            mode = c['mode']
            thin = min(len(owner.samples), len(taker.samples)) < c['confident_samples']   # 샘플이 적으면 경량 확률만 믿고 즉시 끝내지 않음
            res.update(n_owner=len(owner.samples), n_taker=len(taker.samples))
            if mode == 'B1':
                res.update(answer='THEFT' if score >= mid else 'OWNER', route='fast')
            elif mode == 'P' and score >= c['hi'] and not thin and not self._reid_same():
                res.update(answer='THEFT', route='fast')
            elif mode == 'P' and score <= c['lo'] and not disagree and not thin:
                # 색 등 경량 특징은 '다름'은 확신할 수 있어도 '같은 사람'은 확신할 수 없다 (같은 옷 계열 hard case)
                # → OWNER 쪽은 아래 상위 판정(부위 체크: 관절 소매 · VLM 머플러)으로 확인 (도난 놓침이 더 큰 감점)
                res.update(answer='OWNER', route='light_owner')
            if c.get('judge') == 'card' and mode in ('P', 'B3') and res.get('route') != 'fast':
                res.pop('answer', None); res.pop('route', None)        # P의 'OWNER 쪽'도 카드가 결정 (경량은 '다름'만 확신할 수 있음)
                self._card_o = o
                res.update(self._card_judge(owner, taker, score, mid, tk, up_, prepare))
            elif res.get('route') in ('fast', 'light_owner'):
                pass
            elif c.get('judge') == 'vote' and mode != 'B2':
                v, why = self._vote_judge(owner, taker, score, mid, up_, prepare)   # VLM·임베딩 표는 미리 계산한 것 재사용, 경량 표는 지금 확률로   # 상위 판정 = 경량 기울기 · VLM · 임베딩 다수결
                if v is None:
                    fb = c['vlm_fail']
                    if fb == 'unknown' or (fb == 'auto' and 0.4 < score < 0.6):
                        res.update(answer='UNKNOWN', route='vote_failsafe', vlm=why)
                    else:
                        res.update(answer='THEFT' if score >= mid else 'OWNER', route='vote_fallback', vlm=why)
                else:
                    res.update(answer=v, route='vote', vlm=why)
            elif c.get('judge') == 'emb' and mode != 'B2':
                v, why = self._emb_judge(owner, taker, score)     # 상위 판정 = CNN 임베딩 (VLM 서버 불필요)
                if v is None:
                    fb = c['vlm_fail']
                    if fb == 'unknown' or (fb == 'auto' and 0.4 < score < 0.6):
                        res.update(answer='UNKNOWN', route='emb_failsafe', vlm=why)
                    else:
                        res.update(answer='THEFT' if score >= mid else 'OWNER', route='emb_fallback', vlm=why)
                else:
                    res.update(answer=v, route='emb', vlm=why)
            elif self.vlm is None:                                # VLM 서버를 못 켬 → 실패 처리 정책 (Week 14: fallback / fail-safe)
                fb = c['vlm_fail']
                if fb == 'unknown' or (fb == 'auto' and 0.4 < score < 0.6):
                    res.update(answer='UNKNOWN', route='vlm_unavailable')
                else:
                    res.update(answer='THEFT' if score >= mid else 'OWNER', route='vlm_unavailable_fallback')
            elif mode == 'B2' or c['vlm_mode'] == 'attr':
                ov = [a for _, a in owner.vlm] if mode == 'B2' else [a for _, a in owner.vlm][:c['vlm_views']]
                ov = ov or self._vlm_track(owner, c['vlm_views'])
                tv = ([a for _, a in taker.vlm] if mode == 'B2' else []) or self._vlm_track(taker, c['vlm_views'])
                v, why = compare(ov, tv)
                if v == 'UNKNOWN' and c['unknown_fallback'] == 'light':
                    v = 'THEFT' if score >= mid else 'OWNER'
                    why['fallback'] = 'light'
                res.update(answer=v, route='vlm', vlm=why, owner_attrs=ov, taker_attrs=tv)
            else:
                v, why = self._vlm_calib(owner, taker, score) if c['vlm_mode'] == 'calib' else self._vlm_pair(owner, taker)
                if c['vlm_mode'] == 'both':
                    res.update(owner_attrs=self._vlm_track(owner, 1), taker_attrs=self._vlm_track(taker, 1))
                if v is None:                   # timeout · 형식 오류 · 좌우 불일치 → fallback / fail-safe (Week 14 실패 처리)
                    fb = c['vlm_fail']
                    if fb == 'unknown' or (fb == 'auto' and 0.4 < score < 0.6):
                        res.update(answer='UNKNOWN', route='vlm_failsafe', vlm=why)
                    else:
                        res.update(answer='THEFT' if score >= mid else 'OWNER', route='vlm_fallback', vlm=why)
                else:
                    res.update(answer=v, route='vlm', vlm=why)
        # 부위 체크 = 상위 판정의 일부 (v6.6): B1(경량만)·B2에서는 부르지 않음.
        #   P: 경량이 THEFT를 확신하지 못한 경우(OWNER 쪽·애매) / B3: 반출 때 항상
        up_mode = c['mode'] == 'B3' or (c['mode'] == 'P' and res.get('answer') != 'THEFT')
        if c.get('judge') != 'card' and c.get('parts_check') and up_mode and owner is not None and taker is not None and res.get('route') != 'no_evidence':
            pc = dict(self._piece(up_, 'parts', lambda: self._parts_check(owner, taker), prepare))
            res['parts'] = pc
            if c.get('attr_vlm') and self.vlm is not None and (c['mode'] == 'B3' or (not pc.get('sleeve_differ') and res.get('answer') != 'THEFT'
                                                                                and (c.get('attr_in_vote') or res.get('route') != 'vote'))):
                crops_ = pc.pop('_crops', [])
                pc['attr'] = self._piece(up_, 'attr', lambda: self._attr_check(crops_, c['attr_vlm']), prepare)
            pc.pop('_crops', None)
            hit = pc.get('sleeve_differ') or any(v.get('differ') for v in (pc.get('attr') or {}).values())
            if hit and res.get('answer') != 'THEFT':
                res['before_parts'] = {'answer': res.get('answer'), 'route': res.get('route')}
                res.update(answer='THEFT', route='parts')
            elif res.get('route') == 'light_owner':
                res['route'] = 'upper_owner'              # 상위 판정(부위 체크)까지 했는데 차이 없음 → OWNER
        return res

    # ---------------------------------------------------------------- v6.7 판정 시점 · 미리 계산 · E2E 기록
    def _check_trigger(self, t):
        """판정 대기 중인 물체: 반출자가 화면을 나갔거나(decide_on='exit'/'leave') 물건 자리를 떠났으면('leave') 판정.
        상위 판정을 별도 스레드에서 미리 계산 중이면(upper_async) 끝날 때까지 다음 프레임에서 다시 확인한다 (메인 루프는 멈추지 않음)."""
        c = self.cfg
        o = self.pending
        tk = o.taken
        if tk.get('t_trigger') is None:
            tr = self.tracker.get(tk['taker']) if tk.get('taker') else None
            why = None
            if tr is None or not tr.alive:
                why = 'exit'
            elif c.get('decide_max') is not None and t - tk['t_take'] >= c['decide_max']:
                why = 'deadline'                       # v9: 반출자가 화면에 오래 머물러도 사라진 시각 + decide_max 에 판정 (판정 지연 P95 < 5 s 구조 보장)
            elif c.get('decide_on') == 'leave':
                if box_dist(tr.box * self.scene.sx, o.box) > c['owner_away_ratio'] * o.diag:
                    tk.setdefault('_far_since', t)
                    if t - tk['_far_since'] >= c['leave_hold']:
                        why = 'leave'
                else:
                    tk.pop('_far_since', None)
            if why is None:
                return
            tk['t_trigger'], tk['trigger'] = round(t, 2), why
            self.ev(t, 'TRIGGER', obj=o.id, why=why)
        if c.get('reloc_hold') and t - tk['t_trigger'] < c['reloc_hold'] and tk.get('trigger') != 'deadline':
            cand, info = self._reloc_candidate(o)
            if cand:                                   # 반출자가 물건을 화면 안 다른 곳에 내려놓았을 수 있음 → 옮김 확인까지 기다림 (오경보 후 정정 방지)
                if not tk.get('_hold'):
                    tk['_hold'] = round(t, 2)
                    self.ev(t, 'RELOC_HOLD', obj=o.id, **info)
                return
        th = getattr(o, 'upper_thread', None)
        if th is not None and th.is_alive():
            return
        self._decide(o, t)

    def _reloc_candidate(self, o):
        """옮김 후보: 사람 박스 밖에서 기준 화면과 달라진 채 멈춰 있는(아직 물체로 확정 전) 영역 중 사라진 물체와 색이 같고 크기가 일부 이상인 것.
        새 자리의 물건은 처음에 일부 조각만 잡히기도 하므로(c042) 판정 '보류'에는 크기 조건을 느슨하게(물체 면적의 20 % 이상) 쓴다."""
        sc = self.scene
        lab = getattr(self, '_lab', None)
        if lab is None:
            return False, None
        m = (sc.counter >= 2).astype(np.uint8)
        pm = getattr(self, '_pmask', None)
        if pm is not None:
            m[pm] = 0
        for p in sc.objs:
            if p is not o and p.taken is None and p.confirmed:
                m[p.y:p.y + p.h, p.x:p.x + p.w][p.mask] = 0
        a0 = max(1, int(o.mask.sum()))
        lim = self.cfg['reloc_color']
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            x, y, w, h, a = [int(v) for v in stats[i]]
            if not (0.2 * a0 <= a <= 2.5 * a0):
                continue
            ok, info = self._same_object(o, lab[y:y + h, x:x + w][lbl[y:y + h, x:x + w] == i], a, x, y, w, h)
            if info['color'] <= lim:
                return True, dict(info, src='region')
        for p in sc.objs:
            if p is o or p.confirmed or p.taken is not None:
                continue
            a = int(p.mask.sum())
            ok, info = self._same_object(o, p.template[p.mask], a, p.x, p.y, p.w, p.h)
            if info['color'] <= lim and 0.2 * a0 <= a <= 2.5 * a0:
                return True, dict(info, src='candidate')
        return False, None

    def _start_upper(self, o, t, tk=None):
        """상위 판정 미리 시작 (upper_at='taken': 사라짐 확정 순간 / 'missing': 빈자리가 처음 보인 순간, tk = 임시 반출 정보)"""
        tk = tk or o.taken
        up = {'t0': round(t, 2), 'dur': 0.0, 'pieces': {}, 'hits': [], 'taker': tk['taker'], 'ready_at': t}
        o.upper = up
        if self.cfg.get('upper_async'):
            import threading

            def work():
                try:
                    self._judge(o, t, prepare=True, tk=tk, up=up)
                except Exception as e:  # noqa — 미리 계산 실패는 판정 때 다시 계산
                    up['error'] = repr(e)[:120]
            o.upper_thread = threading.Thread(target=work, daemon=True)
            o.upper_thread.start()
        else:
            try:
                self._judge(o, t, prepare=True, tk=tk, up=up)
            except Exception as e:  # noqa
                up['error'] = repr(e)[:120]
            self.ev(t, 'UPPER_PREPARED', obj=o.id, pieces=list(up['pieces']), dur=round(up['dur'], 2))

    def _vnow(self, up, prepare):
        """마감 확인용 '지금 영상 시각': 실시간이면 벽시계, 아니면 계산을 한 줄로 차례로 한다고 보고 누적"""
        if self.wall0 is not None:
            return time.perf_counter() - self.wall0
        t0 = getattr(self, '_piece_t0', None)
        extra = (time.perf_counter() - t0) if t0 else 0.0
        if prepare and up is not None:
            return up['ready_at'] + extra
        return self.t_now + getattr(self, '_now_s', 0.0) + extra

    def _card_judge(self, owner, taker, score, mid, tk, up, prepare):
        """v8 상위 판정 = 옷차림 상태 카드. 칸마다 주인과 '같음/다름'만 본다 (시점·조명이 바뀌어도 상태는 그대로 → 주인 복귀(N1)를 건드리지 않음).
          ① 소매(관절, CPU): 한 사람 팔뚝 덮임(≤ sleeve_covered) · 다른 사람 맨살(≥ sleeve_bare)
          ② VLM 칸(card_vlm, 기본 머플러만 · 비교용으로 가방 · card_vlm_sleeve면 관절로 못 볼 때 VLM 소매): 주인 대비 P(yes) 차이 ≥ attr_delta_q, 큰 쪽 ≥ attr_min_max
          칸 하나라도 확실히 다름 → THEFT / 모두 같거나 모름 → 경량 확률(≥ mid)로 결정
          P: 다른 칸이 나오면 바로 멈추고, E2E 마감(t_take + e2e_budget)까지 묻는다. 경량 ≥ 0.45면 VLM 칸은 결론을 바꿀 수 없어 묻지 않음 · B3: 마감 없이 모든 칸"""
        c = self.cfg
        mode = c['mode']
        budget = c.get('e2e_budget') if mode == 'P' else None
        deadline = (tk['t_take'] + budget) if budget else None

        def left():
            return 1e9 if deadline is None else deadline - self._vnow(up, prepare)
        # 경량 ≥ mid(0.45)면 카드가 무엇을 말해도 THEFT (다른 칸 → THEFT, 모두 같음 → 경량 ≥ 0.45 → THEFT) → P는 VLM 칸을 묻지 않는다.
        # 미리 계산(prepare)은 사라짐 확정 전 일부 샘플의 확률이라 판정 때 0.45 아래로 내려갈 수 있어 여유 card_pre_margin을 둔다. B3는 항상 묻는다(정의).
        moot = mode == 'P' and score >= mid + (c.get('card_pre_margin', 0.10) if prepare else 0.0)
        slots, detail = {}, {}
        pc = dict(self._piece(up, 'parts', lambda: self._parts_check(owner, taker), prepare))
        crops = pc.pop('_crops', [])
        slots['sleeve'] = 'differ' if pc.get('sleeve_differ') else ('same' if pc.get('sleeve_med') else 'unknown')
        detail['sleeve'] = {k: pc.get(k) for k in ('sleeve_med', 'sleeve_owner', 'sleeve_taker', 'error') if pc.get(k) is not None}
        if c.get('bag_det'):
            bd = self._piece(up, 'bagdet', lambda: self._bag_check(owner, taker, getattr(self, '_card_o', None), tk), prepare)
            slots['bagdet'] = 'differ' if bd.get('differ') else ('same' if 'med' in bd else 'unknown')
            detail['bagdet'] = {k: v for k, v in bd.items() if k in ('bag_owner', 'bag_taker', 'n', 'med', 'error')}
        if c.get('detail_check'):
            dc = self._piece(up, 'detail', lambda: self._detail_check(owner, taker, getattr(self, '_card_o', None), tk), prepare)
            # 부위 상태 칸은 재식별이 '확실히 같은 사람'(비율 ≤ detail_veto)이면 다름으로 세지 않음 — 열린 겉옷 · 몸 돌림으로 띠 · 팔뚝 색이 바뀌는 주인 복귀
            rr = getattr(self, '_last_reid', None)
            veto = bool(rr and c.get('detail_veto') and rr.get('ratio', 9) <= c['detail_veto'])
            bveto = bool(rr and c.get('band_veto') and rr.get('ratio', 9) < c['band_veto'])
            for k, flag, have in (('armcolor', 'differ_arm', 'arm_de'), ('band', 'differ_band', 'bandc_o'), ('topband', 'differ_top', 'top_o')):
                vk = veto or (k == 'band' and bveto)
                slots[k] = ('same_veto' if vk else 'differ') if dc.get(flag) else ('same' if have in dc else 'unknown')
            detail['detail'] = dict(dc, veto=veto, band_veto=bveto)
        stop = mode == 'P' and any(slots.get(k) == 'differ' for k in ('sleeve', 'bagdet', 'armcolor', 'band', 'topband'))
        qs = _as_list(c.get('card_vlm'))
        if slots['sleeve'] == 'unknown' and c.get('card_vlm_sleeve') and 'sleeve' not in qs:
            qs.insert(1 if qs else 0, 'sleeve')
        for q in qs:
            if stop:
                break
            if moot:
                slots[q] = 'moot'                          # 결론을 바꿀 수 없는 질문은 버림 (VLM 호출 0)
                continue
            if self.vlm is None:
                slots[q] = 'no_vlm'
                continue
            need = self._attr_need(self._slot_crops(q, owner, taker, getattr(self, '_card_o', None), tk, crops), q) * getattr(Pipeline, '_call_s', 0.95)
            if need > 0 and left() < need:
                slots[q] = 'deadline'                      # 마감 안에 결론 낼 만큼 물을 수 없음 → 묻지 않음 (부분 답은 쓸모없음)
                continue
            self._deadline_left = left if deadline is not None else None
            cq = self._slot_crops(q, owner, taker, getattr(self, '_card_o', None), tk, crops)
            try:
                r = self._piece(up, 'attr_' + q, lambda q=q, cq=cq: self._attr_check(cq, (q,))[q], prepare)
            finally:
                self._deadline_left = None
            detail[q] = {k: v for k, v in r.items() if k in ('med', 'differ', 'early', 'error', 'asked', 'how')}
            slots[q] = 'differ' if r.get('differ') else ('same' if 'med' in r else ('deadline' if r.get('early') == 'deadline' else 'unknown'))
            if mode == 'P' and slots[q] == 'differ':
                stop = True
            if r.get('error'):                         # VLM 시간 초과·서버 오류 → 남은 VLM 칸은 묻지 않음 (무제한 재시도 금지)
                for q2 in qs[qs.index(q) + 1:]:
                    slots.setdefault(q2, 'vlm_fail')
                break
        differ = [k for k, v in slots.items() if v == 'differ']
        out = {'card': {'slots': slots, 'differ': differ, 'detail': detail}}
        if differ:
            out.update(answer='THEFT', route='card')
        else:
            failed = any(v in ('no_vlm', 'vlm_fail') or (v == 'unknown' and (detail.get(k) or {}).get('error')) for k, v in slots.items())
            fb = c['vlm_fail']
            if failed and (fb == 'unknown' or (fb == 'auto' and 0.4 < score < 0.6)):
                out.update(answer='UNKNOWN', route='card_failsafe')     # VLM 칸을 못 봤고 경량도 애매 → 보류 (fail-safe)
            elif score >= mid and self._reid_same():
                out.update(answer='OWNER', route='card_same_reid')    # v11: 카드 칸이 모두 같고 재식별도 '같은 사람'(비율 ≤ reid_same)이면 색 경량이 다르다고 해도 주인
            else:
                out.update(answer='THEFT' if score >= mid else 'OWNER', route='card_same')
        return out

    def _detail_check(self, owner, taker, o, tk):
        """v12 부위 상태 칸 2개 (CPU, 관절 · 장면 화이트밸런스 보정 · 빈손 구간 크롭):
          ① 팔뚝 색(armcolor): 팔뚝이 덮여 있을 때(맨살 < 0.3) 덮은 천의 색 중앙값 — 소매 안쪽·손목 밴드·다른 겉옷 소매 색
          ② 어깨띠(band): 어깨 · 목 띠에서 몸통(아래쪽) 색과 크게 다른 픽셀 비율 — 머플러 · 숄 · 가방끈 · 흰 깃 · 어깨 배색
        주인 = 물건을 놓은 뒤 · 반출자 = 집기 전 크롭 (없으면 전체). 값은 항상 기록, '다름'은 기준을 넘을 때만"""
        import parts
        c = self.cfg
        if not self._get_pose() or owner is None or taker is None:
            return {'error': 'pose_unavailable'}
        g = self._wb_gains()
        nv = int(c.get('detail_views') or 4)

        def crops_of(tr, role):
            if o is not None and role == 'owner':
                w = self._window_crops(tr, role, o.t_placed + 0.3, o.t_placed + 60.0, nv)
            elif tk and tk.get('last_present') is not None:
                w = self._window_crops(tr, role, tk['last_present'] - 10.0, tk['last_present'] - 0.2, nv)
            else:
                w = []
            return w if len(w) >= 2 else self._window_crops(tr, role, -1e9, 1e9, nv)

        def feats(tr, role):
            arms, bands = [], []
            for _, img, kp in crops_of(tr, role):
                if kp is None:
                    continue
                img_s = np.clip(img.astype(np.float32) * g[None, None, :], 0, 255).astype(np.uint8)
                lab = cv2.cvtColor(img_s, cv2.COLOR_BGR2LAB).astype(np.float32)
                skin = parts._skin(img_s)
                ms = parts.part_masks(img, kp)
                for side in ('l', 'r'):
                    e, w = parts.K[f'{side}elb'], parts.K[f'{side}wri']
                    if kp[e, 2] < 0.35 or kp[w, 2] < 0.35:
                        continue
                    pe, pw = kp[e, :2], kp[w, :2]
                    L2 = float(np.linalg.norm(pw - pe))
                    m = parts._seg_mask(img.shape, pe + 0.5 * (pw - pe), pw, max(5, 0.45 * L2)) > 0   # 손목 쪽 절반 (소매 끝 · 안쪽 · 손목 밴드)
                    if m.sum() < 30:
                        continue
                    if skin[m].mean() < 0.4:
                        px = lab[m & ~skin]
                        if len(px) >= 20:
                            arms.append(np.median(px, 0))
                band = (ms.get('shoulders') if ms.get('shoulders') is not None else None)
                if band is not None and ms.get('neck') is not None:
                    band = band | ms['neck']
                tor = ms.get('torso')
                if band is not None and tor is not None and kp[5, 2] > 0.35 and kp[6, 2] > 0.35:
                    sw = abs(kp[5, 0] - kp[6, 0]); y0 = (kp[5, 1] + kp[6, 1]) / 2
                    rows = np.arange(img.shape[0])[:, None]
                    tl = tor & (rows > y0 + 0.35 * sw)
                    if tl.sum() >= 60 and band.sum() >= 60:
                        ref = np.median(lab[tl], 0)
                        d = lab[band] - ref
                        de = np.sqrt(0.5 * d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
                        dm = np.median(lab[band], 0) - ref
                        bands.append((float((de > c.get('band_de', 18.0)).mean()), float(np.sqrt(0.5 * dm[0] ** 2 + dm[1] ** 2 + dm[2] ** 2))))
            return arms, bands

        def topband(tr, role):
            # v12: 머리가 화면 위로 잘린 사람(박스 위 끝 = 화면 위 끝)은 관절(어깨)이 안 잡힘 → 박스 맨 위 띠(가슴·어깨·깃) vs 그 아래 몸통 색
            vals = []
            for sc, tt, jpg in sorted(list(getattr(tr, 'pool', {}).values()) + list(tr.crops), key=lambda z: -z[0])[:12]:
                b = tr.box_at(tt)
                if b[1] > 0.025 * self.scene.H:
                    continue
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                img = np.clip(img.astype(np.float32) * g[None, None, :], 0, 255).astype(np.uint8)
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
                H_, W_ = lab.shape[:2]
                xa, xb = int(0.2 * W_), int(0.8 * W_)
                top = lab[0:int(0.22 * H_), xa:xb].reshape(-1, 3)
                mid = lab[int(0.30 * H_):int(0.52 * H_), xa:xb].reshape(-1, 3)
                if len(top) < 50 or len(mid) < 50:
                    continue
                ref = np.median(mid, 0)
                d = top - ref
                de = np.sqrt(0.5 * d[:, 0] ** 2 + d[:, 1] ** 2 + d[:, 2] ** 2)
                vals.append(float((de > c.get('band_de', 18.0) + 7).mean()))
                if len(vals) >= nv:
                    break
            return vals

        ao, bo = feats(owner, 'owner')
        at, bt = feats(taker, 'taker')
        to_, tt_ = topband(owner, 'owner'), topband(taker, 'taker')
        if len(to_) >= 2 and len(tt_) >= 2:
            fo, ft = float(np.median(to_)), float(np.median(tt_))
            out_tb = {'top_o': round(fo, 2), 'top_t': round(ft, 2)}
        else:
            out_tb = {}
        out = {'n_arm': [len(ao), len(at)], 'n_band': [len(bo), len(bt)]}
        if len(ao) >= 2 and len(at) >= 2:
            mo, mt = np.median(ao, 0), np.median(at, 0)
            d = mo - mt
            de = float(np.sqrt(0.5 * d[0] ** 2 + d[1] ** 2 + d[2] ** 2))
            out.update(arm_o=[round(float(x)) for x in mo], arm_t=[round(float(x)) for x in mt], arm_de=round(de, 1),
                       differ_arm=bool(de >= c.get('armcolor_de', 30.0)))
        if len(bo) >= 2 and len(bt) >= 2:
            fo, ft = float(np.median([b[0] for b in bo])), float(np.median([b[0] for b in bt]))
            co, ct = float(np.median([b[1] for b in bo])), float(np.median([b[1] for b in bt]))
            # 어깨띠 '상태': 한 사람은 어깨·목 띠가 몸통과 같은 색(대비 ≤ band_same) · 다른 사람은 뚜렷이 다른 색(≥ band_diff) = 머플러 · 숄 · 큰 깃
            out.update(band_o=round(fo, 2), band_t=round(ft, 2), bandc_o=round(co, 1), bandc_t=round(ct, 1),
                       differ_band=bool(min(co, ct) <= c.get('band_same', 5.0) and max(co, ct) >= c.get('band_diff', 12.0)))
        if out_tb:
            out.update(out_tb)
            fo, ft = out_tb['top_o'], out_tb['top_t']
            out['differ_top'] = bool(abs(fo - ft) >= c.get('top_delta', 0.25) and max(fo, ft) >= c.get('top_min_max', 0.3))
        return out

    def _bag_flags(self, tracks, t):
        """v11: 사람마다 이 프레임에 가방(배낭·핸드백·여행가방 상자)이 몸에 붙어 있나 — 가방 상자의 60 % 이상이 사람 상자 안이고,
        감시 중인 물건 자리와는 겹치지 않을 때 (가방 자체를 놓고 가져가는 경우 그 물건을 '소지품'으로 세지 않게)"""
        bags = getattr(self, 'last_bags', None)
        sx = self.scene.sx
        objs = [o.box / sx for o in self.scene.objs if o.confirmed and o.taken is None]
        for tr in tracks:
            if tr.t_last != t:
                continue
            x1, y1, x2, y2 = tr.box
            flag = False
            if bags is not None and len(bags):
                for b in bags:
                    ia = max(0.0, min(x2, b[2]) - max(x1, b[0])) * max(0.0, min(y2, b[3]) - max(y1, b[1]))
                    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
                    if ia / ab >= 0.6 and all(iou(b, ob) < 0.3 for ob in objs):
                        flag = True
                        break
            tr.bag_hist = getattr(tr, 'bag_hist', [])
            tr.bag_hist.append((t, flag))

    def _bag_check(self, owner, taker, o, tk):
        """v11 소지품 칸 (CPU, YOLO 가방 상자): 주인 = 물건을 놓은 뒤 · 반출자 = 집기 전 구간에서 가방이 붙어 있던 프레임 비율.
        한쪽 ≥ bagdet_on · 다른 쪽 ≤ bagdet_off 이면 '다름' (프레임이 bagdet_min_n 보다 적으면 모름)"""
        c = self.cfg
        def frac(tr, t0, t1):
            h = [f for tt, f in getattr(tr, 'bag_hist', []) if t0 <= tt <= t1]
            return (float(np.mean(h)) if h else None), len(h)
        if owner is None or taker is None or o is None:
            return {'error': 'no_track'}
        fo, no = frac(owner, o.t_placed + 0.3, o.t_placed + 60.0)
        if no < c.get('bagdet_min_n', 5):
            fo, no = frac(owner, -1e9, 1e9)
        lp = (tk or {}).get('last_present', 1e9)
        ft, nt = frac(taker, lp - 10.0, lp - 0.2)
        if nt < c.get('bagdet_min_n', 5):
            ft, nt = frac(taker, -1e9, 1e9)
        out = {'bag_owner': None if fo is None else round(fo, 2), 'bag_taker': None if ft is None else round(ft, 2), 'n': [no, nt]}
        if fo is None or ft is None or min(no, nt) < c.get('bagdet_min_n', 5):
            return out
        out['differ'] = bool(max(fo, ft) >= c.get('bagdet_on', 0.5) and min(fo, ft) <= c.get('bagdet_off', 0.1))
        out['med'] = [round(fo, 2), round(ft, 2)]
        return out

    def _reid_same(self):
        rr = getattr(self, '_last_reid', None)
        return bool(rr and self.cfg.get('reid_same') and rr.get('ratio', 9) <= self.cfg['reid_same'])

    def _fuse_params(self):
        f_ = getattr(self, '_fuse', None)
        if f_ is None:
            f_ = dict(self.cfg.get('reid_fuse') or {'a': 1.0, 'b': 0.0, 'c': 0.0})
            p = self.cfg.get('reid_fuse_path')
            if p:
                import os
                p = p if os.path.isabs(p) else os.path.join(os.path.dirname(os.path.abspath(__file__)), p)
                try:
                    with open(p) as fh:
                        f_.update({k: float(v) for k, v in json.load(fh).items() if k in ('a', 'b', 'c')})
                except Exception:  # noqa — 파일이 없으면 설정값
                    pass
            self._fuse = f_
        return f_

    def _get_reid(self):
        r = getattr(Pipeline, '_reid_shared', None)
        if r is None:
            try:
                from reid import ReID
                r = ReID(self.cfg.get('reid_backend', 'auto'))
            except Exception as e:  # noqa — 모델이 없으면 재식별 없이 (색 경량만)
                r = False
                self.ev(self.t_now, 'REID_UNAVAILABLE', error=repr(e)[:160])
            Pipeline._reid_shared = r
        return r

    def _reid_embs(self, tr, role):
        R = self._get_reid()
        if not R or tr is None:
            return None
        import parts
        memo = self.__dict__.setdefault('_reid_memo', {})
        out = []
        for _, img, kp in self._window_crops(tr, role, -1e9, 1e9, int(self.cfg.get('reid_views') or 6)):
            key = self._crop_key(img)
            if key not in memo:
                im = parts.blur_face(img, kp) if kp is not None else img
                with _DNN_LOCK:
                    memo[key] = R(im)
            out.append(memo[key])
        return np.stack(out) if out else None

    def _reid_ratio(self, owner, taker):
        """v10: 재식별 거리 비율 = (1 − 주인×반출자 평균 코사인) ÷ (1 − 각자 크롭끼리 평균 코사인). 같은 사람 ≈ 1, 다른 옷차림 > 1.1"""
        t0 = time.perf_counter()
        Eo, Et = self._reid_embs(owner, 'owner'), self._reid_embs(taker, 'taker')
        mv = int(self.cfg.get('reid_min_views') or 2)
        if Eo is None or Et is None or len(Eo) < mv or len(Et) < mv:
            return None
        C = Eo @ Et.T
        so = float((Eo @ Eo.T)[~np.eye(len(Eo), dtype=bool)].mean())
        st = float((Et @ Et.T)[~np.eye(len(Et), dtype=bool)].mean())
        cm = float(C.mean())
        ms = (time.perf_counter() - t0) * 1e3
        self.t_ms['reid'] = self.t_ms.get('reid', 0.0) + ms
        return {'ratio': round((1 - cm) / max(1e-3, 1 - (so + st) / 2), 3), 'cross': round(cm, 3), 'self': [round(so, 3), round(st, 3)],
                'n': [len(Eo), len(Et)], 'ms': round(ms, 1), 'backend': getattr(self._get_reid(), 'backend_name', None)}

    def _window_crops(self, tr, role, t0, t1, k):
        """v8.2 트랙 크롭 중 영상 시각 [t0, t1] 안의 좋은 것 k장 (0.5초 이상 떨어진 것) → [(role, img, kp)]"""
        cand = sorted(list(getattr(tr, 'pool', {}).values()) + list(tr.crops), key=lambda z: -z[0])
        pick = []
        for sc, tt, jpg in cand:
            if t0 <= tt <= t1 and all(abs(tt - p[1]) >= 0.5 for p in pick):
                pick.append((sc, tt, jpg))
            if len(pick) >= k:
                break
        out = []
        for _, tt, jpg in sorted(pick, key=lambda z: z[1]):
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            out.append((role, img, self._kp(img) if self._get_pose() else None))
        return out

    def _slot_crops(self, q, owner, taker, o, tk, crops, only=None):
        """v8.2 칸별 크롭: attr_window_for 칸(기본 가방)은 '빈손' 구간끼리 비교 — 주인은 물건을 놓은 뒤, 반출자는 집기 전.
        (가방 자체를 놓고 가져가는 N1에서 들고 올 때·들고 갈 때 크롭의 가방이 '다름'으로 잡히지 않게. 그 구간 크롭이 없으면 전체)"""
        c = self.cfg
        if q in (c.get('attr_view_match') or ()):
            return self._view_matched(crops, only)
        if q not in (c.get('attr_window_for') or ()) or o is None:
            return crops
        nv = int(c.get('attr_views') or 4)
        out = []
        for role, tr in (('owner', owner), ('taker', taker)):
            if only and role != only:
                continue
            if tr is None:
                continue
            if role == 'owner':
                w = self._window_crops(tr, role, o.t_placed + c.get('win_after_place', 0.3), o.t_placed + 60.0, nv)
            else:
                lp = (tk or {}).get('last_present')
                w = self._window_crops(tr, role, lp - 10.0, lp - c.get('win_before_take', 0.2), nv) if lp is not None else []
            out += w if w else [x for x in crops if x[0] == role]
        return out

    def _view_matched(self, crops, only=None):
        """v8.2 무늬 칸: 주인·반출자 크롭을 같은 방향(앞·뒤·옆, 관절로 판단)끼리만 비교 — 앞의 로고·안쪽 옷이 뒷모습엔 안 보이는 것을 '다름'으로 보지 않게.
        같은 방향 크롭이 없으면 [] (그 칸은 묻지 않음 = 모름)"""
        import parts
        def vw(x):
            return parts.view_of(x[2]) if x[2] is not None else None
        O = [x for x in crops if x[0] == 'owner']
        T = [x for x in crops if x[0] == 'taker']
        co = {}
        for x in O:
            v = vw(x)
            if v:
                co[v] = co.get(v, 0) + 1
        if only == 'owner':
            if not co:
                return O
            best = max(co, key=lambda v: co[v])
            return [x for x in O if vw(x) == best]
        ct = {}
        for x in T:
            v = vw(x)
            if v:
                ct[v] = ct.get(v, 0) + 1
        both = [v for v in co if v in ct]
        if not both:
            return []
        best = max(both, key=lambda v: (min(co[v], ct[v]), co[v]))
        return [x for x in O if vw(x) == best] + [x for x in T if vw(x) == best]

    def _attr_need(self, crops, q):
        """이 칸의 결론에 필요한 최소 VLM 호출 수 (미리 물어 둔 답은 뺌): 이어 붙이기 = 사람당 1회, 크롭별 = 사람당 2회(번갈아 묻다 멈춤)"""
        c = self.cfg
        nv = int(c.get('attr_views') or 4)
        col = int(c.get('attr_collage') or 0) if q in (c.get('attr_collage_for') or ()) else 0
        n = 0
        for ro in ('owner', 'taker'):
            mine = [x for x in crops if x[0] == ro][:nv]
            if not mine:
                continue
            if col >= 2 and len(mine) >= (1 if q in (c.get('attr_window_for') or ()) else 2):
                key = ('col', q, tuple(self._crop_key(i) for _, i, _ in mine[:col]))
                n += key not in self._attr_memo
            else:
                n += sum(('one', q, self._crop_key(i)) not in self._attr_memo for _, i, _ in mine[:2])
        return n

    def _piece(self, up, key, fn, prepare):
        """상위 판정 조각: 미리 계산한 것이 있으면 재사용, 없으면 지금 계산 (판정 순간 계산 시간은 _now_s에 더함 = 막히는 시간)"""
        if up is not None and key in up['pieces']:
            if not prepare:
                up['hits'].append(key)
            return up['pieces'][key]
        t0 = time.perf_counter()
        self._piece_t0 = t0
        try:
            v = fn()
        finally:
            self._piece_t0 = None
        dt = time.perf_counter() - t0
        if prepare and up is not None:
            up['pieces'][key] = v
            up['dur'] += dt
            up['ready_at'] += dt                          # 이 조각까지 끝나는 영상 시각 (한 줄로 차례로 계산한다고 봄)
        else:
            self._now_s = getattr(self, '_now_s', 0.0) + dt
        return v

    def _decide(self, o, t):
        tk = o.taken
        self._now_s = 0.0
        res = self._judge(o, t, prepare=False)
        up = getattr(o, 'upper', None)
        hits = list(up['hits']) if up else []
        t_trig = tk.get('t_trigger', round(t, 2))
        ready = (max(t, up['ready_at']) if hits else t) + self._now_s       # 판정이 나오는 영상 시각 (미리 계산이 덜 끝났으면 기다림)
        res['stage'] = {'t0_take': tk['t_take'], 't1_missing': tk['first_missing'], 't2_confirm': tk['t_confirm'],
                        't3_trigger': t_trig, 'trigger': tk.get('trigger', 'end'),
                        'upper_pre_s': round(up['dur'], 2) if up else 0.0, 'upper_now_s': round(self._now_s, 2),
                        'upper_hits': hits, 't5_out': round(ready, 2)}
        res['e2e_s'] = round(ready - tk['t_take'], 2)                       # E2E = 물건이 사라진 순간 → 판정이 나온 순간 (영상 시간 + 막힌 계산 시간)
        if self.wall0 is not None:
            res['e2e_wall_s'] = round(time.perf_counter() - self.wall0 - tk['t_take'], 2)   # 실시간 재생: 벽시계로 잰 E2E
        if up is not None:
            up['pieces'] = {}                                                 # 크롭은 메모리에서만 · 판정 뒤 버림
        tk['decided'] = True
        self.pending = None
        self.decision = res
        self.state = 'DONE'
        self.t_decide = t
        self._keep('after', t)
        self.ev(t, 'DECISION', **{k: v for k, v in res.items() if k in ('answer', 'route', 'light', 't_take', 'e2e_s')})

    def _input_fault(self, frame, t):
        """입력 고장 감시 (v6.7) → True면 이 프레임은 판단에 쓰지 않는다.
        · 검은 화면(카메라 끊김): 판단에 쓰지 않음 (쓰면 모든 물체가 '사라짐'으로 보임)
        · 멈춘 화면(같은 프레임이 그대로 반복, 실제 카메라는 잡음 때문에 완전히 같을 수 없음): 처리는 계속하되(정지 장면과 같음) 구간을 기록
        → 물건이 사라진 순간이 고장 구간과 겹치면 사라진 시각·가져간 사람을 믿을 수 없으므로 UNKNOWN (fail-safe)"""
        c = self.cfg
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)
        black = float(g.mean()) < c['fault_black'] and float(g.std()) < 6.0
        frozen = False
        if self._prev_tiny is not None and not black:
            if float(np.abs(g - self._prev_tiny).mean()) < c['fault_freeze_diff']:
                self._same_since = self._prev_t if self._same_since is None else self._same_since
                frozen = t - self._same_since >= c['fault_freeze_sec']
            else:
                self._same_since = None
        self._prev_tiny, self._prev_t = g, t
        bad = black or frozen
        if bad:
            if self._fault is None:
                t_from = self._same_since if frozen else t
                self._fault = [t_from, t]
                self.ev(t, 'CAMERA_FAULT', what='black' if black else 'frozen', since=round(t_from, 2))
            self._fault[1] = t
        elif self._fault is not None:
            self.faults.append(tuple(self._fault))
            self.ev(t, 'CAMERA_OK', fault=[round(self._fault[0], 2), round(self._fault[1], 2)])
            self._fault = None
            self.scene.prev_lab = None                       # 고장 전후 프레임 차이를 움직임으로 보지 않게
        return black

    def _kp(self, img):
        """관절 (같은 크롭이면 미리 계산한 값 재사용)"""
        memo = self.__dict__.setdefault('_kp_memo', {})
        k = self._crop_key(img)
        if k not in memo:
            with _DNN_LOCK:                      # 관절 모델(OpenCV DNN)은 스레드 하나씩 (상위 판정 별도 스레드 대비)
                memo[k] = self._pose(img)
        return memo[k]

    def _embed(self, jpg):
        memo = self.__dict__.setdefault('_emb_memo', {})
        k = hash(jpg)
        if k not in memo:
            with _DNN_LOCK:
                memo[k] = self._embedder.embed(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR))
        return memo[k]

    def _owner_pre(self, o, t):
        """주인이 자리를 비울 때(장면이 한가할 때) 주인 쪽 계산을 미리:
        cpu_pre = 관절·임베딩(CPU, VLM 호출 아님) / attr_owner_pre = 주인 부위 질문(VLM, 비교용) → 판정 때는 반출자 쪽만 계산"""
        c = self.cfg
        if c.get('reid') and o.owner:
            try:
                self._reid_embs(self.tracker.get(o.owner), 'owner')   # v10: 재식별은 경량 단계(모든 실험군)라 B1에서도 주인 쪽을 미리
            except Exception as e:  # noqa
                self.ev(t, 'REID_PRE_FAIL', error=repr(e)[:100])
        if c['mode'] not in ('P', 'B3') or not o.owner:
            return
        ow0 = self.tracker.get(o.owner)
        if c.get('cpu_pre') and ow0 is not None and ow0.crops:
            t0 = time.perf_counter()
            try:
                if self._get_pose():
                    for _, _, jpg in ow0.crops:
                        self._kp(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR))
                if c.get('judge') == 'vote' and self.emb_calib.get('reliable', True):
                    from emb import Embedder
                    if getattr(self, '_embedder', None) is None:
                        Pipeline._embedder_shared = getattr(Pipeline, '_embedder_shared', None) or Embedder()
                        self._embedder = Pipeline._embedder_shared
                    for _, _, jpg in ow0.crops:
                        self._embed(jpg)
            except Exception as e:  # noqa
                self.ev(t, 'CPU_PRE_FAIL', error=repr(e)[:100])
            self.t_ms['pre'] = self.t_ms.get('pre', 0.0) + (time.perf_counter() - t0) * 1e3
        if not c.get('attr_owner_pre') or self.vlm is None or not c.get('attr_vlm'):
            return
        ow = self.tracker.get(o.owner)
        if ow is None or not ow.crops or not self._get_pose():
            return
        t0 = time.perf_counter()
        crops = []
        for _, _, jpg in ow.crops[:int(c.get('attr_views') or 4)]:
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            crops.append(('owner', img, self._kp(img)))
        n0 = self.vlm_calls
        qs = _as_list(c['attr_vlm'])
        win = [q for q in qs if q in (c.get('attr_window_for') or ()) or q in (c.get('attr_view_match') or ())]
        rest = [q for q in qs if q not in win]
        if rest:
            self._attr_ask(crops, rest, only='owner')
        for q in win:
            self._attr_ask(self._slot_crops(q, ow, None, o, None, crops, only='owner'), (q,), only='owner')
        self.ev(t, 'ATTR_OWNER_PRE', obj=o.id, calls=self.vlm_calls - n0, dur=round(time.perf_counter() - t0, 2))

    def _get_pose(self):
        if getattr(self, '_pose', None) is None:
            try:
                import parts
                self._pose = parts.Pose()
            except Exception as e:  # noqa — 모델이 없으면 부위 체크·얼굴 흐림 없이 진행
                self._pose = False
                self.ev(self.t_now, 'PARTS_UNAVAILABLE', error=repr(e)[:120])
        return self._pose

    def _for_vlm(self, img, kp=None):
        """VLM에 보낼 크롭: 얼굴 흐림 (face_blur)"""
        if not self.cfg.get('face_blur'):
            return img
        pose = self._get_pose()
        if not pose:
            return img
        import parts
        return parts.blur_face(img, self._kp(img) if kp is None else kp)

    def _wb_gains(self):
        """v8 장면 화이트밸런스·밝기 보정 이득 (빈 화면 기준 = 시작 2초 중앙값): 회색 세계 가정으로 채널 이득 → 밝기 평균 120으로.
        피부(팔뚝 맨살) 검출만 이 보정 뒤에 함 → 카메라 화이트밸런스·노출이 달라도 소매 상태가 유지됨 (판정·크롭 원본은 그대로)"""
        g = getattr(self, '_wbg', None)
        if g is None:
            try:
                bgr = cv2.cvtColor(self.scene.ref, cv2.COLOR_LAB2BGR).reshape(-1, 3).astype(np.float64)
                m = bgr.mean(0) + 1e-6
                wb = m.mean() / m
                yy = float(((bgr * wb) @ np.array([0.114, 0.587, 0.299])).mean())
                g = np.clip(wb * min(2.5, max(0.7, 120.0 / max(yy, 1.0))), 0.4, 3.0).astype(np.float32)
            except Exception:  # noqa — 기준 화면이 없으면 보정 안 함
                g = np.ones(3, np.float32)
            self._wbg = g
        return g

    def _parts_check(self, owner, taker):
        """부위 체크 (v6.3): 두 사람 크롭에서 관절을 찾아 팔뚝 피부 비율(소매 상태)을 비교. 크롭은 메모리에서만 쓴다."""
        t0 = time.perf_counter()
        if not self._get_pose():
            return {'error': 'pose_unavailable'}
        import parts

        crops = []

        g = self._wb_gains() if self.cfg.get('skin_wb') else None

        def arm(tr, role):
            v = []
            for _, _, jpg in tr.crops:
                img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                kp = self._kp(img)
                crops.append((role, img, kp))
                if kp is None:
                    continue
                img_s = img if g is None else np.clip(img.astype(np.float32) * g[None, None, :], 0, 255).astype(np.uint8)
                f = parts.part_features(img_s, {k: m for k, m in parts.part_masks(img, kp).items() if k.startswith('forearm')})
                if f:
                    v.append(max(x['skin'] for x in f.values()))
            return v
        o, t = arm(owner, 'owner'), arm(taker, 'taker')
        c = self.cfg
        out = {'sleeve_owner': [round(x, 3) for x in o], 'sleeve_taker': [round(x, 3) for x in t]}
        if len(o) >= c['sleeve_min_views'] and len(t) >= c['sleeve_min_views']:
            mo, mt = float(np.median(o)), float(np.median(t))
            out.update(sleeve_med=[round(mo, 3), round(mt, 3)],
                       sleeve_differ=bool(min(mo, mt) <= c['sleeve_covered'] and max(mo, mt) >= c['sleeve_bare']))
        out['ms'] = round((time.perf_counter() - t0) * 1e3, 1)
        self.t_ms['parts'] = self.t_ms.get('parts', 0.0) + out['ms']
        out['_crops'] = crops
        return out

    def _attr_check(self, crops, questions):
        """VLM 부위 질문 (v6.5, v6.7 개선): 크롭마다 질문 → 두 사람의 P(yes) 중앙값 비교. 크롭은 메모리에서만.
        v6.7: 사람마다 attr_views장 · attr_seq면 주인/반출자를 번갈아 묻다가 결론이 정해지면 멈춤 ·
        attr_collage ≥ 2면 한 사람 크롭 여러 장을 이어 붙여 1회 · 미리 물어 둔 답(주인 자리 비움 때)은 재사용"""
        return self._attr_ask(crops, questions)

    @staticmethod
    def _crop_key(img):
        return hash(img[::7, ::7].tobytes()) ^ hash(img.shape)

    def _attr_img(self, img, kp, where):
        import parts
        img2 = self._for_vlm(img, kp)
        return parts.upper_crop(img2, kp) if where == 'upper' else img2

    def _ask_memo(self, key, im, text):
        """같은 크롭·질문이면 미리 물어 둔 답을 쓴다 → (p, 새로 물었나)"""
        if key in self._attr_memo:
            return self._attr_memo[key], False
        t0 = time.perf_counter()
        p, info = self.vlm.ask_yes(im, text, timeout=self.cfg['vlm_timeout'])
        dt = time.perf_counter() - t0
        self.t_ms['vlm'] += dt * 1e3
        self.vlm_calls += 1
        if p is not None:
            Pipeline._call_s = 0.8 * getattr(Pipeline, '_call_s', 0.95) + 0.2 * dt     # VLM 1회 시간 (마감 예측용, 클립 사이에도 이어 감)
        if p is not None:
            self._attr_memo[key] = round(float(p), 3)
            return self._attr_memo[key], True
        return None, True

    def _attr_ask(self, crops, questions, only=None):
        from vlm import ATTR_QUESTIONS
        out = {}
        c = self.cfg
        nv = int(c.get('attr_views') or 4)
        delta, mm, mv = c['attr_delta'], c['attr_min_max'], c['attr_min_views']
        roles = [only] if only else ['owner', 'taker']
        by = {r: [x for x in crops if x[0] == r][:nv] for r in roles}
        for q in questions:
            where, text = ATTR_QUESTIONS[q]
            delta = (c.get('attr_delta_q') or {}).get(q, c['attr_delta'])
            r = {'owner': [], 'taker': [], 'asked': 0}
            col = int(c.get('attr_collage') or 0) if q in (c.get('attr_collage_for') or ()) else 0
            left = getattr(self, '_deadline_left', None)
            if col >= 2 and all(len(by[ro]) >= (1 if q in (c.get('attr_window_for') or ()) else 2) for ro in roles):   # v8.2: 구간 크롭이 1장뿐이어도 한 번에 물음
                from vlm import collage, COLLAGE_TEXT
                for ro in roles:
                    ims = [self._attr_img(img, kp, where) for _, img, kp in by[ro][:col]]
                    key = ('col', q, tuple(self._crop_key(i) for _, i, _ in by[ro][:col]))
                    if key not in self._attr_memo and left is not None and left() < getattr(Pipeline, '_call_s', 0.95):
                        r['early'] = 'deadline'
                        break
                    p, new = self._ask_memo(key, collage(ims), COLLAGE_TEXT.get(q, text))
                    r['asked'] += new
                    if p is None:
                        r['error'] = 'vlm_fail'
                        break
                    r[ro] = [p]
                r['how'] = f'collage{col}'
                if not only and r['owner'] and r['taker']:
                    mo, mt = r['owner'][0], r['taker'][0]
                    r.update(med=[mo, mt], differ=bool(abs(mt - mo) >= delta and max(mo, mt) >= mm))
            else:
                order = []
                for i in range(nv):
                    for ro in roles:
                        if i < len(by[ro]):
                            order.append((ro, by[ro][i]))
                for ro, (_, img, kp) in order:
                    if c.get('attr_seq') and not only:
                        st = self._attr_settled(r['owner'], r['taker'], len(by['owner']), len(by['taker']), delta, mm, mv)
                        if st is not None:
                            r['early'] = st
                            break
                    key1 = ('one', q, self._crop_key(img))
                    if key1 not in self._attr_memo and left is not None and left() < getattr(Pipeline, '_call_s', 0.95):
                        r['early'] = r.get('early') or 'deadline'      # E2E 마감: 더 묻지 않음
                        break
                    p, new = self._ask_memo(key1, self._attr_img(img, kp, where), text)
                    r['asked'] += new
                    if p is None:
                        r['error'] = 'vlm_fail'            # 시간 초과·서버 오류 → 더 묻지 않음 (무제한 재시도 금지, 공지 Week 14)
                        break
                    r[ro].append(p)
                if not only and len(r['owner']) >= 1 and len(r['taker']) >= 1:
                    st = r.get('early') if r.get('early') in ('differ', 'same') else None
                    full = len(r['owner']) >= mv and len(r['taker']) >= mv
                    if full or st is not None:
                        mo, mt = float(np.median(r['owner'])), float(np.median(r['taker']))
                        r.update(med=[round(mo, 2), round(mt, 2)],
                                 differ=(st == 'differ') if st is not None else bool(abs(mt - mo) >= delta and max(mo, mt) >= mm))
            out[q] = r
            if not only:
                self.ev(self.t_now, 'ATTR_CHECK', q=q, **{k: v for k, v in r.items() if k not in ('owner', 'taker')})
        return out

    @staticmethod
    def _attr_settled(po, pt, no, nt, delta, mm, mv):
        """지금까지 답으로 결론이 정해졌나: 남은 답이 0~1 어디로 나와도 같은 결론이면 'differ'/'same', 아니면 None.
        (사람마다 답 수가 mv보다 적게 끝나면 판정 불가이므로 그때는 끝까지 묻는다)"""
        if not po or not pt or no < mv or nt < mv:
            return None
        def bounds(v, n):
            k = n - len(v)
            return float(np.median(v + [0.0] * k)), float(np.median(v + [1.0] * k))
        lo_o, hi_o = bounds(po, no)
        lo_t, hi_t = bounds(pt, nt)
        if (lo_o - hi_t >= delta and lo_o >= mm) or (lo_t - hi_o >= delta and lo_t >= mm):
            return 'differ'
        if max(hi_o - lo_t, hi_t - lo_o) < delta or max(hi_o, hi_t) < mm:
            return 'same'
        return None

    def _merged(self, tr, t0, t1, exclude=None):
        frags = [x for x in self.tracker.tracks if x.id not in (tr.id, exclude) and x.samples
                 and x.t_first <= t1 and x.t_last >= t0 and x.t_last - x.t_first < 3.0]
        if not frags:
            return tr
        m = copy.copy(tr)
        m.samples = sorted(tr.samples + [s for x in frags for s in x.samples], key=lambda s: s['t'])
        m.crops = sorted(tr.crops + [c for x in frags for c in x.crops], key=lambda z: -z[0])[:4]
        m.pool = dict(tr.pool)
        for x in frags:
            for k, v in getattr(x, 'pool', {}).items():
                if k not in m.pool or v[0] > m.pool[k][0]:
                    m.pool[k] = v
        m.merged_from = [x.id for x in frags]
        return m

    def _vlm_pair(self, owner, taker):
        """주인·반출자 크롭을 나란히 붙여 '같은 옷인가'를 묻는다 → ('OWNER'|'THEFT'|None, 근거)
        pair2: 좌우를 바꿔 한 번 더 묻고 두 답이 같을 때만 채택 (작은 VLM의 '항상 yes' 같은 위치·답 쏠림 상쇄)"""
        if not owner.crops or not taker.crops:
            return None, {'error': 'no_crop'}
        a = self._for_vlm(cv2.imdecode(np.frombuffer(owner.crops[0][2], np.uint8), cv2.IMREAD_COLOR))
        b = self._for_vlm(cv2.imdecode(np.frombuffer(taker.crops[0][2], np.uint8), cv2.IMREAD_COLOR))
        orders = [(a, b), (b, a)] if self.cfg['vlm_mode'] == 'pair2' else [(a, b)]
        answers, infos = [], []
        for x, y in orders:
            t0 = time.perf_counter()
            ans, info = self.vlm.same_clothes(x, y, timeout=self.cfg['vlm_timeout'])
            dt = time.perf_counter() - t0
            self.t_ms['vlm'] += dt * 1e3
            self.vlm_calls += 1 + info.get('retries', 0)
            info['wall_s'] = round(dt, 2)
            answers.append(ans); infos.append(info)
            if ans is None:
                break
        why = {'raw': ' / '.join(str(i.get('raw', i.get('error', ''))) for i in infos), 'answers': answers,
               'wall_s': round(sum(i['wall_s'] for i in infos), 2)}
        self.vlm_log.append(('pair', why))
        if None in answers or len(set(answers)) != 1:
            why['error'] = why.get('error') or ('disagree' if None not in answers else 'no_answer')
            return None, why
        return ('OWNER' if answers[0] == 'yes' else 'THEFT'), why

    def _vlm_calib(self, owner, taker, light=None):
        """v6 상위 판정(VLM): '같은 옷' 확률을 받아 보정된 기준값과 비교 → ('OWNER'|'THEFT'|None, 근거)
        규칙(models/vlm_calib.json, 개발 때 dev LOO로 고름): 질문(same/diff/둘 다), 쌍 수(views), 값(z/d), 기준점(anchor), tau.
        · ab / ba : 주인·반출자 쌍을 좌우 바꿔 두 번 (위치 쏠림 상쇄)   · ab2 : 두 번째 크롭끼리 쌍 (views=2)
        · oo / tt : 같은 사람 크롭 두 장(시간이 가장 떨어진 것)끼리 = '같은 사람이면 이 정도' 기준점 (feature d)
        확률을 못 얻으면 None → vlm_fail 정책 (timeout · 형식 오류 → 경량 결과 또는 보류)."""
        if not owner.crops or not taker.crops:
            return None, {'error': 'no_crop'}

        def dec(jpg):
            return self._for_vlm(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR))

        def far(tr):
            t0c = tr.crops[0][1]
            return dec(max(tr.crops[1:], key=lambda z: abs(z[1] - t0c))[2]) if len(tr.crops) > 1 else None
        cal = self.vlm_calib
        if not cal.get('reliable', True):        # 보정에서 상수 답보다 못했던 판정기는 부르지 않음 (시간·메모리 절약) → vlm_fail 정책
            return None, {'judge': 'vlm', 'error': 'unreliable'}
        prompts = list(cal.get('prompts', ['same']))
        a, b = dec(owner.crops[0][2]), dec(taker.crops[0][2])
        calls = [('ab', a, b), ('ba', b, a)]
        if cal.get('views', 1) == 2 and len(owner.crops) > 1 and len(taker.crops) > 1:
            calls.append(('ab2', dec(owner.crops[1][2]), dec(taker.crops[1][2])))
        if cal.get('feature') == 'd':
            oo = far(owner)
            if oo is not None:
                calls.append(('oo', a, oo))
            if cal.get('anchor') == 'oott':
                tt = far(taker)
                if tt is not None:
                    calls.append(('tt', b, tt))
        pp, infos, dead = {}, [], False
        for name, x, y in calls:
            for pr in prompts:
                t0 = time.perf_counter()
                p, info = self.vlm.yes_prob(x, y, timeout=self.cfg['vlm_timeout'], prompt=pr)
                dt = time.perf_counter() - t0
                self.t_ms['vlm'] += dt * 1e3
                self.vlm_calls += 1
                info['wall_s'] = round(dt, 2)
                infos.append((f'{name}.{pr}', info))
                pp.setdefault(name, {})[pr] = None if p is None else round(p, 4)
                if info.get('error'):        # 서버 오류·timeout → 더 묻지 않음 (무제한 재시도 금지)
                    dead = True
                    break
            if dead:
                break
        val, p = calib_value(pp, prompts, cal.get('views', 1), cal.get('feature', 'z'), cal.get('anchor', 'oo'))
        why = {'judge': 'vlm', 'pp': pp, 'p': {k: (None if v is None else round(v, 3)) for k, v in p.items() if v is not None},
               'rule': {k: cal.get(k) for k in ('prompts', 'views', 'feature', 'anchor')},
               'how': {k: i.get('how', i.get('error', '')) for k, i in infos},
               'raw': ' / '.join(f"{k}:{i.get('raw', i.get('error', ''))}" for k, i in infos),
               'wall_s': round(sum(i['wall_s'] for _, i in infos), 2)}
        self.vlm_log.append(('calib', why))
        if val is None:
            why['error'] = 'no_prob'
            return None, why
        why.update(value=round(val, 3), tau=cal['tau'])
        if not cal.get('reliable', True):
            why['error'] = 'unreliable'          # 보정에서 상수 답보다 나은 구분을 못 함 → 이 결과를 쓰지 않음 (vlm_fail 정책)
            return None, why
        return self._judge_decide(val, cal, light, why)

    @staticmethod
    def _judge_decide(val, cal, light, why):
        """상위 판정 값 → 결론. cal['fuse']가 있으면 경량 확률과 결합(late fusion, Week 13): w0·logit(경량) + w1·값 + b ≥ 0 → THEFT"""
        if cal.get('fuse') and light is not None:
            f = cal['fuse']
            m, s = f.get('mean', [0.0, 0.0]), f.get('std', [1.0, 1.0])
            z = f['w'][0] * (logit(light) - m[0]) / s[0] + f['w'][1] * (val - m[1]) / s[1] + f['b']
            why['fused'] = round(z, 3)
            return ('THEFT' if z >= 0 else 'OWNER'), why
        if abs(val - cal['tau']) < cal.get('band', 0.0):
            why['error'] = 'uncertain'
            return None, why
        return ('THEFT' if val >= cal['tau'] else 'OWNER'), why

    def _vote_judge(self, owner, taker, light, mid, up=None, prepare=False):
        """v6 상위 판정(다수결, late fusion): ① 경량 확률의 기울기(≥ mid → THEFT) ② VLM '같은 옷' 확률 ③ CNN 임베딩 거리비.
        세 표 중 둘 이상이면 그 결론. 서로 실수하는 곳이 달라서(밤샘 실측: VLM은 실제 주인 복귀를 THEFT로, 임베딩은 합성 주인 복귀를 THEFT로)
        혼자 쓸 때보다 안정적이다. VLM이 없거나 실패하면 두 표가 같을 때만 결론, 다르면 None → vlm_fail 정책."""
        lean = 'THEFT' if light >= mid else 'OWNER'
        vv, wv = (None, {'error': 'no_vlm'}) if self.vlm is None else self._piece(up, 'vote_vlm', lambda: self._vlm_calib(owner, taker, None), prepare)
        ve, we = self._piece(up, 'vote_emb', lambda: self._emb_judge(owner, taker, None), prepare)
        votes = [lean] + [x for x in (vv, ve) if x in ('THEFT', 'OWNER')]
        nt = votes.count('THEFT')
        why = {'judge': 'vote', 'votes': {'light': lean, 'vlm': vv, 'emb': ve}, 'vlm_detail': wv, 'emb_detail': we,
               'light': round(light, 3), 'value': nt, 'tau': 2, 'wall_s': round((wv.get('wall_s') or 0) + (we.get('wall_s') or 0), 2)}
        if len(votes) == 3:
            return ('THEFT' if nt >= 2 else 'OWNER'), why
        if len(votes) == 2 and votes[0] == votes[1]:
            return votes[0], why
        why['error'] = 'split'
        return None, why

    def _emb_judge(self, owner, taker, light=None):
        """v6 상위 판정(임베딩): YOLO11n 중간 특징으로 만든 사람 묘사자 거리 (emb.py, models/emb_calib.json) → ('OWNER'|'THEFT'|None, 근거)"""
        if not owner.crops or not taker.crops:
            return None, {'error': 'no_crop'}
        from emb import Embedder, emb_score
        if not self.emb_calib.get('reliable', True):
            return None, {'judge': 'emb', 'error': 'unreliable'}
        if getattr(self, '_embedder', None) is None:
            Pipeline._embedder_shared = getattr(Pipeline, '_embedder_shared', None) or Embedder()
            self._embedder = Pipeline._embedder_shared
        cal = self.emb_calib
        t0 = time.perf_counter()
        O = [self._embed(c[2]) for c in owner.crops]
        T = [self._embed(c[2]) for c in taker.crops]
        ratio, between, within = emb_score(O, T, cal['key'])
        dt = time.perf_counter() - t0
        self.t_ms['emb'] = self.t_ms.get('emb', 0.0) + dt * 1e3
        val = ratio if cal['feature'] == 'ratio' else between
        why = {'judge': 'emb', 'key': cal['key'], 'feature': cal['feature'], 'value': round(val, 3), 'tau': cal['tau'],
               'between': round(between, 4), 'within': None if within is None else round(within, 4),
               'n_crops': [len(O), len(T)], 'wall_s': round(dt, 2)}
        if not cal.get('reliable', True):
            why['error'] = 'unreliable'
            return None, why
        return self._judge_decide(val, cal, light, why)

    # ---------------------------------------------------------------- 종료
    def finish(self):
        if self._fault is not None:
            self.faults.append(tuple(self._fault))
            self._fault = None
        if self.pending is not None:
            th = getattr(self.pending, 'upper_thread', None)
            if th is not None:
                th.join(timeout=30)
            self._decide(self.pending, self.t_now)
        if self.decision is None:
            placed = [o for o in self.scene.objs]
            self.decision = {'answer': 'OWNER', 't_take': None,
                             'route': 'no_take' if placed else 'no_object'}
        out = dict(self.decision)
        if self.cfg.get('collect_train'):
            out['train'] = self._train_rows()
        if getattr(self, 't_decide', None) is not None and out.get('t_take') is not None:
            out['decide_delay_s'] = round(self.t_decide - out['t_take'], 2)   # 물건이 사라진 시각 → 판정 시각 (영상 시간)
        if self.faults:
            out['faults'] = [[round(a, 2), round(b, 2)] for a, b in self.faults]
        out.update({'events': self.events, 'n_analysed': self.n_analysed, 'n_yolo': self.n_yolo,
                    'vlm_calls': self.vlm_calls, 't_ms': {k: round(v, 1) for k, v in self.t_ms.items()},
                    'tracks': [{'id': tr.id, 't': [round(tr.t_first, 2), round(tr.t_last, 2)], 'n_samples': len(tr.samples)}
                               for tr in self.tracker.tracks]})
        return out

    def _train_rows(self):
        """train_light.py용: 주인-반출자 쌍 (between, within) + 같은 사람 앞/뒤 절반 쌍 — 원래 박스와 흔든 박스 둘 다"""
        rows = []
        ow = self.tracker.get(self.decision.get('owner')) if self.decision.get('owner') else None
        tk = self.tracker.get(self.decision.get('taker')) if self.decision.get('taker') else None
        for src in ('samples', 'samples_j'):
            if ow is not None and tk is not None and ow.id != tk.id:
                a, b = getattr(ow, src, []), getattr(tk, src, [])
                if len(a) >= 2 and len(b) >= 2:
                    bt = dist5(profile5(a), profile5(b))
                    wo, wt = within5(a), within5(b)
                    wi = {k: max((x or {}).get(k, 0.0) for x in (wo, wt)) for k in V5_KEYS} if (wo or wt) else None
                    rows.append({'kind': 'pair', 'src': src, 'between': bt, 'within': wi})
            for tr in self.tracker.tracks:
                ss = sorted(getattr(tr, src, []), key=lambda s: s['t'])
                if len(ss) >= 12:
                    h = len(ss) // 2
                    wa, wb = within5(ss[:h]), within5(ss[h:])
                    wi = {k: max(wa[k], wb[k]) for k in V5_KEYS} if wa and wb else None
                    rows.append({'kind': 'self', 'src': src, 'between': dist5(profile5(ss[:h]), profile5(ss[h:])), 'within': wi})
        return rows

    # ---------------------------------------------------------------- 시각화 (데모)
    def overlay(self, frame, fps=None):
        img = frame.copy()
        sx = self.scene.sx
        for tr in self.tracker.alive():
            x1, y1, x2, y2 = map(int, tr.box)
            col = (0, 200, 0)
            o = next((o for o in self.scene.objs), None)
            tag = f'ID{tr.id}'
            if o is not None and o.owner == tr.id:
                col, tag = (255, 160, 0), f'ID{tr.id} OWNER'
            if o is not None and o.taken and o.taken.get('taker') == tr.id:
                col, tag = (0, 0, 255), f'ID{tr.id} TAKER'
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img, tag, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        for o in self.scene.objs:
            b = (o.box / sx).astype(int)
            col = {'present': (0, 255, 255), 'occluded': (128, 128, 128), 'missing': (0, 0, 255), 'changed': (0, 128, 255)}.get(o.status, (255, 255, 255))
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, 2)
            cv2.putText(img, f'OBJ{o.id} {o.status}', (b[0], b[3] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        d = self.decision
        line2 = ''
        if d:
            line2 = f'{d["answer"]}  route={d.get("route")}  light={d.get("light", "-")}  t_take={d.get("t_take")}'
            if d.get('card'):                                  # v8 상태 카드: 다른 칸 (없으면 same)
                line2 += '  card:' + (','.join(d['card'].get('differ') or []) or 'same')
            if d.get('e2e_s') is not None:
                line2 += f'  E2E {d["e2e_s"]}s'
        elif self.pending is not None:
            line2 = 'JUDGING...'
        cv2.rectangle(img, (0, 0), (img.shape[1], 64), (0, 0, 0), -1)
        cv2.putText(img, f'FSM {self.state} | t {self.t_now:5.1f}s | YOLO {self.n_yolo} | VLM {self.vlm_calls}'
                    + (f' | {fps:4.1f} fps' if fps else ''), (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(img, line2, (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (0, 0, 255) if d and d['answer'] == 'THEFT' else (0, 255, 0), 2)
        return img
