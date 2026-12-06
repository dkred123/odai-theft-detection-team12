# -*- coding: utf-8 -*-
"""
웹캠 실시간 판정 (v14) — 카메라 → S0 게이트 → YOLO(TensorRT) → 추적 → FSM → 경량(색 + 재식별) → 애매하면 상태 카드(관절 · VLM)
판정이 나오면 교수님 예시(B3-E2E pipeline)와 같은 4줄을 터미널에 찍고, 결과를 live_results/live_<시각>.jsonl 에 한 줄씩 남긴다 (글자만, 사진 없음).
화면은 PC 브라우저 http://192.168.55.1:8080

  python3 live_judge.py --demo                # ★ 실시간 데모 평가용 (아래)
  python3 live_judge.py --calibrate           # 데모 장소에서 한 번: 빈 장면으로 노출 · 화이트밸런스를 맞춰 ~/theft_demo_preset.json 에 저장
  python3 live_judge.py                       # 개발용 화면 (P). llama-server가 꺼져 있으면 켜고, 끝날 때 끔
  python3 live_judge.py --mode B1             # VLM 없이 (경량만)
  python3 live_judge.py --replay samples_scene2/r01_T1.mp4   # 카메라 없이 녹화 클립을 실시간 속도로 (리허설·확인용)

--demo (공지: 실행 뒤 키보드·마우스·카메라를 건드리지 않음 · 판정은 화면에 크게 · 도난은 빨강 · 그 외는 초록 · 시나리오 사이 재실행 가능)
  · 화면(PC 브라우저): 위쪽 판정 띠 = 초록 SAFE(기본) / 초록 OWNER(주인이 가져감) / 빨강 THEFT! + 영상 테두리 같은 색, 띠 오른쪽 = 지금 단계
          영상은 가리지 않고 크게(상자 · 얇은 테두리만). 보드 쪽이 재시작되면 손대지 않아도 페이지가 저절로 다시 붙는다
  · 판정은 둘 중 하나만 (UNKNOWN 없음): VLM 실패 → 경량 결과(vlm_fail=light), 근거가 모자라면 같은 트랙이면 OWNER · 아니면 THEFT
  · 시작하면 사람이 없는 화면이 2초 이어질 때 기준 화면을 잡음 (사람이 보이면 기다림) → READY
  · 판정 뒤 사람 없이 --rearm 초(데모 기본 3)가 지나면 새 기준 화면으로 다시 준비하되, 판정 띠는 다음 사람이 나타날 때까지 그대로 둔다
  · 도난이면 'B left -> alert X.X s' 를 띠 아래에 표시 (공지: 판정 시간은 B가 화면에서 떠난 시점 기준)
  · llama-server는 처음 한 번 띄운 뒤 계속 켜 둔다 (재실행이 빠름. 끄기: pkill -f llama-server)
  · 카메라: ~/theft_demo_preset.json(--calibrate로 만든 값)을 매번 똑같이 적용 → 재실행해도 카메라 설정은 바뀌지 않음
순서: 시작 → 기준 화면 → 주인이 물건을 놓고 나감 → 누군가 가져가 나감 → 판정 · 종료: Ctrl+C
"""
import argparse, json, os, signal, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO_PRESET = os.path.join(os.path.expanduser('~'), 'theft_demo_preset.json')     # 데모 카메라 값 (어느 폴더 코드로 돌려도 같은 파일)
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--code', default=HERE, help='core.py가 있는 폴더 (기본: 이 파일 폴더)')
ap.add_argument('--cam', default='0')
ap.add_argument('--mode', default='P', choices=['B1', 'P', 'B3'])
ap.add_argument('--set', nargs='*', help='설정 바꾸기 이름=값')
ap.add_argument('--backend', default='trt')
ap.add_argument('--port', type=int, default=8080)
ap.add_argument('--vlm-url', default='http://127.0.0.1:8090')
ap.add_argument('--replay', help='카메라 대신 녹화 클립 (실시간 속도, 밀리면 프레임 버림)')
ap.add_argument('--rearm', type=float, default=None, help='판정 뒤 사람 없이 N초 → 새 기준 화면으로 다시 (0 = 한 번만, 기본 5 · 데모 3)')
ap.add_argument('--seconds', type=float, default=0, help='N초 뒤 자동 종료 (0 = Ctrl+C까지)')
ap.add_argument('--save', help='오버레이 화면 녹화 파일 (사람이 찍힘 — 발표용만)')
ap.add_argument('--no-preset', action='store_true', help='카메라 고정 설정을 적용하지 않음')
ap.add_argument('--demo', action='store_true', help='실시간 데모 평가 화면 (큰 판정 띠 · 둘 중 하나 판정 · 빈 화면 기다림 · VLM 서버 유지)')
ap.add_argument('--calibrate', action='store_true', help='빈 장면으로 노출 · 화이트밸런스 맞춰 ~/theft_demo_preset.json 저장 후 끝')
ap.add_argument('--empty-wait', type=float, default=15.0, help='데모: 사람이 계속 보여도 이 초가 지나면 기준 화면을 잡음')
a = ap.parse_args()
if a.rearm is None:
    a.rearm = 3.0 if a.demo else 5.0
CODE = os.path.abspath(os.path.expanduser(a.code))
sys.path.insert(0, CODE)
os.chdir(CODE)                                    # models/ 상대 경로
import cv2  # noqa: E402
import numpy as np  # noqa: E402


def open_cam():
    cap = cv2.VideoCapture(int(a.cam) if a.cam.isdigit() else a.cam, cv2.CAP_V4L2 if a.cam.isdigit() else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720); cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


# ------------------------------------------------------------------ 카메라 맞추기 (데모 장소에서 한 번)
def calibrate():
    """빈 장면(사람 없이)에서: ① 자동 WB로 색온도를 읽어 수동 고정 ② 수동 노출로 몇 값을 찍어 보며 포화 < 2 % · 밝기 가운데(≈125)인 값 선택
    (어두우면 게인을 올림) ③ 밝은 부분 R/G · B/G가 0.92–1.08에서 벗어나면 색온도를 조금씩 조정 → ~/theft_demo_preset.json. 사진은 저장하지 않고 숫자만."""
    import camctl
    dev = '/dev/video' + a.cam if a.cam.isdigit() else a.cam
    cam = camctl.Cam(dev)
    cap = open_cam()
    if not cap.isOpened():
        sys.exit('[오류] 카메라를 열 수 없습니다 (다른 프로그램이 쓰는 중인지: fuser /dev/video0)')

    def grab(n=10):
        f = None
        for _ in range(n):
            ok, fr = cap.read()
            if ok:
                f = fr
        return f

    def meas(f):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        sat = float((f.max(axis=2) >= 250).mean() * 100)
        m = g >= np.percentile(g, 90)
        b, gg, r = [float(f[..., i][m].mean()) for i in range(3)]
        return float(g.mean()), sat, r / max(1.0, gg), b / max(1.0, gg)

    def has(k):
        return k in cam.ctrls

    def rng(k):
        c = cam.ctrls[k]
        return c['min'], c['max']

    print('[calibrate] 화면에 사람이 없게 해 주세요 (빈 책상 · 배경만). 약 15초')
    grab(30)
    for k, v in (('exposure_dynamic_framerate', 0), ('focus_automatic_continuous', 0), ('power_line_frequency', 1)):
        if has(k):
            cam.set(k, v)
    temp = None
    if has('white_balance_automatic') and has('white_balance_temperature'):
        cam.set('white_balance_automatic', 1)
        grab(90)                                       # 3초 동안 자동 WB
        try:
            temp = int(cam.get('white_balance_temperature'))
        except (OSError, ValueError, TypeError):
            temp = None
        lo, hi = rng('white_balance_temperature')
        if not temp or not (max(lo, 2000) <= temp <= min(hi, 10000)):
            temp = min(hi, max(lo, 4600))
        cam.set('white_balance_automatic', 0)
        cam.set('white_balance_temperature', temp)
        print(f'[calibrate] 색온도 {temp} 로 고정')
    if has('auto_exposure') and has('exposure_time_absolute'):
        cam.set('auto_exposure', 1)                    # 1 = Manual
        elo, ehi = rng('exposure_time_absolute')
        ehi = min(ehi, 333)                            # 30 fps 유지
        cands = sorted({min(ehi, max(elo, v)) for v in (30, 50, 80, 120, 160, 200, 250, 300, 333)})
        gains = [None]
        if has('gain'):
            glo, ghi = rng('gain')
            g0 = min(ghi, max(glo, 16))
            gains = sorted({g0, min(ghi, g0 + 16), min(ghi, g0 + 32), min(ghi, g0 + 64)})
        best = None
        for gv in gains:
            if gv is not None:
                cam.set('gain', gv)
            for e in cands:
                cam.set('exposure_time_absolute', e)
                f = grab(10)
                if f is None:
                    continue
                mean, sat, _, _ = meas(f)
                score = abs(mean - 125) + (0 if sat < 2.0 else 1000) + (0 if 90 <= mean <= 170 else 50)
                print(f'  노출 {e:4d} 게인 {gv} → 밝기 {mean:5.1f} 포화 {sat:4.1f}%')
                if best is None or score < best[0]:
                    best = (score, e, gv, mean, sat)
            if best and best[3] >= 90 and best[4] < 2.0:
                break                                  # 이 게인에서 충분히 밝음 → 게인을 더 올리지 않음 (잡음 ↑)
        if best is None:
            sys.exit('[오류] 카메라 프레임을 받지 못함')
        _, exp, gain, mean, sat = best
        cam.set('exposure_time_absolute', exp)
        if gain is not None:
            cam.set('gain', gain)
        print(f'[calibrate] 노출 {exp} · 게인 {gain} (밝기 {mean:.0f} · 포화 {sat:.1f}%)')
    if temp is not None:
        for _ in range(5):                             # 흰 부분이 희게 (정확한 색보다 '내내 일정'이 중요 — 크게 벗어날 때만)
            f = grab(12)
            if f is None:
                break
            _, _, rg, bg = meas(f)
            lo, hi = rng('white_balance_temperature')
            step = -300 if (rg > 1.08 or bg < 0.92) else (300 if (bg > 1.08 or rg < 0.92) else 0)
            nt = min(hi, max(lo, temp + step))
            if not step or nt == temp:
                break
            temp = nt
            cam.set('white_balance_temperature', temp)
            print(f'  R/G {rg:.2f} B/G {bg:.2f} → 색온도 {temp}')
    f = grab(12)
    mean, sat, rg, bg = meas(f) if f is not None else (0, 0, 0, 0)
    cur = []
    for k, _ in camctl.DEFAULT_PRESET:
        if has(k):
            try:
                cur.append([k, int(cam.get(k))])
            except OSError:
                pass
    cap.release()
    cam.close()
    with open(DEMO_PRESET, 'w') as fo:
        json.dump(cur, fo, indent=1)
    print(f'[calibrate] 최종: 밝기 {mean:.0f} · 포화 {sat:.1f}% · R/G {rg:.2f} · B/G {bg:.2f}')
    print(f'[calibrate] 저장 {DEMO_PRESET}: ' + json.dumps(cur))
    print('[calibrate] 이제 데모 실행은 매번 이 값을 똑같이 적용합니다 (재실행해도 카메라 설정이 바뀌지 않음)')


if a.calibrate:
    calibrate()
    sys.exit(0)

from core import Pipeline, cfg_with  # noqa: E402
from detector import Detector  # noqa: E402
from run_clips import parse_set  # noqa: E402


EV_SHOW = a.demo
EV_TEXT = {'CANDIDATE': '물체 후보', 'CANDIDATE_REJECTED': '물체 후보 버림', 'CANDIDATE_DROPPED': '물체 후보 사라짐(버림)',
           'PLACED': '물체 확정', 'OWNER_AWAY': '주인 자리 비움 → 감시', 'MISSING': '물체 안 보임(1초 기다림)',
           'TAKE_CANCELLED': '다시 보임 → 가져감 취소', 'TAKEN': '가져감 확정', 'TAKEN_UNDETECTED_PERSON': '가져감(사람 검출 없음)',
           'VANISHED_NO_PERSON': '주변에 사람 없이 사라짐 → 물체 아님(버림)', 'PUT_BACK': '제자리에 다시 놓음', 'RELOCATED': '옮김(같은 물건이 다른 자리)',
           'MERGED': '물체 조각 합침', 'RELOC_HOLD': '옮김 확인까지 판정 보류', 'TRIGGER': '판정 시작', 'RETRACTED': '판정 정정',
           'OWNER_FALLBACK': '주인 다시 찾음', 'CAMERA_FAULT': '카메라 이상', 'CAMERA_OK': '카메라 정상'}


class LivePipeline(Pipeline):
    """실시간용: 판정 · 주인 쪽 미리 계산(VLM · 관절 · 재식별)을 별도 스레드에서 → 영상이 멈추지 않음"""
    _busy = False
    _pose_shared = None
    _dlock = threading.Lock()

    def _decide(self, o, t):
        # 판정은 물체 하나에 한 번만: 메인 루프가 _check_trigger 안에 있는 동안 판정 스레드가 끝나도 두 번째 판정을 시작하지 않음
        with LivePipeline._dlock:
            if self._busy or o.taken is None or o.taken.get('decided') or self.pending is not o:
                return
            self._busy = True

        def work():
            try:
                Pipeline._decide(self, o, t)
            except Exception as e:  # noqa — 판정이 멈춰 화면이 그대로 남지 않게: 오류 판정으로 끝냄(데모는 근거 없음 → 빨강)
                print('[live] 판정 오류:', repr(e)[:160], flush=True)
                tk = o.taken or {}
                tk['decided'] = True
                self.pending = None
                self.decision = {'answer': 'UNKNOWN', 'route': 'error', 't_take': tk.get('t_take'), 'owner': o.owner,
                                 'taker': tk.get('taker'), 'error': repr(e)[:120]}
            finally:
                self._busy = False
        threading.Thread(target=work, daemon=True).start()

    def _owner_pre(self, o, t):
        threading.Thread(target=lambda: Pipeline._owner_pre(self, o, t), daemon=True).start()

    def ev(self, t, kind, **kw):
        # 데모: 물체 · 주인 · 가져감 흐름을 터미널에 글자로 찍음 (판정이 안 나올 때 어디서 멈췄는지 보기 위해, 사진 없음)
        e = Pipeline.ev(self, t, kind, **kw)
        if EV_SHOW and kind in EV_TEXT:
            info = ' '.join(f'{k}={v}' for k, v in kw.items() if k in ('obj', 'owner', 'taker', 'why', 'cand', 't_take', 'box', 'via', 'to'))
            print(f'[ev {t:6.1f}s] {EV_TEXT[kind]} {info}', flush=True)
        return e

    def _get_pose(self):
        # 관절 모델은 다시 준비(rearm)해도 한 번만 불러 같이 씀 (판정 순간 로딩 지연 없음)
        if LivePipeline._pose_shared is None:
            LivePipeline._pose_shared = Pipeline._get_pose(self)
        self._pose = LivePipeline._pose_shared
        return self._pose


class Replay:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.n_src = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.t0, self.idx, self.done, self.cur = None, -1, False, None

    def isOpened(self):
        return self.cap.isOpened()

    def get(self, p):
        return self.cap.get(p)

    def read(self):
        if self.t0 is None:
            self.t0 = time.time()
        want = int((time.time() - self.t0) * self.fps)
        if want >= self.n_src:
            self.done = True
            return False, None
        if want <= self.idx:
            time.sleep(max(0.0, (self.idx + 1) / self.fps - (time.time() - self.t0)))
            want = self.idx + 1
        while self.idx < want:
            if not self.cap.grab():
                self.done = True
                return False, None
            self.idx += 1
        ok, self.cur = self.cap.retrieve()
        return ok, self.cur

    def release(self):
        self.cap.release()


def four_lines(r, n):
    """교수님 예시와 같은 형식 (pipeline.py의 why_text가 있으면 그대로 사용)"""
    try:
        import pipeline as pl
        why = pl.why_text(r, None)
    except Exception:  # noqa
        why = r.get('route', '')
    out = [f"[live#{n}] {r.get('answer', '?'):7} | {why} | VLM {round(r.get('t_ms', {}).get('vlm', 0) / 1000, 1)}s"]
    sp = {tr['id']: tr['t'] for tr in r.get('tracks', [])}
    parts = []
    if r.get('owner') in sp:
        parts.append(f"주인 {sp[r['owner']][0]}-{sp[r['owner']][1]}s")
    if r.get('taker') in sp and r.get('taker') != r.get('owner'):
        parts.append(f"두 번째 사람 {sp[r['taker']][0]}-{sp[r['taker']][1]}s")
    parts.append(f"물건 사라진 시각 {r['t_take']}s" if r.get('t_take') is not None else '물건 그대로')
    if r.get('e2e_s') is not None:
        parts.append(f"E2E {r['e2e_s']}s")
    out.append('    ' + ' | '.join(parts))
    extra = {k: r.get(k) for k in ('route', 'light') if r.get(k) is not None}
    if r.get('reid'):
        extra['reid_ratio'] = r['reid'].get('ratio')
    if r.get('card'):
        extra['card'] = (r['card'] or {}).get('slots')
    out.append('    ' + json.dumps(extra, ensure_ascii=False))
    return '\n'.join(out)


# ------------------------------------------------------------------ 데모 화면
GREEN, RED, GRAY = (54, 138, 19), (0, 0, 215), (90, 90, 90)          # BGR
VCOL = {'THEFT': RED, 'SAFE': GREEN, 'OWNER': GREEN, 'WAIT': GRAY}
STATUS = {'EMPTY': 'READY - watching', 'PLACED': 'OBJECT PLACED - owner nearby', 'OWNER_AWAY': 'OWNER AWAY - guarding the object',
          'TAKEN': 'OBJECT TAKEN - checking who took it', 'DONE': 'DECIDED'}
cfg_now = None


def binary_answer(r):
    """데모는 빨강/초록 둘 중 하나만: UNKNOWN을 근거대로 나눈다 (공지: 화면만 보고 바로 알 수 있어야 함)"""
    ans = r.get('answer')
    if ans in ('THEFT', 'OWNER'):
        return ans, None
    c = cfg_now or {}
    if r.get('light') is not None:
        fused = bool(r.get('reid')) and not (r.get('reid') or {}).get('skipped')
        lo = c.get('lo', 0.45) if (fused or c.get('lo_color') is None) else c['lo_color']
        mid = (lo + c.get('hi', 0.65)) / 2
        return ('THEFT' if r['light'] >= mid else 'OWNER'), f'{ans}->light {r["light"]:.2f} vs {mid:.2f}'
    if r.get('owner') is not None and r.get('owner') == r.get('taker'):
        return 'OWNER', f'{ans}->same track'
    return 'THEFT', f'{ans}->no evidence (alert)'


def route_label(r, why_bin):
    """공지 가산점 기준의 판정 경로 이름: 바로 결론 / 상위 판정 / 보류"""
    rt = r.get('route') or ''
    if why_bin:
        return '판정 경로: 보류 → ' + ('경량 결과' if '->light' in why_bin else '같은 트랙' if 'same track' in why_bin else '경보')
    if rt.startswith('card'):
        return '판정 경로: 상위 판정 (옷차림 카드)'
    if rt == 'relocated':
        return '판정 경로: 바로 결론 (옮김)'
    return '판정 경로: 바로 결론 (경량)'


def obj_info(pipe, r, tk):
    """판정한 물체 정보 (진단용, 글자만): 화면 좌표 상자 · 크기 · 놓인 시각 · 반출자 상자와 물체 상자의 가장 가까운 거리(사람 키로 나눔)"""
    try:
        import core as _c
        ob = next((o for o in pipe.scene.objs if o.id == r.get('obj')), None)
        if ob is None:
            return None
        b = (ob.box / pipe.scene.sx).astype(int).tolist()
        d = None
        tko = ob.taken or {}
        if tk is not None:
            lo_, hi_ = tko.get('last_present', -1e9) - 0.5, tko.get('first_missing', 1e9) + 1.0
            ds = [_c.box_dist(hb, b) / max(1.0, hb[3] - hb[1]) for th, hb in tk.hist if lo_ <= th <= hi_]
            d = round(min(ds), 2) if ds else None
        return {'id': ob.id, 'box': b, 'wh': [b[2] - b[0], b[3] - b[1]], 't_placed': round(getattr(ob, 't_placed', -1), 2),
                'taker_d': d, 'n_objs': len(pipe.scene.objs)}
    except Exception as e:  # noqa
        return {'error': repr(e)[:80]}


def demo_frame(pipe, frame, ui):
    """데모 영상: 장면을 가리지 않게 — 사람 · 물체 상자와 얇은 판정 색 테두리, 왼쪽 아래 작은 판정 글자만 (큰 판정 띠는 페이지가 그림)"""
    img = frame.copy()
    H, W = img.shape[:2]
    sx = pipe.scene.sx
    o0 = next(iter(pipe.scene.objs), None)
    for tr in pipe.tracker.alive():
        x1, y1, x2, y2 = map(int, tr.box)
        col, tag = (0, 200, 0), f'ID{tr.id}'
        if o0 is not None and o0.owner == tr.id:
            col, tag = (255, 160, 0), f'ID{tr.id} OWNER'
        if o0 is not None and o0.taken and o0.taken.get('taker') == tr.id:
            col, tag = (0, 0, 255), f'ID{tr.id} TAKER'
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, tag, (x1 + 4, max(18, y1 + 20) if y1 < 24 else y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    for o in pipe.scene.objs:
        b = (o.box / sx).astype(int)
        col = {'present': (0, 255, 255), 'occluded': (128, 128, 128), 'missing': (0, 0, 255), 'changed': (0, 128, 255)}.get(o.status, (255, 255, 255))
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, 2)
        cv2.putText(img, f'OBJ{o.id} {o.status}', (b[0], min(H - 8, b[3] + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    lb = ui.get('box')
    if lb:
        x1, y1, x2, y2 = lb
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(img, 'GONE', (x1 + 4, max(20, y1 - 8)), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    col = VCOL.get(ui['verdict'], GRAY)
    t = max(5, W // 220)
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), col, t)
    (tw, th), _ = cv2.getTextSize(ui['title'], cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)
    cv2.rectangle(img, (t, H - t - th - 18), (t + tw + 20, H - t), col, -1)
    cv2.putText(img, ui['title'], (t + 10, H - t - 9), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    return img


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Theft Detection - Team 12</title>
<style>
html,body{margin:0;height:100%;background:#0e0e0e;color:#fff;font-family:Arial,Helvetica,sans-serif;overflow:hidden}
#ban{height:11vh;display:flex;align-items:center;justify-content:space-between;padding:0 2.5vw;box-sizing:border-box;background:#5a5a5a}
#t{font-weight:900;font-size:8.5vh;line-height:1;letter-spacing:.03em}
#info{text-align:right;max-width:62vw}
#s{font-size:3vh;font-weight:700}
#st{font-size:2vh;opacity:.85;margin-top:.5vh;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#wrap{height:89vh;display:flex;align-items:center;justify-content:center;box-sizing:border-box;padding:1vh}
#v{border:.7vh solid #5a5a5a;box-sizing:border-box;background:#000}
</style></head><body>
<div id="ban"><div id="t">CONNECTING</div><div id="info"><div id="s"></div><div id="st"></div></div></div>
<div id="wrap"><canvas id="v" width="1280" height="720"></canvas></div>
<script>
const C={THEFT:'#d70000',SAFE:'#138a36',OWNER:'#138a36',WAIT:'#5a5a5a'};
const B=document.getElementById('ban'),T=document.getElementById('t'),S=document.getElementById('s'),ST=document.getElementById('st');
const V=document.getElementById('v'),X=V.getContext('2d');let n=0;
function frame(){const im=new Image();
 im.onload=()=>{if(V.width!==im.naturalWidth||!V.style.width){V.width=im.naturalWidth;V.height=im.naturalHeight;fit();}X.drawImage(im,0,0);setTimeout(frame,30);};
 im.onerror=()=>setTimeout(frame,700);im.src='/frame.jpg?'+(n++);}
function fit(){const w=document.getElementById('wrap'),k=Math.min((w.clientWidth-20)/V.width,(w.clientHeight-20)/V.height);
 V.style.width=Math.floor(V.width*k)+'px';V.style.height=Math.floor(V.height*k)+'px';}
window.addEventListener('resize',fit);
function paint(c,t,s,st){B.style.background=c;V.style.borderColor=c;T.textContent=t;S.textContent=s;ST.textContent=st;}
async function poll(){
 try{const r=await fetch('/state?'+Date.now(),{cache:'no-store'});const d=await r.json();paint(C[d.verdict]||'#5a5a5a',d.title,d.sub||'',d.status||'');}
 catch(e){paint('#5a5a5a','RESTARTING','','waiting for the board');}
 setTimeout(poll,200);}
fit();frame();poll();
</script></body></html>"""


def start_server_detached(url, log_path):
    """데모: llama-server를 이 프로그램과 따로(세션 분리) 띄워 계속 켜 둠 → 시나리오 사이 재실행이 빠름"""
    import pipeline as pl
    from experiments import SERVER_CMD, SERVER_CMD_COMPAT
    print('[demo] llama-server 시작 (모델 로딩, 처음 한 번만)…', flush=True)
    cmd = SERVER_CMD
    kw = dict(shell=True, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    p = subprocess.Popen(cmd, stdout=open(log_path, 'a'), **kw)
    for _ in range(180):
        time.sleep(0.5)
        if pl.server_ok(url):
            print('[demo] llama-server 준비 (계속 켜 둠 · 끄기: pkill -f llama-server)', flush=True)
            return True
        if p.poll() is not None:
            if cmd == SERVER_CMD_COMPAT:
                break                                  # 둘 다 바로 끝남 (llama-server 없음 등)
            cmd = SERVER_CMD_COMPAT
            p = subprocess.Popen(cmd, stdout=open(log_path, 'a'), **kw)
    print('[demo] [경고] llama-server가 뜨지 않음 → VLM 칸 없이 (판정은 경량 결과로)', flush=True)
    return False


def warmup(vlm):
    """첫 판정이 느려지지 않게 모델을 미리 한 번씩 돌림 (회색 합성 이미지 — 사진 없음)"""
    t0 = time.time()
    gray = np.full((256, 128, 3), 128, np.uint8)
    gray[40:140, 30:98] = (60, 90, 160)
    done = []
    try:
        if getattr(Pipeline, '_reid_shared', None) is not None:
            Pipeline._reid_shared(gray)
            done.append('reid')
    except Exception as e:  # noqa
        print('[demo] 재식별 예열 실패(무시):', repr(e)[:80])
    try:
        pose = LivePipeline(cfg_now, None, None, 1280, 720)._get_pose()
        if pose:
            pose(gray)
            done.append('pose')
    except Exception as e:  # noqa
        print('[demo] 관절 예열 실패(무시):', repr(e)[:80])
    if vlm is not None:
        try:
            p, _ = vlm.ask_yes(gray, 'Is the person carrying a bag? Answer yes or no.', timeout=30.0)
            done.append('vlm' if p is not None else 'vlm(?)')
        except Exception as e:  # noqa
            print('[demo] VLM 예열 실패(무시):', repr(e)[:80])
    print(f"[demo] 예열 {'·'.join(done) or '-'} ({time.time() - t0:.1f}s)", flush=True)


def n_persons(det, frame, conf):
    d0 = det(frame)
    sc = np.asarray(d0['scores'])
    if not len(sc):
        return 0
    keep = sc >= conf
    cl = d0.get('cls')
    if cl is not None and len(cl):
        keep &= np.asarray(cl) == 0
    return int(keep.sum())


def main():
    global cfg_now
    over = parse_set(a.set)
    over['mode'] = a.mode
    over.setdefault('upper_async', True)           # 상위 판정 미리 계산도 스레드로
    if a.demo:
        over.setdefault('vlm_fail', 'light')       # 데모: VLM이 실패해도 보류(UNKNOWN) 대신 경량 결과로 빨강/초록
        over.setdefault('decide_max', 10.0)        # 데모: 판정 시간은 'B가 화면을 떠난 때'부터 재므로 반출자가 화면에 있으면 기다림 (4 s 마감은 오프라인 제약용).
                                                   #   물건을 들고 4초 넘게 머물다 옆에 내려놓는 '옮김'에서 빨강이 잠깐 떴다가 초록으로 바뀌는 일을 막음 · 10 s는 트랙이 안 끊기는 경우의 안전 마감
    cfg = cfg_with(**over)
    cfg_now = cfg
    if not a.no_preset and not a.replay:
        try:
            import camctl
            if a.demo and os.path.exists(DEMO_PRESET):
                with open(DEMO_PRESET) as f:
                    camctl.apply_preset(preset=json.load(f), verbose=False)
                print(f'[live] 카메라 설정 적용: {DEMO_PRESET} (--calibrate 값, 매번 같음)')
            else:
                camctl.apply_preset(verbose=False)
                print('[live] 카메라 고정 설정(화이트밸런스 · 노출) 적용' + (' — 데모 장소에서 --calibrate 를 먼저 한 번 하세요' if a.demo else ''))
        except Exception as e:  # noqa
            print('[live] 카메라 설정 실패(무시):', e)
    if cfg.get('bag_det'):
        det = Detector(a.backend, conf=min(cfg['det_conf'], cfg.get('bag_conf', 0.25)), classes=(0,) + tuple(cfg.get('bag_classes') or ()))
    else:
        det = Detector(a.backend, conf=cfg['det_conf'])
    vlm, srv = None, None
    os.makedirs('live_results', exist_ok=True)
    if a.mode != 'B1':
        import pipeline as pl
        if not pl.server_ok(a.vlm_url):
            if a.demo:
                start_server_detached(a.vlm_url, os.path.join('live_results', 'llama_server.log'))
            else:
                srv = pl.start_server(a.vlm_url, os.path.join('live_results', 'llama_server.log'))
        from vlm import VLM
        vlm = VLM(a.vlm_url)
        if not vlm.ok():
            print('[live] [경고] VLM 서버 없음 → VLM 칸은 실패 처리' + (' (데모: 경량 결과로 판정)' if a.demo else ' (관절 칸 + 경량, 애매하면 UNKNOWN)'))
            vlm = None
    if cfg.get('reid'):
        t0 = time.time()
        try:
            from reid import ReID
            Pipeline._reid_shared = ReID(cfg.get('reid_backend', 'auto'))
            print(f"[live] 재식별 모델 준비 ({Pipeline._reid_shared.backend_name}, {time.time() - t0:.1f}s)")
        except Exception as e:  # noqa
            print('[live] 재식별 모델 없음 → 색 경량만:', repr(e)[:100])
    if a.demo:
        warmup(vlm)
    cap = Replay(a.replay) if a.replay else open_cam()
    if not cap.isOpened():
        sys.exit('[오류] 카메라를 열 수 없습니다 (--cam 번호 확인, 다른 프로그램이 쓰는 중인지 확인)')
    from yolo_stream import Stream
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    blank = cv2.imencode('.jpg', np.zeros((H, W, 3), np.uint8))[1].tobytes()
    ui = {'verdict': 'WAIT', 'title': 'STARTING', 'sub': '', 'status': 'loading', 'boot': time.time()}
    holder = {'jpg': blank}
    routes = {'/state': lambda p: ('application/json', json.dumps(ui).encode()),
              '/frame.jpg': lambda p: ('image/jpeg', holder['jpg'] or blank)}
    if a.demo:
        routes['/'] = lambda p: ('text/html; charset=utf-8', PAGE.encode())
    st = Stream(a.port, extra_routes=routes)
    logp = os.path.join('live_results', time.strftime('live_%m%d_%H%M%S.jsonl'))
    print(f'[live] 모드 {a.mode}{" · 데모" if a.demo else ""} · 코드 {CODE} · 브라우저 http://192.168.55.1:{a.port} · 결과 {os.path.join(CODE, logp)}')
    print('[live] 화면에 아무도 없을 때 기준 화면을 잡습니다' + (' (사람이 보이면 기다림)' if a.demo else ' — 처음 2초는 비워 주세요') + '. 종료 Ctrl+C')
    pipe = LivePipeline(cfg, det, vlm, W, H)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *x: stop.set())
    signal.signal(signal.SIGTERM, lambda *x: stop.set())
    t_start, n, fps_ema, t_prev, t0_pipe = time.time(), 0, 0.0, time.time(), 0.0
    n_proc, empty_since, n_dec, shown, last = 0, None, 0, None, None
    wait_since, latched, gate_on, ready_said, person_t, person_hits = 0.0, None, a.demo, False, None, 0
    writer = None
    while not stop.is_set():
        ok, frame = cap.read()
        if not ok:
            if a.replay and cap.done:
                break
            continue
        n += 1
        t = time.time() - t_start
        if a.seconds and t > a.seconds:
            break
        if gate_on and pipe.scene.ref is None and (n % 2 == 0 or a.replay):
            # 데모: 기준 화면은 사람이 없는 프레임으로만 (사람이 보이면 처음부터 다시 모음). 오래 계속 보이면(--empty-wait) 그냥 잡음
            if n_persons(det, frame, cfg['det_conf']):
                person_t = t
                person_hits += 1
                if latched is not None and latched.get('until_person') and person_hits >= 3:
                    latched = None                      # 다음 시나리오 사람이 나타남(연속 3번 검출) → 지난 판정 띠를 내림
                if t - wait_since < a.empty_wait:
                    pipe = LivePipeline(cfg, det, vlm, W, H)
                    t0_pipe = t
                else:
                    gate_on = False
                    print(f'[demo] 사람이 {a.empty_wait:.0f}초 넘게 계속 보여 그대로 기준 화면을 잡음 (가능하면 비운 뒤 재실행)', flush=True)
            elif person_t is None or t - person_t > 0.5:
                person_hits = 0
        if n % cfg['stride'] == 0 or a.replay:
            pipe.step(frame, t - t0_pipe)
            n_proc += 1
        if pipe.scene.ref is not None and not ready_said:
            ready_said = True
            print(f'[live] 기준 화면 준비 → READY ({t:.1f}s)', flush=True)
        if latched is not None and latched.get('until_person') and pipe.scene.ref is not None \
                and any(tr.t_last - tr.t_first >= 0.7 for tr in pipe.tracker.alive()):
            latched = None                              # 새 기준 화면 뒤 사람이 0.7초 넘게 보임 = 다음 시나리오 시작 (한 프레임 오검출로는 내리지 않음)
        d = pipe.decision
        if d is not None and not pipe._busy and d is not shown:
            shown = d
            n_dec += 1
            r = dict(d)
            r['tracks'] = [{'id': tr.id, 't': [round(tr.t_first, 2), round(tr.t_last, 2)]} for tr in pipe.tracker.tracks]
            r['t_ms'] = dict(pipe.t_ms)
            print(four_lines(r, n_dec), flush=True)
            ans, why_bin = binary_answer(r) if a.demo else (r.get('answer'), None)
            tk = pipe.tracker.get(r.get('taker')) if r.get('taker') is not None else None
            b_gone = None if tk is None or tk.alive else round(t - t0_pipe - tk.t_last, 1)
            keep = {k: r.get(k) for k in ('answer', 't_take', 'route', 'light', 'e2e_s', 'owner', 'taker')}
            keep['trigger'] = (r.get('stage') or {}).get('trigger')
            ob_info = obj_info(pipe, r, tk)                 # 사라졌다고 본 물체: 위치 · 크기 · 놓인 시각 · 반출자가 얼마나 가까이 왔나 (글자만)
            keep['obj'] = ob_info
            keep.update(wall=time.strftime('%H:%M:%S'), n=n_dec, mode=a.mode, vlm_calls=pipe.vlm_calls, shown=ans, binary=why_bin,
                        b_exit_to_alert_s=b_gone, reid=(r.get('reid') or {}).get('ratio'), card=(r.get('card') or {}).get('slots'), fps=round(fps_ema, 1))
            with open(logp, 'a') as f:
                f.write(json.dumps(keep, ensure_ascii=False) + '\n')
            last = keep
            if a.demo:
                if ans == 'THEFT':
                    sub = (f'B left -> alert {b_gone:.1f} s' if b_gone is not None else 'taker still in view') + f'   (object gone at {r.get("t_take")} s)'
                    latched = {'verdict': 'THEFT', 'title': 'THEFT!', 'sub': sub, 'box': (ob_info or {}).get('box')}
                else:
                    sub = 'object moved / no theft' if r.get('route') == 'relocated' or r.get('t_take') is None else 'owner took it back'
                    latched = {'verdict': 'OWNER', 'title': 'OWNER', 'sub': sub, 'box': (ob_info or {}).get('box')}
                latched['sub'] += '   ·   ' + route_label(r, why_bin)
                print(f"[demo] ★ 화면: {latched['title']}  {latched['sub']}" + (f'  [{why_bin}]' if why_bin else ''), flush=True)
                if ob_info:
                    print(f"[demo]   사라진 물체 OBJ{ob_info['id']}: 위치 {ob_info['box']} · 크기 {ob_info['wh']} · 놓인 시각 {ob_info['t_placed']}s"
                          f" · 반출자가 가장 가까이 온 거리 {ob_info['taker_d']} (사람 키 기준, 0 = 닿음) · 같은 때 보인 물체 {ob_info['n_objs']}개", flush=True)
        if a.rearm and pipe.decision is not None and not pipe._busy:
            if len(pipe.last_boxes) == 0:
                empty_since = empty_since or t
                if t - empty_since >= a.rearm:
                    pipe = LivePipeline(cfg, det, vlm, W, H)
                    t0_pipe, empty_since, shown, wait_since, gate_on, ready_said = t, None, None, t, a.demo, False
                    if latched is not None:
                        latched['until_person'] = True  # 판정 띠는 다음 사람이 나타날 때까지 그대로
                    print('[live] 새 기준 화면으로 다시 준비 (화면에 아무도 없음)', flush=True)
            else:
                empty_since = None
        now = time.time()
        fps_ema = 0.9 * fps_ema + 0.1 / max(1e-3, now - t_prev) if fps_ema else 1 / max(1e-3, now - t_prev)
        t_prev = now
        img = frame if a.demo else pipe.overlay(frame, fps_ema)
        d = pipe.decision
        if a.demo:
            ready = pipe.scene.ref is not None
            dbg = f'   | FSM {pipe.state}  t {pipe.t_now:5.1f}s  YOLO {pipe.n_yolo}  VLM {pipe.vlm_calls}  {fps_ema:4.1f} fps'
            if latched is not None:
                ui.update(verdict=latched['verdict'], title=latched['title'], sub=latched['sub'], box=latched.get('box'))
                stat = ('READY for next scenario' if ready else 'preparing for next scenario') if latched.get('until_person') else 'DECIDED'
            elif not ready:
                ui.update(verdict='WAIT', title='WAIT', sub='keep the scene empty - taking background', box=None)
                stat = 'person in view - waiting for an empty scene' if person_t is not None and t - person_t < 1.0 else 'taking background (2 s)'
            else:
                ui.update(verdict='SAFE', title='SAFE', sub='no theft', box=None)
                stat = 'OBJECT TAKEN - waiting for the taker to leave / checking' if pipe.pending is not None else STATUS.get(pipe.state, pipe.state)
            ui['status'] = stat + dbg
            img = demo_frame(pipe, frame, ui)
        else:
            if d and d.get('answer') == 'THEFT':
                cv2.rectangle(img, (0, img.shape[0] - 70), (img.shape[1], img.shape[0]), (0, 0, 255), -1)
                cv2.putText(img, f"THEFT ALERT  t_take={d.get('t_take')}s  E2E={d.get('e2e_s')}s", (20, img.shape[0] - 22), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            elif d and d.get('answer') in ('OWNER', 'UNKNOWN'):
                cv2.rectangle(img, (0, img.shape[0] - 70), (img.shape[1], img.shape[0]), (0, 140, 0) if d['answer'] == 'OWNER' else (0, 140, 200), -1)
                cv2.putText(img, f"{d['answer']}  ({d.get('route')})", (20, img.shape[0] - 22), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            elif last is not None:
                cv2.putText(img, f"last: {last['answer']} t={last['t_take']}", (10, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            ans0 = (d or {}).get('answer')
            ui.update(verdict=ans0 if ans0 in ('THEFT', 'OWNER') else 'SAFE', title=ans0 or 'SAFE', sub='', status=STATUS.get(pipe.state, pipe.state))
        jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
        holder['jpg'] = jpg
        st.push(jpg)
        if a.save:
            if writer is None:
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*'mp4v'), 15, (img.shape[1], img.shape[0]))
            if n % 2 == 0:
                writer.write(img)
    cap.release()
    if writer:
        writer.release()
    dur = time.time() - t_start
    print(f'[live] 끝: {dur:.0f}s · 받은 프레임 {n} · 처리 {n_proc} ({n_proc / max(1e-3, dur):.1f} fps) · 판정 {n_dec}번 → {os.path.join(CODE, logp)}')
    if pipe.decision is None:
        res = pipe.finish()
        print('[live] 마지막 장면:', {k: res.get(k) for k in ('answer', 't_take', 'route')})
    if srv is not None:
        srv.terminate()
        print('[live] llama-server 종료')


if __name__ == '__main__':
    main()
