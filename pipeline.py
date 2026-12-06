# -*- coding: utf-8 -*-
"""
도난 감지 E2E 실행 (교수님 Week 14 「최종 프로젝트 예시」 출력 형식)

  python3 pipeline.py samples/*.mp4                            # P(애매할 때만 VLM) — 우리 방법
  python3 pipeline.py samples/*.mp4 --mode B3                  # 반출 때 항상 VLM
  python3 pipeline.py samples/*.mp4 --labels samples/labels.csv   # 정답과 비교 · 정확도 출력
  python3 pipeline.py samples/*.mp4 --no-strip                 # 핵심 장면 띠 이미지 저장 안 함

출력: 클립마다 판정 · 근거 · 시간 / results/results.csv / results/strips/<clip>.jpg (empty · person 1 · object placed · person 2 · after)
VLM이 필요한 모드인데 llama-server가 꺼져 있으면 켜고, 끝나면 끈다.
"""
import argparse, csv, glob, json, os, re, subprocess, sys, time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core import cfg_with  # noqa: E402
from run_clips import run_clip, parse_set, PowerLog  # noqa: E402

NAMES = {'upper_dE': 'top_color', 'upper_bh': 'top_color_mix', 'lower_dE': 'bottom_color', 'lower_bh': 'bottom_color_mix',
         'tex': 'top_pattern', 'sleeve': 'sleeve', 'hat': 'hat',
         'u_ksL': 'top_brightness', 'u_ksC': 'top_color', 'u_qbh': 'top_color_mix', 'u_dE': 'top_color',
         'l_ksL': 'bottom_brightness', 'l_ksC': 'bottom_color', 'l_qbh': 'bottom_color_mix', 'l_dE': 'bottom_color'}


def server_ok(url):
    import urllib.request
    try:
        with urllib.request.urlopen(url + '/health', timeout=3) as r:
            return r.status == 200
    except Exception:  # noqa
        return False


def start_server(url, log_path):
    from experiments import SERVER_CMD, SERVER_CMD_COMPAT
    print('>>> llama-server 시작 (모델 로딩)…', flush=True)
    cmd = SERVER_CMD
    p = subprocess.Popen(cmd, shell=True, stdout=open(log_path, 'w'), stderr=subprocess.STDOUT)
    for _ in range(120):
        time.sleep(0.5)
        if server_ok(url):
            print('>>> 서버 준비 완료', flush=True)
            return p
        if p.poll() is not None and cmd != SERVER_CMD_COMPAT:      # 옵션을 모르는 옛 버전이면 옵션 없이 한 번 더
            cmd = SERVER_CMD_COMPAT
            p = subprocess.Popen(cmd, shell=True, stdout=open(log_path, 'a'), stderr=subprocess.STDOUT)
    print('>>> [경고] 서버가 뜨지 않음 → 애매한 경우는 경량 결과로 fallback', flush=True)
    return p


def server_peak_mb(proc):
    """llama-server 프로세스의 최대 상주 메모리(VmHWM)"""
    pids = [proc.pid] if proc else []
    if not pids:
        try:
            pids = [int(x) for x in subprocess.run(['pgrep', '-f', 'llama-server'], capture_output=True, text=True).stdout.split()]
        except Exception:  # noqa
            pids = []
    best = None
    for pid in pids:
        try:
            m = re.search(r'VmHWM:\s+(\d+) kB', open(f'/proc/{pid}/status').read())
            if m:
                best = max(best or 0, int(m.group(1)) // 1024)
        except Exception:  # noqa
            pass
    return best


class LazyVLM:
    """--vlm-lazy: 상위 판정이 처음 필요할 때 llama-server를 켠다 → VLM이 필요 없는 클립만 돌 때는 메모리 최대치가 약 1.7 GB 낮다
    (대신 첫 호출에 모델 로딩 시간이 더해진다 — 판정 지연과 메모리의 맞바꿈)"""

    def __init__(self, url, log_path):
        self.url, self.log_path, self.proc, self.real = url, log_path, None, None

    def _get(self):
        if self.real is None:
            if not server_ok(self.url):
                self.proc = start_server(self.url, self.log_path)
            from vlm import VLM
            self.real = VLM(self.url)
        return self.real

    def same_clothes(self, *a, **k):
        return self._get().same_clothes(*a, **k)

    def attributes(self, *a, **k):
        return self._get().attributes(*a, **k)

    def yes_prob(self, *a, **k):
        return self._get().yes_prob(*a, **k)

    def ask_yes(self, *a, **k):
        return self._get().ask_yes(*a, **k)


SLOT_KO = {'sleeve': '소매', 'scarf': '머플러', 'bag': '가방'}


def person_cards(r):
    """v8 옷차림 카드 (교수님 예시의 사람별 속성 줄): 경량 속성 + 상태 칸 값"""
    o, t = dict(r.get('owner_light') or {}), dict(r.get('taker_light') or {})
    cd = (r.get('card') or {}).get('detail') or {}
    sm = (cd.get('sleeve') or {}).get('sleeve_med')
    if sm:
        st = lambda v: 'bare' if v >= 0.30 else ('covered' if v <= 0.15 else 'unclear')  # noqa: E731
        o['forearm'], t['forearm'] = st(sm[0]), st(sm[1])
        o.pop('sleeve', None); t.pop('sleeve', None)          # 경량의 대략적 소매 추정 대신 관절로 본 팔뚝 상태만 (헷갈리지 않게)
    for q, key in (('scarf', 'scarf_p'), ('bag', 'bag_p'), ('sleeve', 'bare_arm_p')):
        m = (cd.get(q) or {}).get('med')
        if m:
            o[key], t[key] = m[0], m[1]
    return o, t


def card_text(r):
    cd = r.get('card') or {}
    det, slots = cd.get('detail') or {}, cd.get('slots') or {}
    if r.get('route') == 'card':
        parts = []
        for q in cd.get('differ', []):
            if q == 'sleeve' and (det.get('sleeve') or {}).get('sleeve_med'):
                mo, mt = det['sleeve']['sleeve_med']
                parts.append(f'소매(팔뚝 맨살 비율 주인 {mo} → 가져간 사람 {mt})')
            elif (det.get(q) or {}).get('med'):
                mo, mt = det[q]['med']
                parts.append(f'{SLOT_KO.get(q, q)}(주인 {mo} → 가져간 사람 {mt})')
            else:
                parts.append(SLOT_KO.get(q, q))
        return '상태 카드: 다른 칸 — ' + ', '.join(parts)
    seen = [SLOT_KO.get(q, q) for q, v in slots.items() if v == 'same']
    skip = [SLOT_KO.get(q, q) for q, v in slots.items() if v in ('deadline', 'unknown', 'no_vlm', 'vlm_fail')]
    moot = [SLOT_KO.get(q, q) for q, v in slots.items() if v == 'moot']
    s = '상태 카드: ' + ('·'.join(seen) + ' 같음' if seen else '확인한 칸 없음') + (f" ({'·'.join(skip)} 못 봄)" if skip else '') \
        + (f" ({'·'.join(moot)}: 경량이 이미 THEFT 쪽이라 안 물음)" if moot else '')
    if r.get('route') == 'card_failsafe':
        return s + f" · 경량 {r.get('light')} 애매 → 보류"
    return s + f" → 경량 {r.get('light')}: " + ('다른 옷' if r['answer'] == 'THEFT' else '같은 옷')


def why_text(r, model):
    if r.get('route') in ('no_take', 'no_object'):
        if any(e.get('event') == 'RELOCATED' for e in r.get('events', [])):
            return '물건을 옮겨 놓음(같은 물건이 화면 안에 다시 놓임) → 가져간 사람 없음'
        return '물건을 가져간 사람 없음'
    if r.get('route') == 'relocated':
        was = (r.get('retracted') or {}).get('answer')
        return '같은 물건이 화면 안에 다시 놓임 → 옮긴 것' + (f' (처음 판정 {was} → 정정)' if was else '')
    if r.get('route') == 'no_evidence':
        return '사람 특징 부족 → 보류'
    if r.get('route') in ('card', 'card_same', 'card_failsafe'):
        return card_text(r)
    if r.get('route') == 'camera_fault':
        f = r.get('fault') or ['?', '?']
        return f'카메라 고장 구간({f[0]}–{f[1]}s)에 물건이 사라짐 → 보류 (fail-safe)'
    if r.get('route', '').startswith('vlm') and 'strong' in (r.get('vlm') or {}):      # attr: 속성 비교
        v = r['vlm']
        diff = [x.split(':')[0] for x in v.get('strong', [])]
        return ('속성 비교 → 다른 항목: ' + ', '.join(diff)) if diff else ('속성 비교 → 옷 속성 일치' + (' (약한 차이: ' + ', '.join(v['weak']) + ')' if v.get('weak') else ''))
    if r.get('route') == 'parts':
        pc = r.get('parts') or {}
        mo, mt = (pc.get('sleeve_med') or [None, None])
        if pc.get('sleeve_differ'):
            return f"부위 체크: 소매 상태 다름 (팔뚝 맨살 비율 주인 {mo} → 가져간 사람 {mt})"
        diffs = [f"{q} 주인 {v['med'][0]} → 가져간 사람 {v['med'][1]}" for q, v in (pc.get('attr') or {}).items() if v.get('differ')]
        return '부위 체크(VLM 부위 질문): ' + ', '.join(diffs) + ' — 차림이 다름'
    if r.get('route') == 'upper_owner':
        pc = r.get('parts') or {}
        seen = ['소매'] if pc.get('sleeve_med') else []
        seen += [{'scarf': '머플러', 'bag': '가방', 'sleeve': '소매(VLM)'}.get(q, q) for q, v in (pc.get('attr') or {}).items() if v.get('med')]
        return '경량: 옷 특징 일치 → 상위 판정(부위 체크: ' + (', '.join(seen) if seen else '확인 불가') + ')도 차이 없음'
    v = r.get('vlm') or {}
    if v.get('judge') == 'vote':
        kor = {'THEFT': '다른 옷', 'OWNER': '같은 옷', None: '실패'}
        vt = v['votes']
        s = f"다수결: 경량 {kor[vt['light']]}쪽({v['light']:.2f}) · VLM {kor.get(vt['vlm'], '실패')} · 임베딩 {kor.get(vt['emb'], '실패')}"
        if r['route'] == 'vote':
            return s + f" → {'다른 옷' if r['answer'] == 'THEFT' else '같은 옷'}"
        return s + (' → 보류' if r['answer'] == 'UNKNOWN' else ' → 의견이 갈려 경량 결과로 결정')
    if v.get('error') == 'unreliable':
        return f"상위 판정({v.get('judge')}) 보정 결과 믿을 수 없음 → " + ('보류' if r['answer'] == 'UNKNOWN' else '경량 결과로 결정')
    if v.get('judge') in ('vlm', 'emb') and 'value' in v:          # v6 상위 판정 (보정된 기준값과 비교)
        if v['judge'] == 'vlm':
            p = v.get('p', {})
            pot = [p[k] for k in ('ab', 'ba', 'ab2') if p.get(k) is not None]
            s = f"VLM 같은 옷 확률 {sum(pot) / len(pot):.2f}" if pot else 'VLM'
        else:
            s = f"임베딩 거리비 {v['value']:+.2f}"
        s += f" (기준 {v['tau']:+.2f})"
        if r['route'].endswith('fallback'):
            return s + f" → 판정 보류({v.get('error')}), 경량 결과로 결정"
        if r['route'].endswith('failsafe'):
            return s + f" → 판정 보류({v.get('error')})"
        return s + (' → 다른 옷' if r['answer'] == 'THEFT' else ' → 같은 옷')
    if r.get('route', '').startswith('vlm'):
        v = r.get('vlm') or {}
        if r['route'].startswith('vlm_unavailable'):
            return 'VLM 서버 없음 → ' + ('보류' if r['answer'] == 'UNKNOWN' else '경량 결과로 결정')
        ans = ' '.join(str(v.get('raw', '')).split())
        return f"VLM 직접 질의: {ans or v.get('error', '?')}" + (' → 실패, 경량 결과로 결정' if r['route'] == 'vlm_fallback' else '')
    comp = r.get('comp') or {}
    if 'ratio' in comp:                     # v5: 같은 사람 변동 대비 1.7배(log1p > 1) 넘게 다른 항목
        big = list(dict.fromkeys(NAMES[k] for k, v in comp['ratio'].items() if v > 1.0))
    else:
        big = [NAMES[k] for k in model.get('keys', []) if k in comp and comp[k] / model['scale'][k] > 1.5]
    if r['answer'] == 'THEFT':
        return '다른 항목: ' + (', '.join(big) if big else '옷 특징 종합')
    return '옷 특징 일치'


def strip(pipe, res, path):
    kf = dict(pipe.keyframes or {})
    for role, label in (('owner', 'person 1'), ('taker', 'person 2')):
        tr = pipe.tracker.get(res.get(role)) if res.get(role) else None
        th = getattr(tr, 'thumbs', None) if tr else None
        if th:
            t = tr.crops[0][1] if tr.crops and round(tr.crops[0][1], 2) in th else sorted(th)[len(th) // 2]
            kf[label] = (round(t, 2), th[round(t, 2)])
    tiles = []
    for name in ('empty', 'person 1', 'object placed', 'person 2', 'after'):
        if name not in kf:
            continue
        t, jpg = kf[name]
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        bar = np.zeros((24, img.shape[1], 3), np.uint8)
        cv2.putText(bar, f'{name}  {t:.2f}s', (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, img]))
    if tiles:
        cv2.imwrite(path, np.hstack(tiles))


def p95(xs):
    xs = sorted(x for x in xs if x is not None)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))] if xs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('clips', nargs='+')
    ap.add_argument('--mode', default='P', choices=['B1', 'P', 'B3', 'B2'])
    ap.add_argument('--labels', nargs='*', help='labels.csv (여러 개 가능 — 세트마다 하나)')
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    ap.add_argument('--backend', default='trt', choices=['trt', 'cv2', 'ort'])
    ap.add_argument('--vlm-url', default='http://127.0.0.1:8090')
    ap.add_argument('--no-strip', action='store_true')
    ap.add_argument('--no-power', action='store_true')
    ap.add_argument('--vlm-lazy', action='store_true', help='상위 판정이 처음 필요할 때 llama-server 켜기 (메모리 절약, P 모드 기본)')
    ap.add_argument('--vlm-eager', action='store_true', help='P 모드에서도 시작할 때 llama-server를 미리 켜기 (첫 호출 지연 없음)')
    ap.add_argument('--set', nargs='*', action='append', help='설정 덮어쓰기 예: lo=0.3 hi=0.7 judge=emb vlm_mode=attr (여러 번 쓰면 뒤가 우선)')
    ap.add_argument('--detail', action='store_true', help='클립마다 경로·경량 확률·상위 판정 횟수·판정 지연 줄을 더 출력')
    ap.add_argument('--aug', help='입력 영상 변형 (aug.py 이름) — 견고성·고장 주입(blackout · freeze) 확인용')
    ap.add_argument('--no-vlm', action='store_true', help='VLM 서버 없이 (고장 시험: v8 카드 = 관절 소매 칸 + 경량, VLM 칸 생략 → graceful degradation / judge=vote면 경량·임베딩 두 표)')
    ap.add_argument('--realtime', action='store_true', help='카메라처럼 원래 속도로 넣기 (latest-frame) + 상위 판정 별도 스레드 → 벽시계 E2E 측정')
    a = ap.parse_args()
    paths = []
    for c in a.clips:
        paths += sorted(glob.glob(os.path.join(c, '*.mp4'))) if os.path.isdir(c) else [c]
    over = parse_set([x for grp in (a.set or []) for x in (grp or [])])
    if a.realtime:
        over.setdefault('upper_async', True)
    over.update(mode=a.mode, keyframes=not a.no_strip)
    if a.aug:
        over['aug'] = a.aug
    cfg = cfg_with(**over)
    os.makedirs(os.path.join(a.out, 'strips'), exist_ok=True)
    labels = None
    if a.labels:
        from evaluate import read_labels, outcome, ClipDict
        labels = ClipDict()
        for lp in a.labels:
            labels.update(read_labels(lp))
    from detector import Detector
    if cfg.get('bag_det'):               # v11: 가방 종류도 찾음 (사람은 core에서 det_conf로 다시 거름)
        det = Detector(a.backend, None, conf=min(cfg['det_conf'], cfg.get('bag_conf', 0.25)), classes=(0,) + tuple(cfg.get('bag_classes') or ()))
    else:
        det = Detector(a.backend, None, conf=cfg['det_conf'])
    from core import load_light_model
    model = load_light_model(cfg['light_model'])
    srv, vlm = None, None
    lazy = None
    if a.mode == 'P' and not a.vlm_eager:
        a.vlm_lazy = True                    # P는 VLM을 드물게 부르므로 기본은 필요할 때 켜기
    if a.no_vlm:
        pass                                 # 고장 시험: VLM 없음 → 다수결은 경량·임베딩 두 표, 부위 질문 생략
    elif cfg.get('judge') == 'emb' and a.mode not in ('B2',):
        pass                                 # 상위 판정 = CNN 임베딩 → VLM 서버를 켜지 않음
    elif a.mode != 'B1' and a.vlm_lazy:
        vlm = lazy = LazyVLM(a.vlm_url, os.path.join(a.out, 'llama_server.log'))
    elif a.mode != 'B1':
        if not server_ok(a.vlm_url):
            srv = start_server(a.vlm_url, os.path.join(a.out, 'llama_server.log'))
        from vlm import VLM
        vlm = VLM(a.vlm_url) if server_ok(a.vlm_url) else None
    power = None if a.no_power else PowerLog()
    rows, n_ok, n_lab = [], 0, 0
    try:
        for p in paths:
            cid = os.path.splitext(os.path.basename(p))[0]
            hold = {}
            r = run_clip(p, cfg, det, vlm, power, hold=hold, realtime=a.realtime)
            pipe = hold.get('pipe')
            spans = {tr['id']: tr['t'] for tr in r.get('tracks', [])}
            vs = round(r.get('t_ms', {}).get('vlm', 0) / 1000, 1)
            # ---- 교수님 Week 14 「최종 프로젝트 예시(B3-E2E pipeline)」와 같은 4줄 형식
            print(f"[{cid}] {r['answer']:7} | {why_text(r, model)} | VLM {vs}s, 전체 {r['proc_s']}s")
            parts = []
            if r.get('owner') in spans:
                parts.append(f"주인 {spans[r['owner']][0]}-{spans[r['owner']][1]}s")
            if r.get('taker') in spans and r.get('taker') != r.get('owner'):
                parts.append(f"두 번째 사람 {spans[r['taker']][0]}-{spans[r['taker']][1]}s")
            moved = [e for e in r.get('events', []) if e.get('event') == 'RELOCATED']
            parts.append(f"물건 사라진 시각 {r['t_take']}s" if r.get('t_take') is not None
                         else (f"물건 옮겨짐 {moved[-1]['t']}s (화면 안)" if moved else '물건 그대로'))
            print('    ' + ' | '.join(parts))
            if r.get('owner_light'):
                js = lambda d: json.dumps(d, ensure_ascii=False, separators=(',', ': '))  # noqa: E731  (예시와 같은 모양)
                if r.get('card'):
                    oc, tc = person_cards(r)
                    print('    놓은 사람:   ' + js(oc))
                    print('    가져간 사람: ' + js(tc))
                else:
                    print('    놓은 사람:   ' + js(r.get('owner_attrs', [None])[0] if r.get('owner_attrs') else r['owner_light']))
                    print('    가져간 사람: ' + js(r.get('taker_attrs', [None])[0] if r.get('taker_attrs') else r['taker_light']))
            if a.detail:                    # 추가 정보 (예시에는 없는 줄 — --detail일 때만)
                print(f"    [상세] 경로 {r.get('route')} · 경량 {r.get('light', '-')} · 상위 판정 {r.get('vlm_calls', 0)}회"
                      + (f" · 판정 지연 {r['decide_delay_s']}s" if r.get('decide_delay_s') is not None else '')
                      + (f" · E2E {r['e2e_s']}s" if r.get('e2e_s') is not None else '')
                      + (f" (벽시계 {r['e2e_wall_s']}s)" if r.get('e2e_wall_s') is not None else '')
                      + f" · YOLO {r.get('n_yolo')}회")
            mark = ''
            if labels and cid in labels:
                n_lab += 1
                mark = outcome(labels[cid], {'answer': r['answer'], 't_take': r.get('t_take')})
                n_ok += mark == 'correct'
                print(f"    정답 {labels[cid]['answer']} → {mark}")
            if pipe is not None and not a.no_strip:
                strip(pipe, r, os.path.join(a.out, 'strips', cid + '.jpg'))
            rows.append({'clip_id': cid, 'answer': r['answer'], 't_take': '-' if r.get('t_take') is None else r['t_take'],
                         'route': r.get('route'), 'light_p': r.get('light', ''), 'vlm_calls': r.get('vlm_calls', 0),
                         'vlm_s': vs, 'proc_s': r['proc_s'], 'clip_s': r.get('clip_s'),
                         'decide_delay_s': r.get('decide_delay_s', ''), 'e2e_s': r.get('e2e_s', ''), 'e2e_wall_s': r.get('e2e_wall_s', ''),
                         'trigger': (r.get('stage') or {}).get('trigger', ''), 'upper_pre_s': (r.get('stage') or {}).get('upper_pre_s', ''),
                         'upper_now_s': (r.get('stage') or {}).get('upper_now_s', ''), 'stage': json.dumps(r.get('stage') or {}, ensure_ascii=False),
                         'faults': json.dumps(r.get('faults') or [], ensure_ascii=False), 'dropped': r.get('dropped', ''),
                         'card': json.dumps({k: (r.get('card') or {}).get(k) for k in ('slots', 'differ')} if r.get('card') else {}, ensure_ascii=False),
                         'card_med': json.dumps({k: v.get('med') for k, v in ((r.get('card') or {}).get('detail') or {}).items()
                                                 if isinstance(v, dict) and v.get('med') is not None}, ensure_ascii=False),   # v8.2: 칸별 주인·반출자 P(yes) (기준값 조정용)
                         'view': json.dumps(r.get('view') or {}, ensure_ascii=False),   # v8.2: 시점 가드가 작동했을 때 박스 모양·팔레트 포함률
                         'reid': json.dumps(r.get('reid') or {}, ensure_ascii=False),   # v10: 재식별 거리 비율 · 색 경량 확률(결합 전)
                         'yolo_runs': r.get('n_yolo'),
                         'energy_j': r.get('energy_j', ''), 'ram_peak_mb': r.get('ram_peak_mb', ''),
                         'proc_rss_peak_mb': r.get('proc_rss_peak_mb', ''), 'result': mark,
                         'judge': json.dumps({k: (r.get('vlm') or {}).get(k) for k in ('judge', 'value', 'tau', 'p', 'rule', 'key', 'between', 'within', 'error')
                                              if k in (r.get('vlm') or {})}, ensure_ascii=False),
                         'owner': json.dumps(r.get('owner_light', {}), ensure_ascii=False),
                         'taker': json.dumps(r.get('taker_light', {}), ensure_ascii=False)})
    finally:
        if lazy is not None:
            srv = lazy.proc
        spk = server_peak_mb(srv) if (vlm and (lazy is None or lazy.real is not None)) else None
        if srv is not None:
            srv.terminate()
    with open(os.path.join(a.out, 'results.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f">>> 결과: {os.path.abspath(os.path.join(a.out, 'results.csv'))}" + ('' if a.no_strip else f"  ·  장면 띠: {os.path.join(a.out, 'strips')}/"))
    proc = [r['proc_s'] for r in rows]
    dl = [r['decide_delay_s'] for r in rows if r['decide_delay_s'] != '']
    e2e = [r['e2e_wall_s'] if r['e2e_wall_s'] != '' else r['e2e_s'] for r in rows if r['e2e_s'] != '']
    ram = [r['ram_peak_mb'] for r in rows if r['ram_peak_mb'] not in ('', None)]
    print(f">>> 모드 {a.mode}" + (f" · 정확도 {n_ok}/{n_lab}" if n_lab else '')
          + f" · 처리 평균 {np.mean(proc):.1f}s / P95 {p95(proc):.1f}s"
          + (f" · 판정 지연 평균 {np.mean(dl):.1f}s / P95 {p95(dl):.1f}s" if dl else '')
          + (f" · E2E{'(벽시계)' if a.realtime else ''} 평균 {np.mean(e2e):.1f}s / P95 {p95(e2e):.1f}s" if e2e else '')
          + f" · VLM {sum(r['vlm_calls'] for r in rows)}회")
    print(f">>> 메모리 최대: 파이프라인 프로세스 {rows[-1]['proc_rss_peak_mb']} MB"
          + (f" · llama-server {spk} MB" if spk else '') + (f" · 보드 전체 RAM {max(ram)} MB" if ram else ''))
    if srv is not None:
        print('>>> llama-server 종료')


if __name__ == '__main__':
    main()
