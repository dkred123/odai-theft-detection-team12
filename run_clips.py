# -*- coding: utf-8 -*-
"""
녹화된 클립을 오프라인으로 판정한다 (수치 비교는 모두 이걸로 — 공지 15쪽 원칙).

  python3 run_clips.py --clips clips --labels clips/labels.csv --mode P
  python3 run_clips.py --clips clips --mode B1 --set lo=0.4 hi=0.9 --name B1_test
  python3 run_clips.py --clips other_team/clips --labels other_team/labels.csv --mode P   # 다른 팀 데이터

VLM을 쓰는 모드(P/B3/B2)는 llama-server가 켜져 있어야 한다 (vlm.py docstring 참고). 없으면 VLM 경로는 UNKNOWN.
출력: runs/<이름>/predictions.csv · results.jsonl · config.json · eval.json(라벨이 있으면) · summary.md
"""
import argparse, csv, glob, json, os, re, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv2  # noqa: E402
from core import Pipeline, cfg_with  # noqa: E402
from detector import Detector  # noqa: E402
from video import open_video  # noqa: E402


class PowerLog:
    """tegrastats로 VDD_IN(보드 전체 입력 전력) 기록 → 에너지(J). sudo 불필요."""

    def __init__(self, interval_ms=100):
        self.interval = interval_ms
        self.p, self.samples, self.th = None, [], None

    def start(self):
        self.samples = []
        try:
            self.p = subprocess.Popen(['tegrastats', '--interval', str(self.interval)], stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, text=True)
        except FileNotFoundError:
            self.p = None
            return self
        self.ram_peak = None
        def rd():
            for line in self.p.stdout:
                m = re.search(r'VDD_IN (\d+)mW', line)
                if m:
                    self.samples.append((time.time(), int(m.group(1)) / 1000.0))
                r = re.search(r'RAM (\d+)/(\d+)MB', line)
                if r:
                    self.ram_peak = max(self.ram_peak or 0, int(r.group(1)))     # 보드 전체 사용 RAM(MB) 최대
        self.th = threading.Thread(target=rd, daemon=True)
        self.th.start()
        return self

    def stop(self):
        if self.p is None:
            return None, None
        self.p.terminate()
        try:
            self.p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.p.kill()
        s = self.samples
        if len(s) < 2:
            return None, None
        e = sum((s[i + 1][0] - s[i][0]) * (s[i + 1][1] + s[i][1]) / 2 for i in range(len(s) - 1))
        return round(e, 2), round(sum(w for _, w in s) / len(s), 2)


def parse_set(items):
    out = {}
    for kv in items or []:
        k, v = kv.split('=', 1)
        low = v.strip().lower()
        if low in ('true', 'on', 'yes'):
            v = True                           # Python식 True/False도 받기 (json은 소문자만 앎)
        elif low in ('false', 'off', 'no'):
            v = False
        elif low in ('none', 'null'):
            v = None
        else:
            try:
                v = json.loads(v)
            except Exception:  # noqa
                pass
        out[k] = v
    return out


def run_clip(path, cfg, det, vlm, power=None, save_debug=None, verbose=False, hold=None, realtime=False):
    """realtime=True (v6.7): 영상을 카메라처럼 원래 속도로 넣는다 — 처리가 밀리면 지난 프레임은 버리고 최신 프레임만(latest-frame, 공지 Week 14).
    벽시계로 잰 E2E(물건이 사라진 영상 시각 → 판정이 나온 실제 시각)를 e2e_wall_s로 남긴다."""
    cap, how = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or cfg['fps']
    if fps < 5 or fps > 120:
        fps = cfg['fps']
    cfg = dict(cfg, fps=fps)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    pipe = Pipeline(cfg, det, vlm, W, H, log_frames=bool(save_debug))
    det.n_calls = 0
    if power:
        power.start()
    t0 = time.perf_counter()
    i = 0
    n_drop = 0
    if realtime:
        pipe.wall0 = t0
    cid = os.path.splitext(os.path.basename(path))[0]
    aug_name = cfg.get('aug')
    if aug_name:
        from aug import augment                # 견고성 검사용 변형 (aug.py) — 판정 코드는 그대로, 입력 영상만 바꾼다
        n_total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        clip_s = n_total / fps if n_total > 0 else 40.0
    while True:
        if realtime:
            ahead = i / fps - (time.perf_counter() - t0)
            if ahead > 0:
                time.sleep(ahead)                          # 카메라 속도에 맞춤
        late = realtime and (time.perf_counter() - t0) - i / fps > cfg['stride'] / fps
        if i % cfg['stride'] == 0 and not late:
            ok, frame = cap.read()
            if not ok:
                break
            if aug_name:
                frame = augment(frame, aug_name, t=i / fps, clip_s=clip_s, idx=i, key=cid)
            if W != frame.shape[1]:
                W, H = frame.shape[1], frame.shape[0]
                pipe = Pipeline(cfg, det, vlm, W, H, log_frames=bool(save_debug)) if i == 0 else pipe
            pipe.step(frame, i / fps)
        else:
            if i % cfg['stride'] == 0:
                n_drop += 1                                # 처리가 밀려 버린 분석 프레임 (latest-frame)
            if not cap.grab():
                break
        i += 1
    res = pipe.finish()
    if realtime:
        res['dropped'] = n_drop
    proc = time.perf_counter() - t0
    energy, watt = power.stop() if power else (None, None)
    cap.release()
    import resource
    res.update({'proc_s': round(proc, 2), 'frames': i, 'decoder': how, 'energy_j': energy, 'avg_w': watt,
                'clip_s': round(i / fps, 2), 'ram_peak_mb': getattr(power, 'ram_peak', None) if power else None,
                'proc_rss_peak_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)})
    if hold is not None:
        hold['pipe'] = pipe
    if save_debug:
        os.makedirs(save_debug, exist_ok=True)
        cid = os.path.splitext(os.path.basename(path))[0]
        with open(os.path.join(save_debug, cid + '_timeline.jsonl'), 'w') as f:
            for r in pipe.timeline:
                f.write(json.dumps(r) + '\n')
        for role, tid in (('owner', res.get('owner')), ('taker', res.get('taker'))):
            tr = pipe.tracker.get(tid) if tid else None
            if tr is not None and tr.crops:
                with open(os.path.join(save_debug, f'{cid}_{role}.jpg'), 'wb') as f:
                    f.write(tr.crops[0][2])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--clips', default=os.path.join(HERE, 'clips'))
    ap.add_argument('--labels')
    ap.add_argument('--only', nargs='*', help='이 clip_id들만')
    ap.add_argument('--split', choices=['all', 'dev', 'test'], default='all', help='labels.csv에 split 열이 있으면 사용')
    ap.add_argument('--mode', default='P', choices=['B1', 'P', 'B3', 'B2'])
    ap.add_argument('--set', nargs='*', help='설정 덮어쓰기 예: lo=0.4 hi=0.9 debounce_sec=2')
    ap.add_argument('--backend', default='trt', choices=['trt', 'cv2', 'ort'])
    ap.add_argument('--model')
    ap.add_argument('--vlm-url', default='http://127.0.0.1:8090')
    ap.add_argument('--no-vlm', action='store_true')
    ap.add_argument('--power', action='store_true', help='tegrastats로 클립별 에너지(J) 기록')
    ap.add_argument('--name')
    ap.add_argument('--debug', action='store_true', help='타임라인·주인/반출자 크롭 저장')
    a = ap.parse_args()

    over = parse_set(a.set)
    over['mode'] = a.mode
    cfg = cfg_with(**over)
    paths = sorted(glob.glob(os.path.join(a.clips, '*.mp4')) + glob.glob(os.path.join(a.clips, '*.mkv')))
    labels = None
    if a.labels and os.path.exists(a.labels):
        from evaluate import read_labels
        labels = read_labels(a.labels)
        if a.split != 'all':
            with open(a.labels, newline='', encoding='utf-8-sig') as f:
                keep = {r['clip_id'] for r in csv.DictReader(f) if r.get('split', 'dev') == a.split}
            labels = type(labels)({k: v for k, v in labels.items() if k in keep})
        paths = [p for p in paths if os.path.splitext(os.path.basename(p))[0] in labels]
    if a.only:
        paths = [p for p in paths if os.path.splitext(os.path.basename(p))[0] in a.only]
    if not paths:
        sys.exit(f'[오류] 클립이 없습니다: {a.clips}')

    det = Detector(a.backend, a.model, conf=cfg['det_conf'])
    vlm = None
    if not a.no_vlm and a.mode != 'B1':
        from vlm import VLM
        vlm = VLM(a.vlm_url)
        if not vlm.ok():
            print(f'[경고] llama-server({a.vlm_url}) 응답 없음 → VLM 경로는 UNKNOWN 처리')
            vlm = None
    name = a.name or f'{a.mode}_{time.strftime("%m%d_%H%M%S")}'
    out = os.path.join(HERE, 'runs', name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump({'cfg': cfg, 'backend': a.backend, 'model': det.model_path, 'clips': a.clips, 'n': len(paths),
                   'vlm': bool(vlm), 'time': time.strftime('%Y-%m-%d %H:%M:%S')}, f, ensure_ascii=False, indent=1)
    power = PowerLog() if a.power else None
    rows = []
    fj = open(os.path.join(out, 'results.jsonl'), 'w')
    print(f'[run] {name}: {len(paths)}개 클립, mode={a.mode}, backend={a.backend}, vlm={"ON" if vlm else "OFF"}')
    for k, p in enumerate(paths, 1):
        cid = os.path.splitext(os.path.basename(p))[0]
        try:
            r = run_clip(p, cfg, det, vlm, power, os.path.join(out, 'debug') if a.debug else None)
        except Exception as e:  # noqa
            import traceback
            traceback.print_exc()
            r = {'answer': 'UNKNOWN', 't_take': None, 'route': f'error:{type(e).__name__}', 'error': str(e)}
        r['clip_id'] = cid
        fj.write(json.dumps(r, ensure_ascii=False, default=str) + '\n'); fj.flush()
        gt = labels.get(cid) if labels else None
        mark = ''
        if gt:
            from evaluate import outcome
            mark = outcome(gt, {'answer': r['answer'], 't_take': r.get('t_take')})
        print(f"  [{k}/{len(paths)}] {cid:18s} {r['answer']:7s} t={r.get('t_take')} route={r.get('route')} "
              f"light={r.get('light', '-')} vlm={r.get('vlm_calls', 0)} yolo={r.get('n_yolo', 0)} {r.get('proc_s', 0)}s"
              + (f'  ← {mark}' if mark else ''), flush=True)
        rows.append({'clip_id': cid, 'answer': r['answer'], 't_take': '-' if r.get('t_take') is None else r['t_take'],
                     'route': r.get('route'), 'light': r.get('light', ''), 'vlm_calls': r.get('vlm_calls', 0),
                     'n_yolo': r.get('n_yolo', 0), 'proc_s': r.get('proc_s', ''),
                     'yolo_ms': r.get('t_ms', {}).get('yolo', ''), 'vlm_ms': r.get('t_ms', {}).get('vlm', ''),
                     'energy_j': r.get('energy_j', ''), 'avg_w': r.get('avg_w', '')})
    fj.close()
    pred = os.path.join(out, 'predictions.csv')
    with open(pred, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f'[run] {pred}')
    if labels:
        from evaluate import evaluate, read_preds, table, cost_summary
        preds = read_preds(pred)
        summ, per, by_type = evaluate(preds, labels)
        cost = cost_summary(preds)
        md = f'# {name}\n\n' + table(summ, by_type, cost)
        with open(os.path.join(out, 'summary.md'), 'w') as f:
            f.write(md + '\n')
        with open(os.path.join(out, 'eval.json'), 'w') as f:
            json.dump({'summary': summ, 'by_type': by_type, 'cost': cost, 'per_clip': per}, f, ensure_ascii=False, indent=1)
        print(md)


if __name__ == '__main__':
    main()
