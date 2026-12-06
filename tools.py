# -*- coding: utf-8 -*-
"""
촬영·라벨링 도구 (odai)

  python3 tools.py camview              # 카메라 구도 확인 (격자 + 책상·사람이 다 보이는지) → http://192.168.55.1:8080
  python3 tools.py clips                # 녹화 클립 보기 · 반출 시각(t_take) 찾기 → http://192.168.55.1:8081
  python3 tools.py labels               # clips/ 의 파일 이름으로 labels.csv 틀 만들기 (있으면 빠진 것만 추가)
  python3 tools.py check                # 제출 형식 검사 (파일명 · CSV 열 · 프레임 수 · THEFT 10 / OWNER 10)
"""
import argparse, csv, glob, json, os, re, signal, sys, threading, time
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cv2  # noqa: E402

CLIPS = os.path.join(HERE, 'clips')
NAME_RE = re.compile(r'^c\d{3}_(T[1-5]|N[1-5])[a-z]?(_\w+)?$')
FIELDS = ['clip_id', 'type', 'answer', 't_take', 'diff']


def camview(a):
    from yolo_stream import Stream
    try:
        import camctl
        camctl.apply_preset(verbose=True)
    except Exception as e:  # noqa
        print('[camview] 카메라 설정 실패(무시):', e)
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720); cap.set(cv2.CAP_PROP_FPS, 30)
    st = Stream(a.port)
    print(f'[camview] http://192.168.55.1:{a.port}  — Ctrl+C 종료 (녹화 전에 꼭 종료: 카메라는 한 프로그램만 쓸 수 있음)')
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *x: stop.set())
    n, t0 = 0, time.time()
    while not stop.is_set():
        ok, f = cap.read()
        if not ok:
            continue
        n += 1
        h, w = f.shape[:2]
        for k in (1, 2):
            cv2.line(f, (w * k // 3, 0), (w * k // 3, h), (0, 255, 255), 1)
            cv2.line(f, (0, h * k // 3), (w, h * k // 3), (0, 255, 255), 1)
        cv2.rectangle(f, (int(w * .03), int(h * .03)), (int(w * .97), int(h * .97)), (0, 0, 255), 1)
        cv2.putText(f, f'{w}x{h} {n / (time.time() - t0):.1f}fps | keep person head-to-feet + object inside red box', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        st.push(cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
    cap.release()


PAGE = '''<!doctype html><html><head><meta charset="utf-8"><title>clips</title>
<style>body{background:#111;color:#eee;font-family:sans-serif;margin:10px}img{width:100%;max-width:1280px}
button{font-size:16px;margin:2px}select{font-size:16px}#t{font-size:28px;color:#ffd84d}</style></head><body>
<select id="c" onchange="load()"></select> <span id="t">0.00 s</span> <span id="info"></span><br>
<img id="im"><br>
<input id="s" type="range" min="0" max="1" step="1" style="width:100%" oninput="show()">
<div><button onclick="mv(-30)">-1s</button><button onclick="mv(-3)">-0.1s</button><button onclick="mv(-1)">-1f</button>
<button onclick="mv(1)">+1f</button><button onclick="mv(3)">+0.1s</button><button onclick="mv(30)">+1s</button>
 &nbsp; 키보드 ← → (1프레임), Shift+← → (1초)</div>
<script>let n=0,fps=30;
async function init(){const l=await (await fetch('/list')).json();const c=document.getElementById('c');
l.forEach(x=>{const o=document.createElement('option');o.text=x;c.add(o)});load()}
async function load(){const c=document.getElementById('c').value;const d=await (await fetch('/meta?clip='+c)).json();
n=d.n;fps=d.fps;const s=document.getElementById('s');s.max=n-1;s.value=0;document.getElementById('info').textContent=`${n} frames @ ${fps.toFixed(2)} fps`;show()}
function show(){const c=document.getElementById('c').value,i=+document.getElementById('s').value;
document.getElementById('im').src=`/frame?clip=${c}&i=${i}`;document.getElementById('t').textContent=(i/fps).toFixed(2)+' s  (frame '+i+')'}
function mv(k){const s=document.getElementById('s');s.value=Math.max(0,Math.min(n-1,+s.value+k));show()}
document.onkeydown=e=>{if(e.key=='ArrowRight')mv(e.shiftKey?30:1);if(e.key=='ArrowLeft')mv(e.shiftKey?-30:-1)};init()</script></body></html>'''


def clipview(a):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from video import open_video
    cache = {}

    def frames(clip):
        if clip not in cache:
            path = next(p for p in glob.glob(os.path.join(a.clips, clip + '.*')))
            cap, _ = open_video(path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            fr = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                f = cv2.resize(f, (960, 540))
                cv2.putText(f, f'{len(fr) / fps:6.2f}s  #{len(fr)}', (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                fr.append(cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
            cache.clear()
            cache[clip] = (fr, fps)
        return cache[clip]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def send(self, ctype, body):
            self.send_response(200); self.send_header('Content-Type', ctype); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == '/list':
                names = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(a.clips, '*.mp4')) + glob.glob(os.path.join(a.clips, '*.mkv')))
                return self.send('application/json', json.dumps(names).encode())
            if u.path == '/meta':
                fr, fps = frames(q['clip'])
                return self.send('application/json', json.dumps({'n': len(fr), 'fps': fps}).encode())
            if u.path == '/frame':
                fr, _ = frames(q['clip'])
                return self.send('image/jpeg', fr[min(len(fr) - 1, int(q.get('i', 0)))])
            return self.send('text/html; charset=utf-8', PAGE.encode())

    print(f'[clips] http://192.168.55.1:{a.port}  — 클립을 고르고 프레임을 넘기며 물건을 집어 드는 순간의 시각을 t_take로 기록 (Ctrl+C 종료)')
    ThreadingHTTPServer(('0.0.0.0', a.port), H).serve_forever()


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def labels(a):
    path = os.path.join(a.clips, 'labels.csv')
    rows = read_rows(path)
    have = {r['clip_id'] for r in rows}
    added = 0
    for p in sorted(glob.glob(os.path.join(a.clips, '*.mp4'))):
        cid = os.path.splitext(os.path.basename(p))[0]
        if cid in have:
            continue
        m = NAME_RE.match(cid)
        typ = m.group(1) if m else ''
        ans = 'THEFT' if typ.startswith('T') else ('OWNER' if typ.startswith('N') else '')
        rows.append({'clip_id': cid, 'type': typ, 'answer': ans, 't_take': '-', 'diff': '-'}); added += 1
    keys = FIELDS + [k for k in (rows[0].keys() if rows else []) if k not in FIELDS]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f'[labels] {path}: {len(rows)}행 ({added}행 추가). t_take(반출 시각, 초)와 diff(color/logo/type/sleeve/item)는 직접 채우세요.')
    print('  t_take: 누가 가져갔든 반출 시각을 적고, 가져가지 않았으면 -  (python3 tools.py clips 로 확인)')


def probe(path):
    """ffprobe가 있으면 (코덱, 픽셀 형식, 폭, 높이, fps, 프레임 수), 없으면 OpenCV로 (None, None, 폭, 높이, fps, 프레임 수)"""
    import shutil, subprocess
    if shutil.which('ffprobe'):
        r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-count_frames', '-show_entries',
                            'stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames', '-of', 'json', path],
                           capture_output=True, text=True)
        try:
            st = json.loads(r.stdout)['streams'][0]
            num, den = st['r_frame_rate'].split('/')
            return (st['codec_name'], st['pix_fmt'], int(st['width']), int(st['height']), float(num) / float(den),
                    int(st['nb_read_frames']))
        except Exception:  # noqa
            pass
    from video import open_video
    cap, _ = open_video(path)
    w, h, fps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS)
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return None, None, w, h, fps, n


def check(a):
    """공지 형식 검사: 파일명 c001_T1_on.mp4 · labels.csv 5칸 · THEFT 10 / OWNER 10 · (--frames) 1280x720 30fps 약 1200프레임 H.264 yuv420p"""
    from evaluate import ClipDict, short_id
    path = os.path.join(a.clips, 'labels.csv')
    rows = read_rows(path)
    errs, warn = [], []
    if not rows:
        errs.append('labels.csv 없음 또는 비어 있음')
    if rows and list(rows[0].keys())[:5] != FIELDS:
        errs.append(f'열 이름/순서가 다름: {list(rows[0].keys())[:5]} ≠ {FIELDS}')
    files = ClipDict({os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(os.path.join(a.clips, '*.mp4'))})
    n_t = sum(1 for r in rows if r.get('answer') == 'THEFT'); n_o = sum(1 for r in rows if r.get('answer') == 'OWNER')
    matched = set()
    types = {}
    for r in rows:
        cid = r.get('clip_id', '')
        stem = files.key(cid)
        if stem is None:
            errs.append(f'{cid}: mp4 파일 없음')
        else:
            matched.add(stem)
            m = NAME_RE.match(stem)
            if not m:
                errs.append(f'{stem}.mp4: 파일명 형식 (c001_T1_on 형태)')
            elif r.get('type', '')[:2] != m.group(1):
                errs.append(f'{cid}: labels type {r.get("type")} ≠ 파일명 {m.group(1)}')
        if cid != short_id(cid) and not NAME_RE.match(cid):
            errs.append(f'{cid}: clip_id 형식 (c001 또는 c001_T1_on)')
        if r.get('answer') not in ('THEFT', 'OWNER'):
            errs.append(f'{cid}: answer는 THEFT/OWNER')
        typ = r.get('type', '')
        types[typ[:2]] = types.get(typ[:2], 0) + 1
        if typ[:1] == 'T' and r.get('answer') != 'THEFT' or typ[:1] == 'N' and r.get('answer') != 'OWNER':
            errs.append(f'{cid}: type {typ}와 answer {r.get("answer")} 불일치')
        tt = r.get('t_take', '-')
        if r.get('answer') == 'THEFT' and tt in ('', '-'):
            errs.append(f'{cid}: THEFT인데 t_take 없음')
        if tt not in ('', '-'):
            try:
                if not 0 <= float(tt) <= 40.5:
                    errs.append(f'{cid}: t_take 범위 밖 {tt}')
            except ValueError:
                errs.append(f'{cid}: t_take 숫자 아님 {tt}')
        if r.get('answer') == 'THEFT' and r.get('diff', '-') in ('', '-'):
            warn.append(f'{cid}: THEFT인데 diff 없음 (color · logo · type · sleeve · item 등)')
    for stem in files:
        if stem not in matched:
            warn.append(f'{stem}: labels.csv에 없음')
    want = {f'{c}{i}': 2 for c in 'TN' for i in range(1, 6)}
    if rows and types != want:
        warn.append('유형 분포 ' + ' '.join(f'{k}:{v}' for k, v in sorted(types.items())) + ' (공지: 20클립 = T1–T5 · N1–N5)')
    if a.frames:
        for stem, p in sorted(files.items()):
            codec, pix, w, h, fps, n = probe(p)
            bad = []
            if (w, h) != (1280, 720):
                bad.append(f'{w}x{h}')
            if abs(fps - 30) > 0.1:
                bad.append(f'{fps:.2f} fps')
            if abs(n - 1200) > 3:
                bad.append(f'프레임 {n} ({n / 30:.1f}s)')
            if codec is not None and (codec != 'h264' or pix != 'yuv420p'):
                bad.append(f'{codec} {pix}')
            if bad:
                warn.append(f'{stem}: ' + ' · '.join(bad) + ' — 공지: 1280x720 · 30 fps · 40초(약 1200) · H.264 yuv420p')
            else:
                print(f'  · {stem}: {w}x{h} {fps:.0f} fps {n} frames {codec or ""} {pix or ""}')
    print(f'[check] 클립 {len(files)}개 · 라벨 {len(rows)}행 · THEFT {n_t} / OWNER {n_o} (제출 기준 10/10)')
    for e in errs:
        print('  ✗', e)
    for w in warn:
        print('  △', w)
    if not errs:
        print('  ✓ 형식 오류 없음')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['camview', 'clips', 'labels', 'check'])
    ap.add_argument('--clips', default=CLIPS)
    ap.add_argument('--port', type=int)
    ap.add_argument('--frames', action='store_true', help='check: 프레임 수까지 검사')
    a = ap.parse_args()
    if a.cmd == 'camview':
        a.port = a.port or 8080; camview(a)
    elif a.cmd == 'clips':
        a.port = a.port or 8081; clipview(a)
    elif a.cmd == 'labels':
        labels(a)
    else:
        check(a)


if __name__ == '__main__':
    main()
