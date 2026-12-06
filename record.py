# -*- coding: utf-8 -*-
"""
40초 클립 녹화 (odai, 카메라 연결된 보드 본체에서). 녹화는 GStreamer, mp4 변환은 ffmpeg가 있으면 공지 명령 그대로.

  python3 record.py c001_T1_on            # 카메라 설정 고정 → 3초 후 40초 녹화 → 프레임 수 확인 → mp4 변환
  python3 record.py c002_N2_on --sec 40   # 길이 지정
  python3 record.py test --sec 5 --keep-raw
  (녹화 중 화면: PC 브라우저 http://192.168.55.1:8080 — 끄려면 --no-preview)

순서 (공지 11·12쪽과 같은 원칙)
  1) camctl preset : 자동 WB·노출 끄기 → 값 고정 (cam_preset.json)
  2) GStreamer     : MJPEG 1280x720@30 그대로 mkv에 저장 (= ffmpeg -c:v copy. 녹화 중 인코딩·추론 없음 → 프레임 누락 방지)
  3) 프레임 수 확인 : 40초 ≈ 1200
  4) mp4 변환      : ffmpeg -c:v libx264 -preset fast -crf 20 -pix_fmt yuv420p (없으면 GStreamer x264enc). 녹화가 끝난 뒤
  5) 변환본 프레임 수 확인 → 맞으면 mkv 삭제

출력: clips/<이름>.mp4, clips/raw/<이름>.mkv (확인 후 --keep-raw 없으면 삭제), clips/meta/<이름>.json
"""
import argparse, json, os, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import camctl  # noqa: E402

# 공지 10쪽 클립 구조 (최소 시간에 여유를 둠: 시작 빈 화면은 공지 15쪽 '시작 5초 빈 화면이 기준'에 맞춰 5초)
CUES = [(0, '빈 책상 (5초 이상, 아무도 없음)'), (5, '주인 등장 → 물건 놓기 → 3초 이상 머무름 (다른 사람 없음)'),
        (12, '주인 퇴장 → 5초 이상 공백'), (19, '두 번째 사람 등장 → 물건 앞에서 2–3초 전신 노출 → (행동) → 퇴장'),
        (34, '끝: 빈 책상 또는 남은 물건 유지')]
NAME_RE = re.compile(r'^c\d{3}_(T[1-5]|N[1-5])[a-z]?(_\w+)?$')


def inference_running():
    """공지: 녹화할 때는 YOLO 등 추론을 함께 돌리지 않는다 → 판정 프로그램이 돌고 있으면 그 이름"""
    r = subprocess.run(['pgrep', '-af', r'^python3 [^ ]*(live_judge|run_clips|pipeline)\.py'], capture_output=True, text=True)
    return [l.split(None, 1)[1] for l in r.stdout.splitlines() if l.strip()]


def gst_has(element):
    try:
        return subprocess.run(['gst-inspect-1.0', element], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


def count_frames(path):
    import cv2
    from video import open_video
    try:
        cap, _ = open_video(path)
    except RuntimeError:
        return 0, 0
    n = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        n += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n, fps


def mp4_cmds(src, dst):
    """mkv(MJPEG) → mp4(H.264, yuv420p) 변환 명령 후보. 공지의 ffmpeg 명령이 먼저, 없으면 GStreamer x264enc.
    OpenCV VideoWriter는 쓰지 않는다 (공지: VideoWriter 녹화 금지 → 변환에도 쓰지 않음)."""
    cmds = []
    if shutil.which('ffmpeg'):
        cmds.append((f'exec ffmpeg -v error -y -i {src} -c:v libx264 -preset fast -crf 20 -pix_fmt yuv420p {dst}',
                     'H.264 (ffmpeg libx264 crf20 yuv420p)'))
    if gst_has('x264enc'):
        head = f'exec gst-launch-1.0 -q -e filesrc location={src} ! matroskademux ! jpegdec ! videoconvert ! '
        tail = ' ! x264enc pass=qual quantizer=20 speed-preset=fast key-int-max=30 ! h264parse ! mp4mux ! filesink location=' + dst
        cmds.append((head + 'video/x-raw,format=I420,colorimetry=bt601' + tail, 'H.264 (x264enc q20 yuv420p)'))
        cmds.append((head + 'video/x-raw,format=I420' + tail, 'H.264 (x264enc q20)'))
    return cmds


def to_mp4(src, dst, fps=30):
    """mkv → mp4. 성공하면 코덱 이름, 변환 도구가 없거나 모두 실패하면 RecordError (mkv는 남김)"""
    cmds = mp4_cmds(src, dst)
    if not cmds:
        raise RecordError('mp4 변환 도구 없음 (ffmpeg 또는 GStreamer x264enc 필요) — mkv는 남겨 둠: ' + src)
    for cmd, codec in cmds:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if r.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 0:
            return codec
        print('  [변환] 실패, 다음 방법 시도:', r.stderr.strip()[-200:])
    raise RecordError('mp4 변환 실패 — mkv는 남겨 둠: ' + src)


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>녹화</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif}
#top{display:flex;align-items:center;gap:18px;padding:6px 14px}
#r{color:#f44;font-weight:bold;font-size:30px;min-width:110px}#t{font-size:54px;font-weight:bold;font-variant-numeric:tabular-nums;color:#ffd84d}
#n{font-size:18px;color:#9ab}#c{font-size:24px;padding:0 14px 6px}#bar{height:8px;background:#333}#fill{height:8px;width:0;background:#f44}
img{width:100%;max-width:1280px;display:block}</style></head><body>
<div id="top"><span id="r"></span><span id="t">0.0 s</span><span id="n"></span></div>
<div id="bar"><div id="fill"></div></div><div id="c"></div><img src="/stream">
<script>setInterval(async()=>{try{const d=await (await fetch('/state')).json();
document.getElementById('r').textContent=d.rec?'● REC':'';
document.getElementById('t').textContent=d.el.toFixed(1)+' s';
document.getElementById('n').textContent=d.name+' · '+d.sec+'초에 자동 종료';
document.getElementById('fill').style.width=Math.min(100,100*d.el/d.sec)+'%';
document.getElementById('c').textContent=d.cue}catch(e){}},200)</script></body></html>"""


def start_preview(shot, state, port):
    """녹화 중 화면: /dev/shm의 최신 JPEG를 읽어 브라우저로 보냄 (MJPEG). 반환값 = 멈추는 함수"""
    import threading
    from yolo_stream import Stream
    st = Stream(port, extra_routes={'/': lambda q: ('text/html; charset=utf-8', PAGE.encode()),
                                    '/state': lambda q: ('application/json', json.dumps(state, ensure_ascii=False).encode())})
    stop = threading.Event()

    def loop():
        last = None
        while not stop.is_set():
            try:
                with open(shot, 'rb') as f:
                    j = f.read()
                if len(j) > 1000 and j[:2] == b'\xff\xd8' and j[-2:] == b'\xff\xd9' and j != last:   # 쓰는 중인 반쪽 파일은 건너뜀
                    st.push(j)
                    last = j
            except OSError:
                pass
            time.sleep(0.1)

    threading.Thread(target=loop, daemon=True).start()

    def close():
        stop.set()
        try:
            st.srv.shutdown()
            st.srv.server_close()
        except Exception:  # noqa
            pass
    return close


class RecordError(RuntimeError):
    pass


def record(name, sec=40, dev='/dev/video0', out='clips', preset=True, keep_raw=False, countdown=3, convert=True,
           preview=True, port=8080, view=None, quiet_preset=False):
    """view = {'state': dict, 'shot': 경로} 를 주면 이미 켜 둔 화면 서버를 같이 씀 (record_session.py). 오류는 RecordError"""
    raw_dir, meta_dir = os.path.join(out, 'raw'), os.path.join(out, 'meta')
    for d in (out, raw_dir, meta_dir):
        os.makedirs(d, exist_ok=True)
    mkv, mp4 = os.path.join(raw_dir, name + '.mkv'), os.path.join(out, name + '.mp4')
    if os.path.exists(mp4):
        raise RecordError(f'이미 있습니다: {mp4} (다시 찍으려면 지우거나 이름 변경)')
    busy = inference_running()
    if busy:
        raise RecordError('판정(추론)이 돌고 있어 녹화하지 않습니다 (공지: 녹화 중 추론 금지) — 먼저 끄세요: ' + busy[0][:80])
    if preset:
        if not quiet_preset:
            print('[record] 카메라 설정 고정 (camctl preset)')
        camctl.apply_preset(dev, verbose=not quiet_preset)
    extra = camctl.gst_extra_controls(dev) if preset else ''
    nbuf = int(round(sec * 30))
    src = f'v4l2src device={dev} num-buffers={nbuf} do-timestamp=true'
    if extra:
        src += f' extra-controls="{extra}"'
    rec = (f'queue max-size-buffers=0 max-size-time=0 max-size-bytes=0 ! matroskamux ! filesink location={mkv}')
    shot = view['shot'] if view else f'/dev/shm/rec_preview_{os.getpid()}.jpg'
    if view:
        preview = True
    if preview and not gst_has('multifilesink'):
        print('[record] 녹화 중 화면 보기 불가 (GStreamer multifilesink 없음) → 화면 없이 녹화')
        preview = False
    if preview:
        # 녹화 중 화면 보기: 카메라가 보낸 JPEG를 그대로 복사해 RAM(/dev/shm)에 덮어쓰기만 함 (디코딩·인코딩 없음 → 녹화에 영향 없음)
        # 화면 쪽 가지는 leaky 큐라서 밀리면 버리고, 녹화 쪽 가지는 한 프레임도 버리지 않는다
        cmd = (f'exec gst-launch-1.0 -e {src} ! image/jpeg,width=1280,height=720,framerate=30/1 ! tee name=t '
               f't. ! {rec} '
               f't. ! queue leaky=downstream max-size-buffers=2 ! multifilesink location={shot} sync=false async=false')
    else:
        cmd = f'exec gst-launch-1.0 -e {src} ! image/jpeg,width=1280,height=720,framerate=30/1 ! {rec}'
    state = view['state'] if view else {}
    state.update({'el': 0.0, 'cue': '카운트다운', 'name': name, 'sec': sec, 'rec': False})
    stop_view = None
    if preview and not view:
        stop_view = start_preview(shot, state, port)
        print(f'[record] 녹화 화면: PC 브라우저에서 http://192.168.55.1:{port}  (녹화 시작 후 나타남)', flush=True)
    if view:
        try:
            os.remove(shot)                       # 이전 클립의 마지막 화면 파일 → 첫 프레임 시각을 새로 잡기 위해 지움
        except OSError:
            pass
    for i in range(countdown, 0, -1):
        state['cue'] = f'녹화 시작까지 {i}'
        print(f'  녹화 시작까지 {i}...', flush=True); time.sleep(1)
    print(f'[record] ● 녹화 시작 {name} ({sec}s, {nbuf} frames)', flush=True)
    t0 = time.time()
    state['rec'] = True
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    cue_i = 0
    stopped = False
    t_first = None                                # 첫 프레임이 실제로 들어온 시각 (카메라가 켜지는 데 약 1초) → 화면 초 = 영상 속 시간
    while p.poll() is None:
        if t_first is None and preview and os.path.exists(shot):
            t_first = time.time()
        el = time.time() - (t_first or t0)
        state['el'] = el
        limit = sec + (1.0 if t_first else 2.0)
        if not stopped and el > limit:        # 안전장치: 정해진 프레임 수(sec×30)에서 저절로 끝나지만, 카메라가 느려 sec+1초를 넘기면 정상 종료 신호(EOS)로 끊음
            import signal as _sg
            p.send_signal(_sg.SIGINT)
            stopped = True
            print(f'\n[record] {limit:g}초가 지나 녹화를 끊었습니다 (프레임 수 확인 필요)', flush=True)
        while cue_i < len(CUES) and el >= CUES[cue_i][0] and CUES[cue_i][0] < sec:
            print(f'  [{CUES[cue_i][0]:>2d}s] {CUES[cue_i][1]}', flush=True)
            state['cue'] = CUES[cue_i][1]
            cue_i += 1
        print(f'\r  경과 {el:5.1f}s', end='', flush=True)
        time.sleep(0.2)
    log = p.stdout.read()
    dur = time.time() - t0
    state.update(rec=False, cue='녹화 끝 — 프레임 확인 중')
    if stop_view:
        stop_view()
    if not view:
        try:
            os.remove(shot)
        except OSError:
            pass
    print(f'\n[record] ■ 종료 ({dur:.1f}s)')
    if p.returncode != 0 or not os.path.exists(mkv):
        print(log[-1500:])
        try:
            os.remove(mkv)                            # 실패한 빈 파일이 남으면 '이미 있음'으로 건너뛰게 되므로 지움
        except OSError:
            pass
        busy = 'busy' in log.lower()
        raise RecordError('카메라(/dev/video0)를 다른 프로그램이 쓰고 있음 — 그 프로그램을 끈 뒤 스페이스' if busy else '녹화 실패 (카메라를 다른 프로그램이 쓰는 중인지, 해상도/포맷 지원 여부 확인)')
    n, fps = count_frames(mkv)
    ok_frames = abs(n - nbuf) <= 3
    print(f'[record] 프레임 {n}/{nbuf} {"OK" if ok_frames else "← 누락/불일치! 다시 찍는 것을 권장"}  (벽시계 {dur:.1f}s)')
    try:
        cam = camctl.Cam(dev); ctrls = {k: cam.get(k) for k in cam.ctrls}; cam.close()
    except Exception as e:  # noqa
        ctrls = {'error': str(e)}
    codec, n2 = None, 0
    if convert:
        print('[record] mp4 변환 중...')
        try:
            codec = to_mp4(mkv, mp4)
            n2, _ = count_frames(mp4)
            print(f'[record] {mp4}  ({os.path.getsize(mp4) / 2**20:.1f} MB, {codec}, {n2} frames)')
        except RecordError as e:
            print(f'[record] {e}')
    meta = {'name': name, 'sec': sec, 'frames_expected': nbuf, 'frames_raw': n, 'frames_ok': ok_frames, 'mkv': mkv, 'mp4': mp4,
            'wall_s': round(dur, 2), 'codec': codec, 'frames_mp4': n2, 'camera_controls': ctrls, 'gst': cmd,
            'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'name_ok': bool(NAME_RE.match(name))}
    with open(os.path.join(meta_dir, name + '.json'), 'w') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    if convert and not keep_raw and ok_frames and codec and abs(n2 - nbuf) <= 3:
        os.remove(mkv)                                # 변환본 프레임 수까지 맞을 때만 원본 삭제
    if not meta['name_ok']:
        print('  [참고] 제출 파일명 형식은 c001_T1_on 처럼 c+3자리_유형_... 입니다.')
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name')
    ap.add_argument('--sec', type=float, default=40)
    ap.add_argument('--dev', default='/dev/video0')
    ap.add_argument('--out', default=os.path.join(HERE, 'clips'))
    ap.add_argument('--no-preset', action='store_true')
    ap.add_argument('--keep-raw', action='store_true')
    ap.add_argument('--no-convert', action='store_true')
    ap.add_argument('--countdown', type=int, default=3)
    ap.add_argument('--no-preview', action='store_true', help='녹화 중 화면 보기 끄기')
    ap.add_argument('--port', type=int, default=8080, help='녹화 화면 포트')
    a = ap.parse_args()
    if not shutil.which('gst-launch-1.0'):
        sys.exit('[오류] gst-launch-1.0 없음')
    try:
        record(a.name, a.sec, a.dev, a.out, not a.no_preset, a.keep_raw, a.countdown, not a.no_convert, not a.no_preview, a.port)
    except RecordError as e:
        sys.exit(f'[오류] {e}')


if __name__ == '__main__':
    main()
