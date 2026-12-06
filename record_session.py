# -*- coding: utf-8 -*-
"""
연속 촬영 (odai) — 명령을 다시 칠 필요 없이 스페이스바만 눌러 40클립을 차례로 녹화한다.

  cd ~/theft && python3 record_session.py            # 처음부터 (이미 찍은 클립은 건너뛰고 이어서)
  python3 record_session.py --list                   # 촬영 순서만 보기

계획: 시나리오 20개(도난 1–10, 주인 11–20) × 2번씩 연달아 = 40클립 → clips_rec/c001_T1_on.mp4 … c040_N5_on.mp4
  시나리오 k의 1번째 = c(2k-1), 2번째 = c(2k)   (예: 3번 시나리오 → c005, c006)
키 (이 터미널 창에서):
  스페이스 = 지금 클립 녹화 시작 (3초 카운트다운 → 40초, 41초 넘으면 자동 종료)
  r = 방금 찍은 클립 지우고 다시 찍기      s = 지금 클립 건너뛰기      q = 끝내기 (남은 mp4 변환까지 마치고 종료)
화면: PC 브라우저 http://192.168.55.1:8080 — 다음 클립 이름·할 행동, 녹화 중이면 ● REC · 큰 초 · 진행 막대 · 구간 안내
mp4 변환은 다음 클립을 기다리는 동안 뒤에서 하고, 녹화가 시작되면 잠깐 멈춘다 (녹화 프레임 누락 방지).
라벨: clips_rec/labels.csv 를 자동으로 채운다 (t_take는 '?' → 나중에 tools.py clips 로 확인해 적기). 세부 기록: clips_rec/session_log.csv
"""
import argparse, csv, json, os, signal, subprocess, sys, termios, threading, time, tty

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import camctl  # noqa: E402
import record as R  # noqa: E402

# (유형, 정답, diff, 할 행동) — 주인은 모든 시나리오에서 같은 회색 후드티(원래 옷)
PLAN = [   # 12/03 변경본 — 도난 1–10, 도난 아님 11–20 (같은 옷끼리 묶은 순서)
    ('T2', 'THEFT', 'sleeve', '회색 후드티 + 양쪽 소매 걷기 · 가져가기'),
    ('T4', 'THEFT', 'backpack', '회색 후드티 + 백팩 · 가져가기'),
    ('T4', 'THEFT', 'crossbag', '회색 후드티 + 크로스백 · 가져가기'),
    ('T4', 'THEFT', 'muffler', '회색 후드티 + 머플러 · 가져가기'),
    ('T1', 'THEFT', 'color', '흰 반팔 · 가져가기'),
    ('T1', 'THEFT', 'color', '네이비 코트 · 가져가기'),
    ('T3', 'THEFT', 'type', '후드 없는 회색 줄무늬 상의 · 가져가기'),
    ('T3', 'THEFT', 'type+crossbag', '후드 없는 회색 줄무늬 상의 + 크로스백 · 가져가기'),
    ('T5', 'THEFT', 'occl_back', '후드 없는 회색 줄무늬 상의 + 백팩 · 등으로 필통을 가리며 가져가기'),
    ('T5', 'THEFT', 'occl_arm', '하얀 패딩 · 몸을 숙여 팔로 필통을 가리며 가져가기'),
    ('N1', 'OWNER', 'R_out_L_in', '(주인) 원래 회색 후드티 · 오른쪽으로 나갔다가 왼쪽에서 돌아와 필통 가져가기'),
    ('N1', 'OWNER', 'L_out_R_in', '(주인) 원래 회색 후드티 · 왼쪽으로 나갔다가 오른쪽에서 돌아와 필통 가져가기'),
    ('N5', 'OWNER', 'sit', '(주인) 원래 회색 후드티 · 돌아와 필통 옆에 앉은 채 끝내기'),
    ('N5', 'OWNER', 'stand', '(주인) 원래 회색 후드티 · 돌아와 필통 옆에 서 있는 채 끝내기'),
    ('N4', 'OWNER', 'backpack_cover', '회색 후드티 + 백팩 · 지나가며 백팩으로 필통을 잠깐 가리기'),
    ('N2', 'OWNER', 'lift_put', '흰 반팔 · 필통을 살짝 들었다가 제자리에 놓고 떠나기'),
    ('N3', 'OWNER', 'phone', '흰 반팔 · 필통 옆에서 휴대폰만 보고 떠나기'),
    ('N4', 'OWNER', 'body_cover', '네이비 코트 · 지나가며 몸으로 필통을 잠깐 가리기'),
    ('N2', 'OWNER', 'inspect_put', '후드 없는 회색 줄무늬 상의 · 필통을 들어 살펴본 뒤 제자리에 놓고 떠나기'),
    ('N3', 'OWNER', 'look', '후드 없는 회색 줄무늬 상의 · 몸을 숙여 필통을 보고 손대지 않고 떠나기'),
]
TAKES = 2


def clip_list():
    out = []
    for k, (typ, ans, diff, desc) in enumerate(PLAN, 1):
        for j in range(1, TAKES + 1):
            idx = (k - 1) * TAKES + j
            out.append({'idx': idx, 'name': f'c{idx:03d}_{typ}_on', 'scenario': k, 'take': j, 'type': typ, 'answer': ans,
                        'diff': diff, 'desc': desc,
                        't_take': '?' if (ans == 'THEFT' or typ == 'N1') else '-'})
    return out


def getkey():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        termios.tcflush(fd, termios.TCIFLUSH)        # 녹화 중에 잘못 누른 키는 버림 (실수로 다음 클립이 바로 시작되지 않게)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


class Converter:
    """mkv → mp4 변환을 뒤에서 하나씩. 녹화 중에는 SIGSTOP으로 멈췄다가 끝나면 SIGCONT"""

    def __init__(self):
        self.q, self.lock, self.proc, self.paused, self.busy = [], threading.Lock(), None, False, False
        self.cur, self.cancelled = None, None
        self.done, self.failed = [], []
        self.has_tool = bool(R.mp4_cmds('a.mkv', 'a.mp4'))   # ffmpeg 또는 GStreamer x264enc
        threading.Thread(target=self._loop, daemon=True).start()

    def add(self, mkv, mp4, meta_path):
        with self.lock:
            self.q.append((mkv, mp4, meta_path))

    def drop(self, mkv):
        """r(다시 찍기)로 지운 클립은 변환 대기열에서도 뺀다"""
        with self.lock:
            self.q = [x for x in self.q if x[0] != mkv]
            if self.cur == mkv:                       # 지금 변환 중인 클립이면 변환을 멈추고 결과를 버림
                self.cancelled = mkv
                p = self.proc
                if p is not None and p.poll() is None:
                    p.send_signal(signal.SIGCONT)
                    p.kill()
        while True:                                   # 버린 변환이 정리될 때까지 기다린 뒤 파일 삭제
            with self.lock:
                if self.cur != mkv:
                    break
            time.sleep(0.1)

    def pending(self):
        with self.lock:
            return len(self.q) + (1 if self.busy else 0)

    def pause(self):
        self.paused = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGSTOP)

    def resume(self):
        self.paused = False
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGCONT)

    def _loop(self):
        while True:
            if self.paused or not self.q:
                time.sleep(0.3)
                continue
            with self.lock:
                if not self.q:
                    continue
                mkv, mp4, meta_path = self.q.pop(0)
                self.busy, self.cur, self.cancelled = True, mkv, None
            try:
                self._convert(mkv, mp4, meta_path)
            except Exception as e:  # noqa  — 변환 하나가 실패해도 세션은 계속
                print(f'\n[변환 오류] {os.path.basename(mkv)}: {e}', flush=True)
                self.failed.append(os.path.basename(mkv))
            finally:
                with self.lock:
                    self.proc, self.busy, self.cur = None, False, None

    def _convert(self, mkv, mp4, meta_path):
        if not os.path.exists(mkv):
            return
        tmp = mp4 + '.part.mp4'
        ok, codec, err = False, None, b''
        for cmd, name in R.mp4_cmds(mkv, tmp):        # 공지 ffmpeg 명령 → 없으면 GStreamer x264enc. 녹화 중에는 SIGSTOP으로 멈춤
            with self.lock:
                if self.cancelled == mkv:
                    return
                self.proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            if self.paused:
                self.proc.send_signal(signal.SIGSTOP)
            err = self.proc.communicate()[1]
            if self.cancelled == mkv:                 # r 로 취소됨 → 결과 버리고 끝
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                return
            ok = self.proc.returncode == 0 and os.path.exists(tmp) and os.path.getsize(tmp) > 0
            self.proc = None
            if ok:
                codec = name
                os.replace(tmp, mp4)
                break
        if not ok:
            print(f'\n[변환 실패] {os.path.basename(mkv)} (mkv는 남겨 둠): {(err or b"").decode(errors="ignore")[-200:]}', flush=True)
            self.failed.append(os.path.basename(mkv))
            return
        n2, _ = R.count_frames(mp4)
        meta = {}
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            meta.update(frames_mp4=n2, codec=codec)
            with open(meta_path, 'w') as f:
                json.dump(meta, f, ensure_ascii=False, indent=1)
        except Exception:  # noqa
            pass
        if meta.get('frames_ok') and abs(n2 - meta.get('frames_expected', 0)) <= 3 and os.path.exists(mkv):
            os.remove(mkv)                            # 변환본 프레임 수까지 맞으면 원본(MJPEG mkv, 40초 ≈ 200 MB) 삭제
        self.done.append(os.path.basename(mp4))


def write_labels(path, rows):
    old = {}
    valid = {c['name'] for c in clip_list()}
    if os.path.exists(path):
        with open(path) as f:
            old = {r['clip_id']: r for r in csv.DictReader(f) if r.get('clip_id') in valid}
    for r in rows:
        if r['name'] in old and old[r['name']].get('t_take') not in ('?', '', None):
            continue                                  # 사람이 이미 적은 t_take는 지키기
        old[r['name']] = {'clip_id': r['name'], 'type': r['type'], 'answer': r['answer'], 't_take': r['t_take'], 'diff': r['diff']}
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['clip_id', 'type', 'answer', 't_take', 'diff'], extrasaction='ignore')
        w.writeheader()
        for k in sorted(old):
            w.writerow(old[k])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(HERE, 'clips_rec'))   # 기존 clips/ 와 분리
    ap.add_argument('--sec', type=float, default=40)
    ap.add_argument('--dev', default='/dev/video0')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--countdown', type=int, default=3)
    ap.add_argument('--start', type=int, help='이 번호(1–40)부터 시작')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    clips = clip_list()
    if a.list:
        for c in clips:
            print(f"{c['name']:14} 시나리오 {c['scenario']:2}-{c['take']}  {c['answer']:5}  {c['desc']}")
        return
    os.makedirs(os.path.join(a.out, 'raw'), exist_ok=True)
    os.makedirs(os.path.join(a.out, 'meta'), exist_ok=True)
    lab_path, log_path = os.path.join(a.out, 'labels.csv'), os.path.join(a.out, 'session_log.csv')

    names = {c['name'] for c in clips}
    old_dir = os.path.join(a.out, '_old_plan')
    moved = []
    for sub in ('', 'raw', 'meta'):
        d = os.path.join(a.out, sub)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            stem = f.split('.')[0]
            if f[:1] == 'c' and stem[1:4].isdigit() and stem not in names and os.path.isfile(os.path.join(d, f)):
                os.makedirs(os.path.join(old_dir, sub), exist_ok=True)
                os.replace(os.path.join(d, f), os.path.join(old_dir, sub, f))
                moved.append(f)
    if moved:
        print(f'[세션] 이전 촬영 순서로 찍은 파일 {len(moved)}개 → {old_dir}/ 로 옮김 (지우지 않음): {", ".join(moved[:6])}' + (' …' if len(moved) > 6 else ''))

    def taken(c):
        mp4 = os.path.join(a.out, c['name'] + '.mp4')
        mkv = os.path.join(a.out, 'raw', c['name'] + '.mkv')
        return os.path.exists(mp4) or os.path.exists(mkv)
    i = (a.start - 1) if a.start else next((k for k, c in enumerate(clips) if not taken(c)), len(clips))
    shot = f'/dev/shm/rec_session_{os.getpid()}.jpg'
    state = {'el': 0.0, 'cue': '', 'name': '', 'sec': a.sec, 'rec': False}
    stop_view = R.start_preview(shot, state, a.port)
    conv = Converter()
    if not conv.has_tool:
        print('[세션] mp4 변환 도구 없음 (ffmpeg 또는 GStreamer x264enc) — 녹화는 raw/*.mkv로만 남습니다', flush=True)
    print(f'[세션] 화면: PC 브라우저 http://192.168.55.1:{a.port}   ·   키: 스페이스=녹화  r=방금 것 다시  s=건너뛰기  q=끝', flush=True)
    camctl.apply_preset(a.dev, verbose=True)
    last = None
    try:
        while i < len(clips):
            c = clips[i]
            msg = f"[{i + 1}/{len(clips)}] {c['name']} · 시나리오 {c['scenario']}-{c['take']} · {c['answer']} — {c['desc']}"
            state.update(name=c['name'], rec=False, el=0.0,
                         cue=f"대기 중 — 스페이스바로 녹화 시작 ▶ {i + 1}/{len(clips)}  {c['desc']}")
            pend = conv.pending()
            print(f"\n{msg}\n  스페이스=녹화  r=방금 것 다시  s=건너뛰기  q=끝" + (f'   (뒤에서 mp4 변환 {pend}개)' if pend else ''), flush=True)
            k = getkey()
            if k == 'q':
                break
            if k == 's':
                i += 1
                continue
            if k == 'r':
                if last is None:
                    print('  (다시 찍을 직전 클립이 없음)')
                    continue
                conv.drop(os.path.join(a.out, 'raw', last['name'] + '.mkv'))
                for p in (os.path.join(a.out, last['name'] + '.mp4'), os.path.join(a.out, 'raw', last['name'] + '.mkv'),
                          os.path.join(a.out, last['name'] + '.mp4.part.mp4')):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
                i = last['idx'] - 1
                print(f"  {last['name']} 지우고 다시 찍습니다")
                last = None
                continue
            if k != ' ':
                continue
            if taken(c):
                print(f"  {c['name']} 이 이미 있습니다 → 다시 찍으려면 r(직전 클립일 때) 또는 파일을 지우세요. 다음으로 넘어갑니다.")
                i += 1
                continue
            conv.pause()
            try:
                meta = R.record(c['name'], a.sec, a.dev, a.out, preset=True, keep_raw=True, countdown=a.countdown,
                                convert=False, view={'state': state, 'shot': shot}, quiet_preset=True)
            except R.RecordError as e:
                conv.resume()
                print(f'  [오류] {e} (같은 클립 다시 시도: 스페이스)', flush=True)
                continue
            conv.resume()
            meta.update({k2: c[k2] for k2 in ('scenario', 'take', 'type', 'answer', 'diff', 'desc')})
            meta_path = os.path.join(a.out, 'meta', c['name'] + '.json')
            with open(meta_path, 'w') as f:
                json.dump(meta, f, ensure_ascii=False, indent=1)
            new = not os.path.exists(log_path)
            with open(log_path, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['time', 'clip_id', 'scenario', 'take', 'type', 'answer', 'frames', 'frames_ok', 'desc'])
                w.writerow([meta['time'], c['name'], c['scenario'], c['take'], c['type'], c['answer'], meta['frames_raw'],
                            meta['frames_ok'], c['desc']])
            write_labels(lab_path, [c])
            conv.add(meta['mkv'], meta['mp4'], meta_path)
            last = c
            if not meta['frames_ok']:
                print(f"  ⚠ 프레임 {meta['frames_raw']}/{meta['frames_expected']} — r로 다시 찍는 것을 권장", flush=True)
            i += 1
        state.update(name='', rec=False, cue='촬영 끝 — mp4 변환 마무리 중')
        while conv.pending():
            print(f'\r[세션] 남은 mp4 변환 {conv.pending()}개 기다리는 중…', end='', flush=True)
            time.sleep(1)
        print(f"\n[세션] 끝. mp4 {len(conv.done)}개 완료" + (f" · 변환 실패 {conv.failed}" if conv.failed else '')
              + f"\n  클립: {a.out}/   라벨: {lab_path} (t_take '?' 칸은 tools.py clips 로 확인해 채우기)   기록: {log_path}")
        state.update(cue='촬영 끝')
    finally:
        stop_view()
        try:
            os.remove(shot)
        except OSError:
            pass


if __name__ == '__main__':
    main()
