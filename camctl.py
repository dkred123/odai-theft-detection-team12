# -*- coding: utf-8 -*-
"""
v4l2-ctl 없이 웹캠 설정(자동 화이트밸런스·노출 끄기 등)을 읽고 바꾼다. sudo 불필요 (ioctl 직접 호출).

  python3 camctl.py list                      # 컨트롤 목록과 현재 값 (= v4l2-ctl --list-ctrls)
  python3 camctl.py set white_balance_automatic=0 white_balance_temperature=4500
  python3 camctl.py preset                    # 공지 권장 순서: 자동 끄기 → 값 설정 (cam_preset.json 사용)
  python3 camctl.py save                      # 지금 값을 cam_preset.json에 저장 (조명 조건마다 한 번)
  python3 camctl.py gst                       # GStreamer v4l2src extra-controls 문자열 출력

컨트롤 이름은 v4l2-ctl과 같은 규칙(소문자, 공백·기호 → _)으로 바꾼다. 웹캠 모델마다 이름이 조금 다를 수 있다.
설정은 장치에 남는다(USB를 뽑거나 재부팅하면 초기화) — 촬영 전·재부팅 후·USB 재연결 후 매번 preset 실행.
"""
import argparse, ctypes, fcntl, json, os, re

DEV = '/dev/video0'
HERE = os.path.dirname(os.path.abspath(__file__))
PRESET = os.path.join(HERE, 'cam_preset.json')

# 기본값 (공지 11쪽 cam_setup.sh 와 같은 순서·값). 없는 컨트롤은 건너뛴다.
DEFAULT_PRESET = [
    ['exposure_dynamic_framerate', 0],
    ['white_balance_automatic', 0],     # 자동 WB 끄기 → 다음 줄에서 값 고정
    ['white_balance_temperature', 4500],
    ['auto_exposure', 1],               # 1 = Manual
    ['exposure_time_absolute', 200],    # 100µs 단위, 30fps면 333 이하
    ['gain', 16],
    ['focus_automatic_continuous', 0],  # 자동 초점 있는 웹캠이면 끔 (없으면 건너뜀)
    ['power_line_frequency', 1],        # 50 Hz (형광등 깜빡임)
]

V4L2_CTRL_FLAG_NEXT_CTRL = 0x80000000
V4L2_CTRL_FLAG_DISABLED = 0x0001
V4L2_CTRL_FLAG_INACTIVE = 0x0010
TYPES = {1: 'int', 2: 'bool', 3: 'menu', 4: 'button', 5: 'int64', 6: 'class', 9: 'intmenu'}


class QueryCtrl(ctypes.Structure):
    _fields_ = [('id', ctypes.c_uint32), ('type', ctypes.c_uint32), ('name', ctypes.c_char * 32),
                ('minimum', ctypes.c_int32), ('maximum', ctypes.c_int32), ('step', ctypes.c_int32),
                ('default_value', ctypes.c_int32), ('flags', ctypes.c_uint32), ('reserved', ctypes.c_uint32 * 2)]


class Control(ctypes.Structure):
    _fields_ = [('id', ctypes.c_uint32), ('value', ctypes.c_int32)]


class QueryMenu(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [('name', ctypes.c_char * 32), ('value', ctypes.c_int64)]
    _pack_ = 1
    _fields_ = [('id', ctypes.c_uint32), ('index', ctypes.c_uint32), ('u', _U), ('reserved', ctypes.c_uint32)]


def _iowr(nr, size):
    return (3 << 30) | (size << 16) | (ord('V') << 8) | nr


VIDIOC_QUERYCTRL = _iowr(36, ctypes.sizeof(QueryCtrl))
VIDIOC_G_CTRL = _iowr(27, ctypes.sizeof(Control))
VIDIOC_S_CTRL = _iowr(28, ctypes.sizeof(Control))
VIDIOC_QUERYMENU = _iowr(37, ctypes.sizeof(QueryMenu))


def norm(name):
    return re.sub(r'_+', '_', re.sub(r'[^a-z0-9]', '_', name.lower())).strip('_')


class Cam:
    def __init__(self, dev=DEV):
        self.dev = dev
        self.fd = os.open(dev, os.O_RDWR | os.O_NONBLOCK)
        self.ctrls = self._enum()

    def close(self):
        os.close(self.fd)

    def _enum(self):
        out, q = {}, QueryCtrl()
        q.id = V4L2_CTRL_FLAG_NEXT_CTRL
        while True:
            try:
                fcntl.ioctl(self.fd, VIDIOC_QUERYCTRL, q)
            except OSError:
                break
            if q.type != 6 and not (q.flags & V4L2_CTRL_FLAG_DISABLED):
                nm = norm(q.name.decode(errors='ignore'))
                out[nm] = {'id': q.id, 'type': TYPES.get(q.type, str(q.type)), 'min': q.minimum, 'max': q.maximum,
                           'step': q.step, 'default': q.default_value, 'flags': q.flags,
                           'menu': self._menu(q) if q.type == 3 else None}
            q.id = q.id | V4L2_CTRL_FLAG_NEXT_CTRL
        return out

    def _menu(self, q):
        items = {}
        for i in range(q.minimum, q.maximum + 1):
            m = QueryMenu(); m.id = q.id; m.index = i
            try:
                fcntl.ioctl(self.fd, VIDIOC_QUERYMENU, m)
                items[i] = m.u.name.decode(errors='ignore')
            except OSError:
                pass
        return items

    def get(self, name):
        c = Control(); c.id = self.ctrls[name]['id']
        fcntl.ioctl(self.fd, VIDIOC_G_CTRL, c)
        return c.value

    def set(self, name, value):
        if name not in self.ctrls:
            return False, '없는 컨트롤'
        info = self.ctrls[name]
        v = int(value)
        if info['type'] in ('int', 'bool', 'menu') and not (info['min'] <= v <= info['max']):
            return False, f'범위 밖 ({info["min"]}~{info["max"]})'
        c = Control(); c.id = info['id']; c.value = v
        try:
            fcntl.ioctl(self.fd, VIDIOC_S_CTRL, c)
        except OSError as e:
            return False, f'설정 실패: {e.strerror}'
        return True, f'→ {self.get(name)}'


# 공지: 자동 WB · 자동 노출은 끈다 → 저장 파일에 자동이 켜진 값이 남아 있어도 이 값으로 적용
FORCE_MANUAL = {'white_balance_automatic': 0, 'auto_exposure': 1, 'exposure_dynamic_framerate': 0,
                'focus_automatic_continuous': 0}


def load_preset():
    preset = DEFAULT_PRESET
    if os.path.exists(PRESET):
        with open(PRESET) as f:
            preset = json.load(f)
    return [[n, FORCE_MANUAL.get(n, v)] for n, v in preset]


def apply_preset(dev=DEV, preset=None, verbose=True):
    cam = Cam(dev)
    res = []
    for name, val in (preset or load_preset()):
        if name not in cam.ctrls:
            res.append((name, val, False, '없음(건너뜀)'))
            continue
        ok, msg = cam.set(name, val)
        res.append((name, val, ok, msg))
    cam.close()
    if verbose:
        for name, val, ok, msg in res:
            print(f'  {"OK " if ok else "-- "} {name}={val} {msg}')
    return res


def gst_extra_controls(dev=DEV, preset=None):
    cam = Cam(dev)
    parts = [f'{n}={v}' for n, v in (preset or load_preset()) if n in cam.ctrls]
    cam.close()
    return 'c,' + ','.join(parts) if parts else ''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['list', 'set', 'preset', 'save', 'gst', 'json'])
    ap.add_argument('kv', nargs='*')
    ap.add_argument('--dev', default=DEV)
    a = ap.parse_args()
    if a.cmd == 'preset':
        print(f'[camctl] {a.dev} 에 preset 적용 ({PRESET if os.path.exists(PRESET) else "기본값"})')
        apply_preset(a.dev)
        return
    if a.cmd == 'gst':
        print(gst_extra_controls(a.dev))
        return
    cam = Cam(a.dev)
    if a.cmd == 'list':
        for n, c in cam.ctrls.items():
            try:
                v = cam.get(n)
            except OSError:
                v = '?'
            extra = f' menu={c["menu"]}' if c['menu'] else ''
            inact = ' (inactive)' if c['flags'] & V4L2_CTRL_FLAG_INACTIVE else ''
            print(f'{n:34s} {c["type"]:6s} min={c["min"]} max={c["max"]} step={c["step"]} default={c["default"]} value={v}{inact}{extra}')
    elif a.cmd == 'json':
        print(json.dumps({n: cam.get(n) for n in cam.ctrls}, ensure_ascii=False))
    elif a.cmd == 'set':
        for kv in a.kv:
            n, v = kv.split('=')
            ok, msg = cam.set(norm(n), v)
            print(f'  {"OK " if ok else "-- "} {n}={v} {msg}')
    elif a.cmd == 'save':
        keys = [k for k, _ in DEFAULT_PRESET]
        cur = [[k, FORCE_MANUAL.get(k, cam.get(k))] for k in keys if k in cam.ctrls]
        with open(PRESET, 'w') as f:
            json.dump(cur, f, indent=1)
        print(f'[camctl] 저장: {PRESET}\n' + json.dumps(cur))
    cam.close()


if __name__ == '__main__':
    main()
