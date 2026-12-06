# -*- coding: utf-8 -*-
"""영상 파일 열기 — 보드의 OpenCV 빌드에 따라 FFMPEG / GStreamer(소프트웨어·하드웨어 디코더) 중 되는 것으로."""
import os, subprocess
import cv2


def _gst_has(el):
    try:
        return subprocess.run(['gst-inspect-1.0', el], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


def candidates(path):
    ext = os.path.splitext(path)[1].lower()
    c = [('default', lambda: cv2.VideoCapture(path)),
         ('ffmpeg', lambda: cv2.VideoCapture(path, cv2.CAP_FFMPEG))]
    sink = 'videoconvert ! video/x-raw,format=BGR ! appsink drop=false sync=false'
    c.append(('gst-decodebin', lambda: cv2.VideoCapture(f'filesrc location="{path}" ! decodebin ! {sink}', cv2.CAP_GSTREAMER)))
    if ext == '.mp4':
        c.append(('gst-nvv4l2', lambda: cv2.VideoCapture(
            f'filesrc location="{path}" ! qtdemux ! h264parse ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! {sink}',
            cv2.CAP_GSTREAMER)))
    if ext == '.mkv':
        c.append(('gst-mjpeg', lambda: cv2.VideoCapture(
            f'filesrc location="{path}" ! matroskademux ! jpegdec ! {sink}', cv2.CAP_GSTREAMER)))
    return c


_cache = {}


def open_video(path, verbose=False):
    """(cap, 방법 이름). 첫 프레임을 실제로 읽어 확인한 뒤 처음으로 되돌린다."""
    ext = os.path.splitext(path)[1].lower()
    order = candidates(path)
    if ext in _cache:                       # 같은 확장자는 지난번에 성공한 방법부터
        order.sort(key=lambda x: x[0] != _cache[ext])
    for name, fn in order:
        try:
            cap = fn()
        except Exception:  # noqa
            continue
        if cap is not None and cap.isOpened():
            ok, f = cap.read()
            if ok and f is not None:
                cap.release()
                cap = fn()                   # 처음부터 다시
                _cache[ext] = name
                if verbose:
                    print(f'[video] {os.path.basename(path)} ← {name}')
                return cap, name
            cap.release()
    raise RuntimeError(f'영상을 열 수 없습니다: {path} (OpenCV FFMPEG/GStreamer 디코더 확인: python3 video.py {path})')


if __name__ == '__main__':
    import sys
    for p in sys.argv[1:]:
        print(p)
        for name, fn in candidates(p):
            cap = fn()
            ok = cap.isOpened() and cap.read()[0]
            n = 0
            if ok:
                while cap.grab():
                    n += 1
            print(f'  {name:14s} {"OK " if ok else "-- "} frames≈{n + 1 if ok else 0}')
            cap.release()
