# -*- coding: utf-8 -*-
"""
촬영 전 카메라 점검 (공지 11–12쪽: 자동 WB·노출 끄기, 흰 종이가 희게) — 사진은 저장하지 않고 숫자만 출력한다.

  python3 camcheck.py              # 지금 설정 그대로 한 장 찍어 밝기·포화·색 치우침 확인
  python3 camcheck.py --auto-wb    # 자동 WB를 잠깐 켜서 카메라가 고른 색온도를 읽은 뒤, 그 값으로 '수동 고정' 하고 저장

판정 기준 (빈 책상 화면):
  · 자동 WB = 0, 자동 노출 = 1(Manual) 이어야 함
  · 포화(255에 붙은 픽셀) < 2 %   → 넘으면 exposure_time_absolute 를 낮춤 (예: 200 → 120)
  · 밝기 평균 90–170
  · 흰 벽·흰 종이(가장 밝은 10 %)의 R/G, B/G 가 0.92–1.08  → 벗어나면 white_balance_temperature 조정
    (R/G가 크면 붉음 → 온도를 낮춤, B/G가 크면 푸름 → 온도를 높임). 정확한 색보다 '촬영 내내 일정'이 더 중요.
"""
import argparse, os, sys, time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import camctl  # noqa: E402


def grab(dev=0, n=20):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    f = None
    for _ in range(n):                    # 앞 프레임은 버림 (설정 반영 대기)
        ok, fr = cap.read()
        if ok:
            f = fr
    cap.release()
    return f


def report(f):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    sat = float((f.max(axis=2) >= 250).mean() * 100)
    thr = np.percentile(g, 90)
    m = g >= thr
    b, gg, r = [float(f[..., i][m].mean()) for i in range(3)]
    rg, bg = r / max(1.0, gg), b / max(1.0, gg)
    ok = sat < 2 and 90 <= g.mean() <= 170 and 0.92 <= rg <= 1.08 and 0.92 <= bg <= 1.08
    print(f'밝기 평균 {g.mean():.0f} · 포화 {sat:.1f}% · 밝은 부분 R/G {rg:.2f} B/G {bg:.2f} → {"OK" if ok else "조정 필요"}')
    if sat >= 2:
        print('  · 포화가 많음 → exposure_time_absolute 를 낮추세요 (예: python3 camctl.py set exposure_time_absolute=120)')
    if g.mean() < 90:
        print('  · 어두움 → gain 을 올리세요 (노출은 333 이하 유지)')
    if rg > 1.08 or bg < 0.92:
        print('  · 붉은/노란 쪽 → white_balance_temperature 를 낮추세요 (예: 300씩)')
    if bg > 1.08 or rg < 0.92:
        print('  · 푸른 쪽 → white_balance_temperature 를 높이세요 (예: 300씩)')
    return ok


KEYS = ('white_balance_automatic', 'white_balance_temperature', 'auto_exposure', 'exposure_time_absolute', 'gain', 'exposure_dynamic_framerate')


def show(cam):
    vals = []
    for k in KEYS:
        if k in cam.ctrls:
            try:
                vals.append(f'{k}={cam.get(k)}')
            except OSError:
                vals.append(f'{k}=?')
    print('지금 설정:', ' · '.join(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--auto-wb', action='store_true')
    ap.add_argument('--dev', default='/dev/video0')
    a = ap.parse_args()
    cam = camctl.Cam(a.dev)
    try:
        if a.auto_wb:
            cam.set('white_balance_automatic', 1)
            grab(n=90)                                  # 약 3초 동안 자동 WB가 맞추게 둠
            try:
                temp = int(cam.get('white_balance_temperature'))
            except (OSError, ValueError, TypeError):
                temp = None
            if not temp or not (2000 <= temp <= 10000):
                temp = 4600
            print(f'자동 WB 뒤 읽힌 색온도: {temp} → 이 값으로 수동 고정 (카메라에 따라 자동일 때 값을 안 알려주면 4600)')
            cam.set('white_balance_automatic', 0)
            cam.set('white_balance_temperature', temp)
            time.sleep(0.5)
        if 'auto_exposure' in cam.ctrls and cam.get('auto_exposure') != 1:
            print('  · 자동 노출이 켜져 있음 → python3 camctl.py set auto_exposure=1 exposure_time_absolute=150')
        show(cam)
    finally:
        cam.close()
    f = grab()
    if f is None:
        print('카메라에서 프레임을 못 받음 (다른 프로그램이 카메라를 쓰는 중인지 확인: fuser /dev/video0)')
        return 1
    if report(f):
        print('→ 이 설정을 저장: python3 camctl.py save   (record_session 이 녹화마다 이 값을 적용)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
