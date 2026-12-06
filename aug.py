# -*- coding: utf-8 -*-
"""
견고성 검사용 영상 변형 (v6) — '새 장소 · 새 조명 · 새 각도'를 녹화 클립으로 흉내 낸다.
학습·튜닝이 아니라 '처음 보는 조건에서도 판정이 유지되는가'를 재는 데 쓴다 (pipeline.py --aug 이름).

  조명 : dark(어두움 ×0.55) · bright(밝음 ×1.6, 포화) · gamma_dark · gamma_bright · lowcon(대비 낮음)
         warm · cool(화이트밸런스 틀어짐) · drift(클립 동안 점점 밝아짐 → 주인과 반출자가 다른 조명) · flicker(밝기 출렁임)
  화질 : blur · noise · jpeg(강한 압축) · down(해상도 절반 카메라)
  구도 : flip(좌우 반전) · zoom(가까운 카메라, 가운데 80%) · wide(먼 카메라, 75%로 줄이고 가장자리 채움) · rot(4° 기울어짐)
"""
import cv2
import numpy as np

NAMES = ['dark', 'bright', 'gamma_dark', 'gamma_bright', 'lowcon', 'warm', 'cool', 'drift', 'flicker',
         'blur', 'noise', 'jpeg', 'down', 'flip', 'zoom', 'wide', 'rot', 'blackout', 'freeze']
# v6.7 고장 주입: blackout = 카메라 끊김(2초 검은 화면) · freeze = 카메라 멈춤(2초 같은 프레임) — 클립마다 정해진 무작위 시각(6초~끝-6초)
FAULT_SEC = 2.0
_FROZEN = {}


def fault_window(key, clip_s):
    import zlib
    r = (zlib.crc32(key.encode()) % 10000) / 10000.0
    a = 6.0 + r * max(0.0, clip_s - 12.0)
    return a, a + FAULT_SEC
_LUT = {}


def _lut(name, fn):
    if name not in _LUT:
        _LUT[name] = np.clip(fn(np.arange(256, dtype=np.float32)), 0, 255).astype(np.uint8)
    return _LUT[name]


def _gain(f, g):
    return cv2.convertScaleAbs(f, alpha=g, beta=0)


def augment(f, name, t=0.0, clip_s=40.0, idx=0, key=''):
    if not name or name == 'none':
        return f
    h, w = f.shape[:2]
    if name in ('blackout', 'freeze'):
        a, b = fault_window(key, clip_s)
        if not (a <= t < b):
            _FROZEN.pop(key, None)
            return f
        if name == 'blackout':
            return np.zeros_like(f)
        if key not in _FROZEN:
            _FROZEN[key] = f.copy()
        return _FROZEN[key]
    if name == 'dark':
        return _gain(f, 0.55)
    if name == 'bright':
        return _gain(f, 1.6)
    if name == 'gamma_dark':
        return cv2.LUT(f, _lut(name, lambda x: 255 * (x / 255) ** 1.6))
    if name == 'gamma_bright':
        return cv2.LUT(f, _lut(name, lambda x: 255 * (x / 255) ** 0.6))
    if name == 'lowcon':
        return cv2.LUT(f, _lut(name, lambda x: 128 + (x - 128) * 0.6))
    if name in ('warm', 'cool'):
        k = np.array([0.8, 1.0, 1.2] if name == 'warm' else [1.2, 1.0, 0.8], np.float32)     # BGR
        return np.clip(f.astype(np.float32) * k, 0, 255).astype(np.uint8)
    if name == 'drift':                       # 0초 ×0.85 → 끝 ×1.35 (창가 햇빛·조명 변화)
        return _gain(f, 0.85 + 0.5 * min(max(t / max(clip_s, 1.0), 0.0), 1.0))
    if name == 'flicker':
        return _gain(f, 1.0 + 0.08 * np.sin(2 * np.pi * t / 1.7))
    if name == 'blur':
        return cv2.GaussianBlur(f, (7, 7), 0)
    if name == 'noise':
        rng = np.random.default_rng(idx)
        return np.clip(f.astype(np.int16) + rng.normal(0, 10, f.shape).astype(np.int16), 0, 255).astype(np.uint8)
    if name == 'jpeg':
        return cv2.imdecode(cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 25])[1], cv2.IMREAD_COLOR)
    if name == 'down':
        s = cv2.resize(f, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        return cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR)
    if name == 'flip':
        return cv2.flip(f, 1)
    if name == 'zoom':
        cw, ch = int(w * 0.8), int(h * 0.8)
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        return cv2.resize(f[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    if name == 'wide':
        s = cv2.resize(f, (int(w * 0.75), int(h * 0.75)), interpolation=cv2.INTER_AREA)
        y0, x0 = (h - s.shape[0]) // 2, (w - s.shape[1]) // 2
        return cv2.copyMakeBorder(s, y0, h - s.shape[0] - y0, x0, w - s.shape[1] - x0, cv2.BORDER_REPLICATE)
    if name == 'rot':
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 4.0, 1.06)
        return cv2.warpAffine(f, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    raise ValueError(f'알 수 없는 변형: {name} (가능: {", ".join(NAMES)})')
