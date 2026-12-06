# -*- coding: utf-8 -*-
"""
부위별 옷 비교 (v6.3 실험) — 사람 크롭에서 관절(YOLO11n-pose, OpenCV DNN)을 찾아
팔뚝·위팔·목/옷깃·몸통·머리 위 부위를 같은 기준으로 잘라, 색이 아니라 '모양' 특징(피부 비율·질감·경계)을 비교한다.

  같은 옷 계열(소매 걷기, 머플러 등)은 사람 전체 평균으로는 차이가 묻힌다 → 부위별로 보고, 가장 다른 부위로 판단.
  크롭 이미지는 메모리에서만 쓰고 저장하지 않는다 (숫자만 반환).
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
POSE_ONNX = os.path.join(HERE, 'models', 'yolo11n-pose_320.onnx')
KP = ['nose', 'leye', 'reye', 'lear', 'rear', 'lsho', 'rsho', 'lelb', 'relb', 'lwri', 'rwri', 'lhip', 'rhip', 'lknee', 'rknee', 'lank', 'rank']
K = {n: i for i, n in enumerate(KP)}
PARTS = ['forearm_l', 'forearm_r', 'uparm_l', 'uparm_r', 'neck', 'shoulders', 'torso', 'head']


class Pose:
    def __init__(self, path=POSE_ONNX, size=320):
        self.net = cv2.dnn.readNetFromONNX(path)
        self.size = size

    def __call__(self, img):
        """사람 크롭 1장 → (17,3) 관절 [x, y, conf] (크롭 좌표) 또는 None"""
        h, w = img.shape[:2]
        s = self.size / max(h, w)
        nh, nw = int(round(h * s)), int(round(w * s))
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.size, self.size), swapRB=True)
        self.net.setInput(blob)
        out = self.net.forward()[0]                        # (56, N): cx cy w h conf + 17*(x y v)
        i = int(np.argmax(out[4]))
        if out[4, i] < 0.25:
            return None
        kp = out[5:, i].reshape(17, 3).copy()
        kp[:, 0] = (kp[:, 0] - left) / s
        kp[:, 1] = (kp[:, 1] - top) / s
        return kp


def view_of(kp, thr=0.4):
    """앞/뒤/옆: 어깨 좌우 순서(앞모습이면 사람의 왼어깨가 화면 오른쪽) + 얼굴 관절"""
    ls, rs = kp[K['lsho']], kp[K['rsho']]
    face = max(kp[K['nose'], 2], kp[K['leye'], 2], kp[K['reye'], 2])
    if ls[2] < thr or rs[2] < thr:
        return 'side'
    sw = abs(ls[0] - rs[0])
    if sw < 0.15 * max(1.0, abs(kp[K['lhip'], 1] - ls[1]) + 1e-6) and face < 0.5:
        return 'side'
    if ls[0] > rs[0]:
        return 'front' if face >= 0.3 or sw > 0 else 'back'
    return 'back'


def _seg_mask(shape, p, q, width):
    m = np.zeros(shape[:2], np.uint8)
    cv2.line(m, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), 1, max(2, int(width)))
    return m.astype(bool)


def _poly_mask(shape, pts):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(pts)).astype(np.int32)], 1)
    return m.astype(bool)


def part_masks(img, kp, c=0.35):
    """부위 마스크 dict (관절이 안 보이면 그 부위는 없음)"""
    H, W = img.shape[:2]
    ok = lambda *n: all(kp[K[x], 2] >= c for x in n)   # noqa: E731
    P = lambda n: kp[K[n], :2]                          # noqa: E731
    out = {}
    for side in ('l', 'r'):
        sh, el, wr = f'{side}sho', f'{side}elb', f'{side}wri'
        if ok(sh, el):
            L = np.linalg.norm(P(el) - P(sh))
            out[f'uparm_{side}'] = _seg_mask(img.shape, P(sh) + 0.15 * (P(el) - P(sh)), P(el), max(6, 0.38 * L))
            if ok(wr):
                L2 = np.linalg.norm(P(wr) - P(el))
                out[f'forearm_{side}'] = _seg_mask(img.shape, P(el) + 0.1 * (P(wr) - P(el)), P(wr), max(6, 0.40 * L2))
    if ok('lsho', 'rsho'):
        a, b = P('lsho'), P('rsho')
        sw = np.linalg.norm(a - b)
        y0 = (a[1] + b[1]) / 2
        xs = sorted([a[0], b[0]])
        x0, x1 = xs[0] + 0.2 * sw, xs[1] - 0.2 * sw
        top = y0 - 0.45 * sw
        if kp[K['nose'], 2] >= c:
            top = max(top, kp[K['nose'], 1] + 0.15 * sw)            # 얼굴은 빼고
        bot = y0 + 0.18 * sw
        if bot - top > 4 and x1 - x0 > 4:
            out['neck'] = _poly_mask(img.shape, [(x0, top), (x1, top), (x1, bot), (x0, bot)])
        # 어깨띠: 양 어깨를 잇는 띠 (머플러·숄·가방끈이 걸리는 자리, 뒷모습에서도 보임)
        out['shoulders'] = _poly_mask(img.shape, [(xs[0], y0 - 0.15 * sw), (xs[1], y0 - 0.15 * sw), (xs[1], y0 + 0.25 * sw), (xs[0], y0 + 0.25 * sw)])
        hh = y0 - 0.9 * sw
        out['head'] = _poly_mask(img.shape, [(xs[0] + 0.1 * sw, max(0, hh - 0.5 * sw)), (xs[1] - 0.1 * sw, max(0, hh - 0.5 * sw)),
                                             (xs[1] - 0.1 * sw, max(1, hh)), (xs[0] + 0.1 * sw, max(1, hh))])
        if ok('lhip', 'rhip'):
            c4 = [a, b, P('rhip'), P('lhip')]
            ctr = np.mean(c4, axis=0)
            c4 = [ctr + 0.8 * (p - ctr) for p in c4]
            c4[0] = c4[0] + np.array([0, 0.1 * sw]); c4[1] = c4[1] + np.array([0, 0.1 * sw])
            out['torso'] = _poly_mask(img.shape, c4)
    return {k: v for k, v in out.items() if v.sum() >= 30}


def _skin(img):
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    cr, cb = ycc[..., 1].astype(int), ycc[..., 2].astype(int)
    return (cr >= 135) & (cr <= 175) & (cb >= 80) & (cb <= 130) & (hsv[..., 1] >= 25) & (ycc[..., 0] >= 50)


def _lbp(gray):
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    code = np.zeros_like(c, np.uint8)
    nb = [g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:], g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2]]
    for i, n in enumerate(nb):
        code |= ((n >= c + 3).astype(np.uint8) << i)
    return np.pad(code, 1)


_UNI = None


def _uniform_map():
    global _UNI
    if _UNI is None:
        m = np.zeros(256, np.uint8)
        for v in range(256):
            b = [(v >> i) & 1 for i in range(8)]
            tr = sum(b[i] != b[(i + 1) % 8] for i in range(8))
            m[v] = sum(b) if tr <= 2 else 9                  # 0~8: 균일 패턴(켜진 비트 수), 9: 나머지
        _UNI = m
    return _UNI


def part_features(img, masks):
    """부위별 숫자 특징: 피부 비율, Lab 평균, 질감(LBP 10칸), 경계 방향(8칸), 경계 밀도"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    skin = _skin(img)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 8
    lbp = _uniform_map()[_lbp(gray)]
    out = {}
    for name, m in masks.items():
        n = int(m.sum())
        lbp_h = np.bincount(lbp[m], minlength=10)[:10].astype(np.float32)
        lbp_h /= max(1.0, lbp_h.sum())
        mm, aa = mag[m], ang[m]
        ori = np.bincount(np.minimum(aa.astype(int), 7), weights=mm, minlength=8)[:8].astype(np.float32)
        ori /= max(1e-6, ori.sum())
        out[name] = {'n': n, 'skin': round(float(skin[m].mean()), 4),
                     'lab': [round(float(v), 2) for v in lab[m].mean(0)],
                     'lab_sd': [round(float(v), 2) for v in lab[m].std(0)],
                     'lbp': [round(float(v), 4) for v in lbp_h], 'ori': [round(float(v), 4) for v in ori],
                     'edge': round(float((mm > 40).mean()), 4)}
    return out


def crop_record(pose, img):
    """크롭 1장 → {'view', 'kp', 'parts'} (숫자만)"""
    kp = pose(img)
    if kp is None:
        return {'view': None, 'parts': {}}
    masks = part_masks(img, kp)
    return {'view': view_of(kp), 'kp': [[round(float(x), 1), round(float(y), 1), round(float(c), 2)] for x, y, c in kp],
            'hw': list(img.shape[:2]), 'parts': part_features(img, masks)}


def part_embeddings(embedder, img, masks, layers=('m4', 'm6')):
    """부위별 CNN 특징: 크롭 전체를 YOLO 특징망에 한 번 넣고, 각 부위 마스크 아래 특징만 평균 (mask pooling) → L2 정규화"""
    from emb import LAYERS, S
    crop = img
    if embedder.enhance:
        from vlm import enhance_crop
        crop = enhance_crop(img)
    h, w = crop.shape[:2]
    s = S / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    canvas = np.full((S, S, 3), 114, np.uint8)
    y0, x0 = (S - nh) // 2, (S - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    embedder.net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255.0, (S, S), swapRB=True))
    outs = dict(zip(embedder.names, embedder.net.forward(embedder.names)))
    res = {}
    for name, m in masks.items():
        big = np.zeros((S, S), np.float32)
        big[y0:y0 + nh, x0:x0 + nw] = cv2.resize(m.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
        for L in layers:
            fm = outs[LAYERS[L]][0]
            c, fh, fw = fm.shape
            wm = cv2.resize(big, (fw, fh), interpolation=cv2.INTER_AREA)
            if wm.sum() < 0.5:
                continue
            v = (fm * wm[None]).reshape(c, -1).sum(1) / wm.sum()
            res[f'{name}|{L}'] = v / (np.linalg.norm(v) + 1e-8)
    return res


def upper_crop(img, kp):
    """머리 위 ~ 가슴 (관절이 없으면 위쪽 45%) — 보드 측정 때와 같은 자르기"""
    H, W = img.shape[:2]
    if kp is not None and kp[5, 2] > 0.35 and kp[6, 2] > 0.35:
        sw = abs(kp[5, 0] - kp[6, 0])
        ys = (kp[5, 1] + kp[6, 1]) / 2
        x0, x1 = min(kp[5, 0], kp[6, 0]) - 0.45 * sw, max(kp[5, 0], kp[6, 0]) + 0.45 * sw
        y0, y1 = ys - 1.4 * sw, ys + 0.9 * sw
        x0, x1, y0, y1 = int(max(0, x0)), int(min(W, x1)), int(max(0, y0)), int(min(H, y1))
        if x1 - x0 > 16 and y1 - y0 > 16:
            return img[y0:y1, x0:x1]
    return img[:int(H * 0.45)]


def blur_face(img, kp, c=0.3):
    """얼굴 가리기 (공지: 얼굴 인식 금지 · 판정 근거는 옷차림) — VLM에 보내기 전에 얼굴 관절(코·눈·귀) 주변을 강하게 흐림.
    뒷모습처럼 얼굴 관절이 2개 미만이면 그대로 둔다."""
    if kp is None:
        return img
    pts = [kp[i, :2] for i in range(5) if kp[i, 2] >= c]
    if len(pts) < 2:
        return img
    pts = np.array(pts, np.float32)
    H, W = img.shape[:2]
    sw = abs(kp[5, 0] - kp[6, 0]) if kp[5, 2] >= c and kp[6, 2] >= c else 0.0
    span = max(float(np.ptp(pts[:, 0])) * 1.8, 0.45 * sw, 0.12 * W, 12.0)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    x0, x1 = int(max(0, cx - span / 2)), int(min(W, cx + span / 2))
    y0, y1 = int(max(0, cy - 0.65 * span)), int(min(H, cy + 0.55 * span))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return img
    out = img.copy()
    roi = out[y0:y1, x0:x1]
    small = cv2.resize(roi, (max(1, (x1 - x0) // 10), max(1, (y1 - y0) // 10)), interpolation=cv2.INTER_AREA)
    out[y0:y1, x0:x1] = cv2.GaussianBlur(cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR), (0, 0), 3)
    return out
