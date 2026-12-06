# -*- coding: utf-8 -*-
"""
상위 판정 후보 (v6): CNN 임베딩 거리 — 'ReID 임베딩'의 대용 (공지 8쪽: 상위 판정 예 ReID 임베딩 · 질감 특징 · VLM)

추가 모델을 받지 않고(보드에 인터넷 없음) 이미 쓰는 YOLO11n의 중간 특징을 사람 크롭 묘사자로 쓴다.
  models/yolo11n_320_feat.onnx = yolo11n_320.onnx + 중간 출력 4개(model.4/6/8/10) — 개발 PC에서 onnx로 출력만 추가 (가중치 동일)
  사람 크롭(밝기만 보정) → 320 레터박스 → 층별 특징을 사람 영역에서 전체·위 절반·아래 절반 평균 → L2 정규화
  주인 크롭들 ↔ 반출자 크롭들 평균 코사인 거리(between)를 같은 사람 크롭끼리 거리(within)로 나눈 비율 → 기준값(LOO)과 비교
얼굴은 쓰지 않는다 (사람 박스 전체를 평균하고, 판정 근거는 옷이 차지하는 영역이 대부분).
CPU(OpenCV DNN)로 크롭 1장 약 30–60 ms. 상위 판정 때만 부르므로 비용이 작다.
"""
import math
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAYERS = {'m4': '/model.4/cv2/act/Mul_output_0', 'm6': '/model.6/cv2/act/Mul_output_0',
          'm8': '/model.8/cv2/act/Mul_output_0', 'm10': '/model.10/cv2/act/Mul_output_0'}
S = 320


class Embedder:
    def __init__(self, path=None, enhance=True):
        path = path or os.path.join(HERE, 'models', 'yolo11n_320_feat.onnx')
        self.net = cv2.dnn.readNetFromONNX(path)
        self.names = list(self.net.getUnconnectedOutLayersNames())
        self.enhance = enhance

    def embed(self, crop):
        """크롭 1장 → {층_부위: L2 정규화 벡터}"""
        if self.enhance:
            from vlm import enhance_crop
            crop = enhance_crop(crop)
        h, w = crop.shape[:2]
        s = S / max(h, w)
        nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
        img = np.full((S, S, 3), 114, np.uint8)
        y0, x0 = (S - nh) // 2, (S - nw) // 2
        img[y0:y0 + nh, x0:x0 + nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (S, S), swapRB=True)
        self.net.setInput(blob)
        outs = dict(zip(self.names, self.net.forward(self.names)))
        vec = {}
        for k, name in LAYERS.items():
            fm = outs[name][0]                                   # C × h × w
            c, fh, fw = fm.shape
            r = fh / S
            ya, yb = int(math.floor(y0 * r)), max(int(math.floor(y0 * r)) + 1, int(math.ceil((y0 + nh) * r)))
            xa, xb = int(math.floor(x0 * r)), max(int(math.floor(x0 * r)) + 1, int(math.ceil((x0 + nw) * r)))
            reg = fm[:, ya:yb, xa:xb]
            mid = max(1, int(round(reg.shape[1] * 0.55)))
            for part, sub in (('all', reg), ('up', reg[:, :mid]), ('low', reg[:, mid:] if reg.shape[1] > mid else reg)):
                v = sub.reshape(c, -1).mean(1)
                vec[f'{k}_{part}'] = v / (np.linalg.norm(v) + 1e-8)
        return vec


def cos_d(a, b):
    return float(1.0 - np.dot(a, b))


def pair_scores(O, T, keys):
    """O, T: 사람별 임베딩 리스트 → {key: (between, within)} — within이 없으면 None"""
    out = {}
    for k in keys:
        bt = [cos_d(o[k], t[k]) for o in O for t in T]
        wi = [cos_d(X[i][k], X[j][k]) for X in (O, T) for i in range(len(X)) for j in range(i + 1, len(X))]
        out[k] = (float(np.mean(bt)), float(np.mean(wi)) if wi else None)
    return out


def emb_score(O, T, key='m8_all', eps=0.01):
    """판정 값: log((between+eps)/(within+eps)) — 같은 사람 크롭끼리의 차이 대비 주인–반출자 차이 (장면·조명마다 눈금 자동 조정)"""
    b, w = pair_scores(O, T, [key])[key]
    if w is None:                                   # 크롭이 1장씩뿐 → 같은 사람 거리를 못 잼 → 비율 0 (기준값을 정할 때와 같은 정의)
        return 0.0, b, None
    return math.log((b + eps) / (w + eps)), b, w
