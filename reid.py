# -*- coding: utf-8 -*-
"""
v10 재식별(re-ID) 임베딩 — 사람 크롭 → 2048차원 옷차림 특징 (L2 정규화)

모델: fast-reid BoT ResNet50-IBN-a, MSMT17(15대 카메라 · 실내외 · 4,101명)으로 학습된 공개 가중치(Apache-2.0)를
      개발 PC에서 직접 정의한 같은 구조로 읽어(안전 로더) ONNX로 내보냄 → models/reid_r50ibn_256x128.onnx (입력 1×3×256×128 RGB 0–255)
      보드: 처음 쓸 때 trtexec FP16 엔진(models/reid_r50ibn_256x128_fp16.engine)을 만들어 TensorRT로 (크롭 1장 수 ms) · 실패하면 OpenCV DNN(CPU)
얼굴: 크롭은 관절(코·눈·귀) 주변을 흐린 뒤 넣음 (공지: 얼굴 인식 금지 — 판정 근거는 옷차림·소지품)
쓰임: 주인 크롭들과 반출자 크롭들의 평균 거리 ÷ 각자 크롭끼리 거리 = '같은 사람 변동 대비 비율' (core.py `_reid_ratio`)
"""
import os
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(HERE, 'models', 'reid_r50ibn_256x128.onnx')


class ReID:
    def __init__(self, backend='auto', onnx=ONNX):
        self.backend_name = None
        eng = onnx.replace('.onnx', '_fp16.engine')
        if backend in ('auto', 'trt'):
            try:
                if not os.path.exists(eng):
                    self._build(onnx, eng)
                from detector import TRTBackend
                self.net = TRTBackend(eng)
                self.backend_name = 'trt'
            except Exception as e:  # noqa — TensorRT가 없거나 엔진을 못 만들면 CPU로
                if backend == 'trt':
                    raise
                self._err = repr(e)[:200]
        if self.backend_name is None:
            if backend == 'ort':
                import onnxruntime as ort
                s = ort.InferenceSession(onnx, providers=['CPUExecutionProvider'])
                self.net = lambda x, s=s: s.run(None, {'images': x})[0]
                self.backend_name = 'ort'
            else:
                n = cv2.dnn.readNetFromONNX(onnx)

                def run(x, n=n):
                    n.setInput(x)
                    return n.forward()
                self.net = run
                self.backend_name = 'cv2'

    @staticmethod
    def _build(onnx, eng):
        import shutil, subprocess
        exe = shutil.which('trtexec') or '/usr/src/tensorrt/bin/trtexec'
        if not os.path.exists(exe):
            raise RuntimeError('trtexec 없음')
        print(f'[reid] TensorRT 엔진을 만듭니다 (처음 한 번, 1–3분): {os.path.basename(eng)}', flush=True)
        r = subprocess.run([exe, f'--onnx={onnx}', f'--saveEngine={eng}.tmp', '--fp16'], capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(eng + '.tmp'):
            raise RuntimeError('trtexec 실패: ' + (r.stdout + r.stderr)[-400:])
        os.replace(eng + '.tmp', eng)

    def __call__(self, img_bgr):
        x = cv2.resize(img_bgr, (128, 256), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None]
        f = np.asarray(self.net(np.ascontiguousarray(x)), np.float32).reshape(-1)
        return f / max(1e-6, float(np.linalg.norm(f)))
