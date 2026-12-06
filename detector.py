# -*- coding: utf-8 -*-
"""
S1 사람 검출기 — YOLO11n ONNX/TensorRT, torch 없이 동작한다.

백엔드
  trt : TensorRT 엔진(.engine) + ctypes로 부른 libcudart (Jetson odai 계정, pycuda 불필요)
  cv2 : OpenCV DNN으로 ONNX 직접 실행 (CPU, 느림 — 결과 확인·비상용)
  ort : onnxruntime (개발 PC/컨테이너 테스트용)

사용 예
  python3 detector.py bench --engine models/yolo11n_640_fp16.engine --images frames/*.jpg
  python3 detector.py compare --engine models/yolo11n_640_fp16.engine --onnx models/yolo11n_640.onnx --image a.jpg
"""
import argparse, ctypes, glob, json, os, statistics, sys, time
import numpy as np
import cv2

PINNED = os.environ.get('THEFT_PINNED', '1') != '0'     # 0이면 일반 메모리 (비교 실험용)

COCO = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
        'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
        'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
        'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
        'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
        'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
        'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
        'teddy bear', 'hair drier', 'toothbrush']


# ------------------------------------------------------------------ CUDA runtime (ctypes)
def _load_cudart():
    cands = ['libcudart.so', 'libcudart.so.12']
    for pat in ('/usr/local/cuda/lib64/libcudart.so*', '/usr/local/cuda*/lib64/libcudart.so*',
                '/usr/local/cuda*/targets/*/lib/libcudart.so*', '/usr/lib/aarch64-linux-gnu/libcudart.so*'):
        cands += sorted(glob.glob(pat))
    err = None
    for c in cands:
        try:
            return ctypes.CDLL(c)
        except OSError as e:
            err = e
    raise OSError(f'libcudart를 찾지 못했습니다 ({err}). ~/.bashrc에 LD_LIBRARY_PATH=/usr/local/cuda/lib64 등록 확인')


class Cuda:
    H2D, D2H = 1, 2

    def __init__(self):
        L = self.lib = _load_cudart()
        vp, sz = ctypes.c_void_p, ctypes.c_size_t
        L.cudaMalloc.argtypes = [ctypes.POINTER(vp), sz]
        L.cudaFree.argtypes = [vp]
        L.cudaMemcpyAsync.argtypes = [vp, vp, sz, ctypes.c_int, vp]
        L.cudaStreamCreate.argtypes = [ctypes.POINTER(vp)]
        L.cudaStreamSynchronize.argtypes = [vp]
        L.cudaStreamDestroy.argtypes = [vp]
        L.cudaGetErrorString.restype = ctypes.c_char_p
        L.cudaGetErrorString.argtypes = [ctypes.c_int]
        L.cudaHostAlloc.argtypes = [ctypes.POINTER(vp), sz, ctypes.c_uint]
        L.cudaFreeHost.argtypes = [vp]

    def _ok(self, r, what):
        if r != 0:
            raise RuntimeError(f'{what} 실패: {self.lib.cudaGetErrorString(r).decode()} (code {r})')

    def malloc(self, n):
        p = ctypes.c_void_p()
        self._ok(self.lib.cudaMalloc(ctypes.byref(p), int(n)), 'cudaMalloc')
        return p

    def free(self, p):
        self.lib.cudaFree(p)

    def host_array(self, shape, dtype):
        """페이지 고정(pinned) 호스트 메모리 → 복사(H2D/D2H)가 빨라진다. 실패하면 일반 numpy 배열."""
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        p = ctypes.c_void_p()
        if self.lib.cudaHostAlloc(ctypes.byref(p), n, 0) != 0 or not p.value:
            return np.empty(shape, dtype=dtype), False
        buf = (ctypes.c_byte * n).from_address(p.value)
        return np.frombuffer(buf, dtype=dtype).reshape(shape), True

    def stream(self):
        s = ctypes.c_void_p()
        self._ok(self.lib.cudaStreamCreate(ctypes.byref(s)), 'cudaStreamCreate')
        return s

    def h2d(self, dst, arr, stream):
        self._ok(self.lib.cudaMemcpyAsync(dst, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes, self.H2D, stream), 'H2D')

    def d2h(self, arr, src, stream):
        self._ok(self.lib.cudaMemcpyAsync(arr.ctypes.data_as(ctypes.c_void_p), src, arr.nbytes, self.D2H, stream), 'D2H')

    def sync(self, stream):
        self._ok(self.lib.cudaStreamSynchronize(stream), 'cudaStreamSynchronize')


# ------------------------------------------------------------------ backends
class TRTBackend:
    def __init__(self, engine_path):
        import tensorrt as trt
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f'엔진을 읽지 못했습니다: {engine_path} (같은 보드·TensorRT 버전에서 만든 엔진인지 확인)')
        self.ctx = self.engine.create_execution_context()
        self.cuda = Cuda()
        self.stream = self.cuda.stream()
        self.inputs, self.outputs = [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            if any(d < 0 for d in shape):
                raise RuntimeError(f'동적 shape 엔진은 지원하지 않습니다: {name} {shape} (고정 크기로 export)')
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            host, pinned = self.cuda.host_array(shape, dtype) if PINNED else (np.empty(shape, dtype=dtype), False)
            self.pinned = pinned
            dev = self.cuda.malloc(host.nbytes)
            self.ctx.set_tensor_address(name, dev.value)
            item = {'name': name, 'host': host, 'dev': dev}
            (self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs).append(item)
        self.input_shape = self.inputs[0]['host'].shape
        self.imgsz = int(self.input_shape[-1])

    def __call__(self, blob):
        inp = self.inputs[0]
        np.copyto(inp['host'], blob.astype(inp['host'].dtype, copy=False))
        self.cuda.h2d(inp['dev'], inp['host'], self.stream)
        if not self.ctx.execute_async_v3(self.stream.value):
            raise RuntimeError('TensorRT execute_async_v3 실패')
        out = self.outputs[0]
        self.cuda.d2h(out['host'], out['dev'], self.stream)
        self.cuda.sync(self.stream)
        return out['host'].astype(np.float32, copy=False)


class CV2Backend:
    def __init__(self, onnx_path):
        self.net = cv2.dnn.readNetFromONNX(onnx_path)
        self.imgsz = _onnx_imgsz(onnx_path)

    def __call__(self, blob):
        self.net.setInput(blob)
        return self.net.forward()


class ORTBackend:
    def __init__(self, onnx_path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        self.name = self.sess.get_inputs()[0].name
        self.imgsz = int(self.sess.get_inputs()[0].shape[-1])

    def __call__(self, blob):
        return self.sess.run(None, {self.name: blob})[0]


def _onnx_imgsz(path):
    base = os.path.basename(path)
    for tok in base.replace('.', '_').split('_'):
        if tok.isdigit() and int(tok) in (160, 224, 256, 320, 416, 480, 512, 640, 736, 960, 1280):
            return int(tok)
    return 640


# ------------------------------------------------------------------ detector
def letterbox(img, size):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    canvas = np.full((size, size, 3), 114, np.uint8)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, r, left, top


def build_engine(engine_path):
    """models/yolo11n_640_fp16.engine 이 없으면 같은 이름의 ONNX(yolo11n_640.onnx)로 trtexec FP16 엔진을 만든다.
    엔진은 보드·TensorRT 버전마다 다시 만들어야 하므로 제출물에는 ONNX만 넣고 처음 실행 때 만든다."""
    import shutil, subprocess
    onnx = engine_path.replace('_fp16.engine', '.onnx')
    exe = shutil.which('trtexec') or '/usr/src/tensorrt/bin/trtexec'
    if not os.path.exists(onnx) or not os.path.exists(exe):
        raise RuntimeError(f'TensorRT 엔진({engine_path})이 없고 만들 수도 없습니다 (ONNX: {onnx}, trtexec: {exe}). setup.sh를 확인하세요.')
    print(f'[detector] TensorRT 엔진이 없어 새로 만듭니다 (처음 한 번, 수 분): {os.path.basename(engine_path)}', flush=True)
    tmp = engine_path + '.tmp'
    r = subprocess.run([exe, f'--onnx={onnx}', f'--saveEngine={tmp}', '--fp16'], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(tmp):
        raise RuntimeError('trtexec 실패:\n' + (r.stdout + r.stderr)[-1500:])
    os.replace(tmp, engine_path)
    print(f'[detector] 엔진 저장: {engine_path}', flush=True)


class Detector:
    """frame(BGR) → dict(boxes=(N,4) xyxy 원본 좌표, scores=(N,), cls=(N,))"""

    def __init__(self, backend='trt', model=None, conf=0.35, iou=0.5, classes=(0,)):
        if model is None:
            here = os.path.dirname(os.path.abspath(__file__))
            model = os.path.join(here, 'models', 'yolo11n_640_fp16.engine' if backend == 'trt' else 'yolo11n_640.onnx')
        if backend == 'trt' and not os.path.exists(model):
            build_engine(model)                  # 처음 실행하는 보드: ONNX → TensorRT FP16 엔진을 한 번 만든다 (수 분)
        self.backend_name, self.model_path = backend, model
        self.be = {'trt': TRTBackend, 'cv2': CV2Backend, 'ort': ORTBackend}[backend](model)
        self.imgsz = self.be.imgsz
        self.conf, self.iou = conf, iou
        self.classes = None if classes is None else list(classes)
        self.n_calls = 0
        self.t = {'pre': 0.0, 'infer': 0.0, 'post': 0.0}

    def __call__(self, frame):
        t0 = time.perf_counter()
        img, r, left, top = letterbox(frame, self.imgsz)
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, swapRB=True)          # (1,3,H,W) float32
        t1 = time.perf_counter()
        out = self.be(blob)
        t2 = time.perf_counter()
        det = self.post(out, r, left, top, frame.shape[1], frame.shape[0])
        t3 = time.perf_counter()
        self.n_calls += 1
        self.t['pre'] += t1 - t0; self.t['infer'] += t2 - t1; self.t['post'] += t3 - t2
        det['ms'] = {'pre': (t1 - t0) * 1e3, 'infer': (t2 - t1) * 1e3, 'post': (t3 - t2) * 1e3}
        return det

    def post(self, out, r, left, top, W, H):
        p = np.asarray(out).reshape(out.shape[-2], out.shape[-1])      # (84, N)
        if p.shape[0] > p.shape[1]:
            p = p.T
        boxes, scores_all = p[:4].T, p[4:].T                           # (N,4) cxcywh, (N,80)
        if self.classes is not None:
            sub = scores_all[:, self.classes]
            ci = sub.argmax(1)
            cls = np.asarray(self.classes)[ci]
            sc = sub[np.arange(len(sub)), ci]
        else:
            cls = scores_all.argmax(1)
            sc = scores_all[np.arange(len(scores_all)), cls]
        m = sc >= self.conf
        boxes, sc, cls = boxes[m], sc[m], cls[m]
        if len(sc) == 0:
            return {'boxes': np.zeros((0, 4), np.float32), 'scores': np.zeros(0, np.float32), 'cls': np.zeros(0, int)}
        xy = np.empty_like(boxes)
        xy[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2 - left) / r
        xy[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2 - top) / r
        xy[:, 2] = (boxes[:, 0] + boxes[:, 2] / 2 - left) / r
        xy[:, 3] = (boxes[:, 1] + boxes[:, 3] / 2 - top) / r
        xy[:, [0, 2]] = xy[:, [0, 2]].clip(0, W - 1)
        xy[:, [1, 3]] = xy[:, [1, 3]].clip(0, H - 1)
        keep = []
        for c in np.unique(cls):                                       # 클래스별 NMS
            idx = np.where(cls == c)[0]
            rects = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in xy[idx]]
            k = cv2.dnn.NMSBoxes(rects, sc[idx].astype(float).tolist(), self.conf, self.iou)
            keep += [int(idx[int(np.asarray(j).ravel()[0])]) for j in (k if len(k) else [])]
        keep = sorted(keep, key=lambda i: -sc[i])
        return {'boxes': xy[keep].astype(np.float32), 'scores': sc[keep].astype(np.float32), 'cls': cls[keep].astype(int)}

    def stats(self):
        n = max(1, self.n_calls)
        return {'calls': self.n_calls, **{k + '_ms': v * 1e3 / n for k, v in self.t.items()}}


def draw(frame, det, color=(0, 255, 0)):
    img = frame.copy()
    for b, s, c in zip(det['boxes'], det['scores'], det['cls']):
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f'{COCO[c]} {s:.2f}', (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def iou_xyxy(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


# ------------------------------------------------------------------ CLI
def _images(pats):
    out = []
    for p in pats:
        out += sorted(glob.glob(p))
    return out


def cmd_bench(a):
    det = Detector(a.backend, a.engine or a.onnx, conf=a.conf)
    imgs = [cv2.imread(p) for p in _images(a.images)]
    imgs = [i for i in imgs if i is not None]
    if not imgs:
        sys.exit('[오류] 이미지가 없습니다')
    for i in range(min(10, a.n)):
        det(imgs[i % len(imgs)])
    det.n_calls, det.t = 0, {'pre': 0.0, 'infer': 0.0, 'post': 0.0}
    pre, inf, post, tot, n_det = [], [], [], [], []
    for i in range(a.n):
        t0 = time.perf_counter()
        d = det(imgs[i % len(imgs)])
        tot.append((time.perf_counter() - t0) * 1e3)
        pre.append(d['ms']['pre']); inf.append(d['ms']['infer']); post.append(d['ms']['post']); n_det.append(len(d['scores']))
    p95 = lambda xs: sorted(xs)[int(0.95 * (len(xs) - 1))]
    res = {'backend': a.backend, 'model': os.path.basename(det.model_path), 'imgsz': det.imgsz, 'n': a.n,
           'pre_ms': statistics.median(pre), 'infer_ms': statistics.median(inf), 'infer_p95_ms': p95(inf),
           'post_ms': statistics.median(post), 'total_ms': statistics.median(tot), 'total_p95_ms': p95(tot),
           'fps': 1000 / statistics.median(tot), 'persons_per_frame': statistics.mean(n_det)}
    print(json.dumps(res, ensure_ascii=False))
    if a.out:
        with open(a.out, 'a') as f:
            f.write(json.dumps(res, ensure_ascii=False) + '\n')


def cmd_compare(a):
    """TensorRT 결과가 ONNX(OpenCV/onnxruntime) 결과와 같은지 — 후처리 버그 확인용"""
    img = cv2.imread(a.image)
    ref_backend = 'ort' if _has('onnxruntime') else 'cv2'
    d1 = Detector(a.backend, a.engine, conf=a.conf)(img)
    d2 = Detector(ref_backend, a.onnx, conf=a.conf)(img)
    matched = 0
    for b in d1['boxes']:
        if any(iou_xyxy(b, c) >= 0.7 for c in d2['boxes']):
            matched += 1
    res = {'test': a.backend, 'ref': ref_backend, 'n_test': len(d1['boxes']), 'n_ref': len(d2['boxes']), 'matched_iou0.7': matched,
           'ok': len(d1['boxes']) == len(d2['boxes']) == matched}
    print(json.dumps(res, ensure_ascii=False))
    if a.save:
        cv2.imwrite(a.save, np.hstack([draw(img, d1), draw(img, d2, (0, 0, 255))]))


def _has(mod):
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['bench', 'compare', 'detect'])
    ap.add_argument('--backend', default='trt', choices=['trt', 'cv2', 'ort'])
    ap.add_argument('--engine')
    ap.add_argument('--onnx')
    ap.add_argument('--images', nargs='+', default=[])
    ap.add_argument('--image')
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--conf', type=float, default=0.35)
    ap.add_argument('--out')
    ap.add_argument('--save')
    a = ap.parse_args()
    if a.cmd == 'bench':
        cmd_bench(a)
    elif a.cmd == 'compare':
        cmd_compare(a)
    else:
        img = cv2.imread(a.image)
        d = Detector(a.backend, a.engine or a.onnx, conf=a.conf)(img)
        print(json.dumps({'boxes': d['boxes'].round(1).tolist(), 'scores': d['scores'].round(3).tolist(),
                          'cls': [COCO[c] for c in d['cls']], 'ms': d['ms']}, ensure_ascii=False))
        if a.save:
            cv2.imwrite(a.save, draw(img, d))


if __name__ == '__main__':
    main()
