# -*- coding: utf-8 -*-
"""
경량 판정기 학습 (v5) — dev 클립으로 '같은 옷 / 다른 옷' 로지스틱 판정기를 만든다. numpy만 사용, 보드에서 실행.

  python3 train_light.py --clips <클립 폴더> --labels <클립 폴더>/labels.csv --extra samples     # → models/light_model.json

특징 (장면 밝기·노출과 무관하게 설계)
  · 상의/하의 사람 픽셀의 L·색(a,b) 분포를 순위로 비교: KS 통계량, 두 사람 픽셀을 합친 분위수로 칸을 나눈 3D 히스토그램 거리
  · 질감(영역 안 밝기 늘인 뒤 경계 비율) · 소매(피부 비율) · 모자(머리가 보일 때만)
  · 각 거리를 '같은 클립에서 그 사람 자신의 앞/뒤 절반 차이'로 나눈 비율 → 어두운 장면·밝은 장면 모두 같은 눈금
  · + 가장 큰 비율, 가장 큰 (전역 척도 대비) 값 → 한 항목만 크게 다른 경우(모자·가방·소매만 다름)도 잡도록
학습 데이터: 주인-반출자 쌍(THEFT=1 / OWNER=0) + 모든 트랙의 앞/뒤 절반 쌍(같은 옷=0). 박스를 ±5% 흔든 샘플로 만든 쌍도 함께(증강).
모델: 가중치 ≥ 0 로지스틱 회귀(거리가 멀수록 THEFT 쪽으로만) + L2. 평가: 클립 단위 leave-one-out.
"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core import CFG, V5_KEYS, V5_FLOOR, V5_NAMES, v5_vector  # noqa: E402
from evaluate import read_labels  # noqa: E402


def collect(clips, labels, backend, base, augs=(None,)):
    from run_clips import run_clip
    from detector import Detector
    det = Detector(backend, None, conf=CFG['det_conf'])
    lab = read_labels(labels)
    rows = []
    for fn in sorted(os.listdir(clips)):
        cid = os.path.splitext(fn)[0]
        if not fn.endswith('.mp4') or cid not in lab:
            continue
        for ag in augs:
            cfg = dict(CFG, **base, mode='B1', collect_train=True, aug=ag)
            r = run_clip(os.path.join(clips, fn), cfg, det, None)
            _add(rows, r, cid, lab, ag)
    return rows


def _add(rows, r, cid, lab, ag):
    if True:
        n_pair = 0
        for t in r.get('train', []):
            t['clip'] = cid                     # 변형본도 같은 클립 id → LOO에서 함께 빠짐 (변형으로 점수 부풀리기 방지)
            t['aug'] = ag
            if t['kind'] == 'pair':
                t['y'] = 1 if lab[cid]['answer'] == 'THEFT' else 0
                t['answer'] = lab[cid]['answer']
                n_pair += t['src'] == 'samples'
            else:
                t['y'] = 0
            rows.append(t)
        print(f'  {cid:16}{"@" + ag if ag else "":14} 주인-반출자 쌍={"있음" if n_pair else "없음":3} 같은사람 쌍={sum(1 for t in r.get("train", []) if t["kind"] == "self")}', flush=True)


def fit(X, y, wt, l2=0.3, it=3000, lr=0.1):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(it):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = (p - y) * wt
        w -= lr * (X.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
        w = np.maximum(w, 0.0)
    return w, b


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--clips', required=True)
    ap.add_argument('--labels', required=True)
    ap.add_argument('--extra', help='추가 학습 클립 폴더 (예: samples 합성 클립)')
    ap.add_argument('--extra-labels')
    ap.add_argument('--backend', default='trt')
    ap.add_argument('--out', default=os.path.join(HERE, 'models', 'light_model.json'))
    ap.add_argument('--set', nargs='*')
    ap.add_argument('--aug', nargs='*', default=[], help='학습 데이터에 입력 변형본도 추가 (aug.py 이름) — 원본은 항상 포함')
    a = ap.parse_args()
    augs = [None] + [x for x in a.aug if x not in (None, 'none')]
    from run_clips import parse_set
    base = parse_set(a.set)
    t0 = time.time()
    print('[train] 특징 모으는 중 (B1, VLM 없음)')
    rows = collect(a.clips, a.labels, a.backend, base, augs)
    if a.extra:
        rows += collect(a.extra, a.extra_labels or os.path.join(a.extra, 'labels.csv'), a.backend, base, augs)
    selfs = [r for r in rows if r['kind'] == 'self' and r['src'] == 'samples']
    pairs = [r for r in rows if r['kind'] == 'pair' and r['src'] == 'samples']
    if not pairs or not selfs or len({r['y'] for r in pairs}) < 2:
        print('[train] THEFT·OWNER 쌍이 모두 있어야 합니다. 라벨·클립 확인'); return
    scale = {k: float(max(np.percentile([r['between'][k] for r in selfs], 90), V5_FLOOR[k])) for k in V5_KEYS}
    tmp = {'scale': scale}
    X = np.array([v5_vector(r['between'], r['within'], tmp) for r in rows])
    y = np.array([r['y'] for r in rows], float)
    wt = np.array([(1.0 if r['kind'] == 'pair' else 0.5) * (1.0 if r['src'] == 'samples' else 0.5) for r in rows])
    w, b = fit(X, y, wt)
    model = {'version': 5, 'names': V5_NAMES, 'scale': {k: round(v, 4) for k, v in scale.items()},
             'w': [round(float(v), 4) for v in w], 'b': round(float(b), 4),
             'source': f'train_light.py {time.strftime("%Y-%m-%d %H:%M")} clips={a.clips}' + (f'+{a.extra}' if a.extra else ''),
             'backend': a.backend, 'n_pairs': len(pairs), 'n_self': len(selfs), 'aug': [x for x in augs if x]}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(model, f, indent=1, ensure_ascii=False)
    lo, hi = base.get('lo', CFG['lo']), base.get('hi', CFG['hi'])
    print(f'\n[train] 저장: {a.out}  (주인-반출자 쌍 {len(pairs)} · 같은 사람 쌍 {len(selfs)} · 흔든 박스 증강 포함 · {time.time() - t0:.0f}s)')
    print('  가중치:', {n: v for n, v in zip(V5_NAMES, model['w']) if v > 0.005}, ' b =', model['b'])
    print(f'\n| clip | 정답 | 확률(전체 학습) | 확률(LOO) | B1 | P 경로 (lo={lo}, hi={hi}) |\n|---|---|---|---|---|---|')
    n_ok, out = 0, []
    for i, r in enumerate(rows):
        if r['kind'] != 'pair' or r['src'] != 'samples' or r.get('aug'):
            continue                             # 표·점수는 원본 클립만 (변형본은 학습에만)
        m = np.array([q['clip'] != r['clip'] for q in rows])
        wl, bl = fit(X[m], y[m], wt[m])
        p_loo = float(1 / (1 + np.exp(-(X[i] @ wl + bl))))
        p_all = float(1 / (1 + np.exp(-(X[i] @ w + b))))
        b1 = 'THEFT' if p_loo >= (lo + hi) / 2 else 'OWNER'
        ok = b1 == r['answer']
        n_ok += ok
        route = 'VLM' if lo < p_loo < hi else ('즉시 THEFT' if p_loo >= hi else '즉시 OWNER')
        out.append((r['clip'], r['answer'], p_loo))
        print(f'| {r["clip"]} | {r["answer"]} | {p_all:.2f} | {p_loo:.2f} | {b1}{"" if ok else " ✗"} | {route} |')
    th = [p for _, a_, p in out if a_ == 'THEFT']
    ow = [p for _, a_, p in out if a_ == 'OWNER']
    print(f'\n- LOO 기준 B1 정답 {n_ok}/{len(out)} (반출이 있는 클립만) · THEFT 최소 {min(th):.2f} / OWNER 최대 {max(ow):.2f}')
    print(f'- P에서 즉시 OWNER로 놓치는 THEFT(LOO): {[c for c, a_, p in out if a_ == "THEFT" and p <= lo]} · 즉시 THEFT로 오경보: {[c for c, a_, p in out if a_ == "OWNER" and p >= hi]}')
    model['loo'] = {c: round(p, 4) for c, _, p in out}      # 클립별 LOO 확률 — '학습에 안 쓴 것처럼' 본 경량 확률 (상위 판정 기준값을 정할 때 사용)
    with open(a.out, 'w') as f:
        json.dump(model, f, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
