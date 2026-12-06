# -*- coding: utf-8 -*-
"""
채점 (공지 18쪽 기준을 그대로 옮김)
  - 도난 감지 : THEFT 정답은 도난 시각 추정이 허용 구간(±1초) 안일 때만 정답. OWNER는 t_take와 관계없이 답만 맞으면 정답
  - 오경보   : 도난 아닌 클립에서 THEFT (false alarm) / 도난 클립에서 OWNER (miss, 더 큰 감점)
  - 판정 보류 : UNKNOWN은 부분 점수 (오답보다 높음)
  - 비용     : 추론 시간
정확한 배점은 공개되지 않았으므로 '가중 점수'는 --w-* 로 바꿀 수 있는 임시 기준이다. 개수 표를 기본으로 본다.

  python3 evaluate.py runs/P_xxx/predictions.csv clips/labels.csv
"""
import argparse, csv, json, os
from collections import defaultdict

TOL = 1.0


def short_id(cid):
    """'c001_T1_on' → 'c001'"""
    return cid.split('_')[0]


class ClipDict(dict):
    """clip_id 대조. 공지 예시 labels.csv는 'c001', 파일명은 'c001_T1_on.mp4' 이므로
    정확히 같은 이름이 없으면 한쪽이 짧은 이름('c001')일 때만 앞부분으로 찾는다 (c001_T1_on ↔ c001_T3_on은 다른 클립)."""

    def key(self, k):
        if dict.__contains__(self, k):
            return k
        s = short_id(k)
        if s != k and dict.__contains__(self, s):          # 파일 c001_T1_on ↔ 라벨 c001
            return s
        if s == k:                                         # 파일 c001 ↔ 라벨 c001_T1_on
            m = [kk for kk in self.keys() if short_id(kk) == s]
            if len(m) == 1:
                return m[0]
        return None

    def __contains__(self, k):
        return self.key(k) is not None

    def __getitem__(self, k):
        kk = self.key(k)
        if kk is None:
            raise KeyError(k)
        return dict.__getitem__(self, kk)

    def get(self, k, d=None):
        kk = self.key(k)
        return d if kk is None else dict.__getitem__(self, kk)


def read_labels(path):
    rows = ClipDict()
    with open(path, newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            cid = r['clip_id'].strip()
            tt = r.get('t_take', '-').strip()
            lo, hi = (r.get('t_lo') or '').strip(), (r.get('t_hi') or '').strip()
            rows[cid] = {'type': r.get('type', '').strip(), 'answer': r['answer'].strip().upper(),
                         't_take': None if tt in ('', '-') else float(tt), 'diff': r.get('diff', '').strip(),
                         # 가려져서 집어 든 순간이 안 보인 클립: [마지막으로 보인 시각, 빈자리가 처음 보인 시각]
                         't_lo': float(lo) if lo else None, 't_hi': float(hi) if hi else None}
    return rows


def read_preds(path):
    rows = ClipDict()
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            tt = r.get('t_take', '')
            rows[r['clip_id']] = dict(r, answer=r['answer'].strip().upper(),
                                      t_take=None if tt in ('', '-', 'None') else float(tt))
    return rows


def outcome(gt, pr):
    if pr is None:
        return 'missing_pred'
    a, g = pr['answer'], gt['answer']
    if a == 'UNKNOWN':
        return 'unknown'
    if g == 'OWNER':
        return 'correct' if a == 'OWNER' else 'false_alarm'
    # g == THEFT
    if a == 'OWNER':
        return 'miss'
    if gt['t_take'] is None or pr['t_take'] is None:
        return 'time_miss'
    if gt.get('t_lo') is not None and gt.get('t_hi') is not None:      # 가려진 구간 안(±TOL)이면 정답
        return 'correct' if gt['t_lo'] - TOL <= pr['t_take'] <= gt['t_hi'] + TOL else 'time_miss'
    return 'correct' if abs(pr['t_take'] - gt['t_take']) <= TOL else 'time_miss'


def evaluate(preds, labels, w_correct=1.0, w_unknown=0.5, w_false=-0.5, w_miss=-1.0, w_time=0.0):
    per, by_type = [], defaultdict(lambda: defaultdict(int))
    cnt = defaultdict(int)
    terr = []
    for cid, gt in sorted(labels.items()):
        pr = preds.get(cid)
        oc = outcome(gt, pr)
        cnt[oc] += 1
        typ = (gt['type'] or '?')[:2]
        by_type[typ][oc] += 1
        by_type[typ]['n'] += 1
        e = None
        if gt['answer'] == 'THEFT' and pr and pr['t_take'] is not None and gt['t_take'] is not None:
            e = pr['t_take'] - gt['t_take']
            terr.append(abs(e))
        per.append({'clip_id': cid, 'type': gt['type'], 'gt': gt['answer'], 'gt_t': gt['t_take'],
                    'pred': pr['answer'] if pr else None, 'pred_t': pr['t_take'] if pr else None,
                    't_err': None if e is None else round(e, 2), 'outcome': oc, 'route': pr.get('route') if pr else None})
    n = len(labels)
    w = {'correct': w_correct, 'unknown': w_unknown, 'false_alarm': w_false, 'miss': w_miss, 'time_miss': w_time,
         'missing_pred': w_miss}
    score = sum(w.get(k, 0) * v for k, v in cnt.items())
    summ = {'n': n, **{k: cnt.get(k, 0) for k in ('correct', 'unknown', 'false_alarm', 'miss', 'time_miss', 'missing_pred')},
            'accuracy': round(cnt.get('correct', 0) / n, 3) if n else None,
            'weighted_score': round(score, 2), 'weights': w,
            't_err_mean_s': round(sum(terr) / len(terr), 2) if terr else None,
            't_err_max_s': round(max(terr), 2) if terr else None}
    return summ, per, {k: dict(v) for k, v in sorted(by_type.items())}


def cost_summary(preds):
    keys = ['proc_s', 'yolo_ms', 'vlm_ms', 'vlm_calls', 'n_yolo', 'energy_j']
    out = {}
    for k in keys:
        vals = [float(p[k]) for p in preds.values() if p.get(k) not in (None, '', 'None')]
        if vals:
            out[k + '_mean'] = round(sum(vals) / len(vals), 3)
            out[k + '_sum'] = round(sum(vals), 3)
    return out


def table(summ, by_type, cost=None):
    L = ['| 항목 | 값 |', '|---|---|']
    for k in ('n', 'correct', 'unknown', 'false_alarm', 'miss', 'time_miss', 'accuracy', 'weighted_score', 't_err_mean_s', 't_err_max_s'):
        L.append(f'| {k} | {summ.get(k)} |')
    for k, v in (cost or {}).items():
        L.append(f'| {k} | {v} |')
    L += ['', '| 유형 | n | correct | unknown | false_alarm | miss | time_miss |', '|---|---|---|---|---|---|---|']
    for t, d in by_type.items():
        L.append(f"| {t} | {d.get('n', 0)} | {d.get('correct', 0)} | {d.get('unknown', 0)} | {d.get('false_alarm', 0)} | "
                 f"{d.get('miss', 0)} | {d.get('time_miss', 0)} |")
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('preds')
    ap.add_argument('labels')
    ap.add_argument('--w-unknown', type=float, default=0.5)
    ap.add_argument('--w-false', type=float, default=-0.5)
    ap.add_argument('--w-miss', type=float, default=-1.0)
    a = ap.parse_args()
    preds, labels = read_preds(a.preds), read_labels(a.labels)
    summ, per, by_type = evaluate(preds, labels, w_unknown=a.w_unknown, w_false=a.w_false, w_miss=a.w_miss)
    cost = cost_summary({k: v for k, v in preds.items() if k in labels})
    print(table(summ, by_type, cost))
    print()
    for r in per:
        if r['outcome'] != 'correct':
            print('  ✗', json.dumps(r, ensure_ascii=False))
    out = os.path.join(os.path.dirname(a.preds), 'eval.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'summary': summ, 'by_type': by_type, 'cost': cost, 'per_clip': per}, f, ensure_ascii=False, indent=1)
    print(f'\n[evaluate] {out}')


if __name__ == '__main__':
    main()
