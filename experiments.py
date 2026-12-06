# -*- coding: utf-8 -*-
"""
비교 실험 + Ablation 일괄 실행 (밤새 돌려 두는 용도). 결과: experiments/<이름>/report.md · results.csv

  python3 experiments.py tune  --clips clips --labels clips/labels.csv            # ① dev 클립으로 lo/hi 임계값 제안
  python3 experiments.py main  --clips clips --labels clips/labels.csv            # ② B1 · P · B3 (공지 필수)
  python3 experiments.py main  --clips clips --labels clips/labels.csv --with-b2  #    + B2 (VLM 호출이 많아 오래 걸림)
  python3 experiments.py ablation --clips clips --labels clips/labels.csv         # ③ Ablation 4종 (특징 · 게이트 · 애매 구간 폭 · debounce)
  python3 experiments.py all   --clips clips --labels clips/labels.csv --with-b2  # ①~③ 모두

  공통 옵션: --set lo=0.4 hi=0.9 (모든 실험에 고정할 값) · --split dev · --no-power

원칙 (공지 19쪽): 한 번에 하나만 바꾸고, 나머지는 그대로, 자기 팀 dev 클립 전체로, 값은 3단계 이상.
VLM이 필요한 실험은 llama-server가 켜져 있어야 한다 (없으면 자동으로 켜 본다: --auto-server).
"""
import argparse, csv, json, os, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from core import CFG  # noqa: E402

SERVER_CMD = ('M=$HOME/vlm_lab/models/smolvlm2; exec $HOME/llama.cpp/build/bin/llama-server '
              '-m $M/SmolVLM2-2.2B-Instruct-Q4_K_M.gguf --mmproj $M/mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf '
              '-ngl 99 -fa on -c 4096 --parallel 1 --host 127.0.0.1 --port 8090 --cache-ram 0')
# v6: --cache-ram 0 = 요청마다 다른 이미지라 다시 쓸 일이 없는 프롬프트 캐시를 RAM에 쌓지 않음
#     (밤샘 실측: 캐시가 쌓여 llama-server 상주 메모리가 2.8 GB → 6.3 GB까지 증가, 보드 전체 7.1 GB/7.4 GB)
SERVER_CMD_COMPAT = SERVER_CMD.replace(' --cache-ram 0', '')      # 이 옵션이 없는 옛 llama.cpp용


def server_ok(url='http://127.0.0.1:8090'):
    try:
        with urllib.request.urlopen(url + '/health', timeout=3) as r:
            return r.status == 200
    except Exception:  # noqa
        return False


def ensure_server(log_dir):
    if server_ok():
        return None
    print('[exp] llama-server가 꺼져 있어 켭니다 (SmolVLM2)...')
    lf = open(os.path.join(log_dir, 'llama_server.log'), 'w')
    p = subprocess.Popen(SERVER_CMD, shell=True, stdout=lf, stderr=subprocess.STDOUT)
    for _ in range(90):
        time.sleep(1)
        if server_ok():
            print('[exp] llama-server 준비 완료')
            return p
    print('[exp] [경고] llama-server가 뜨지 않았습니다 → VLM 실험은 UNKNOWN으로 기록됩니다')
    return p


def run(name, mode, sets, a, out_root):
    cmd = [sys.executable, os.path.join(HERE, 'run_clips.py'), '--clips', a.clips, '--mode', mode,
           '--name', f'{os.path.basename(out_root)}__{name}', '--backend', a.backend]
    if a.labels:
        cmd += ['--labels', a.labels]
    if a.split != 'all':
        cmd += ['--split', a.split]
    if not a.no_power:
        cmd += ['--power']
    allsets = dict(a.base_set)
    allsets.update(sets)
    if allsets:
        cmd += ['--set'] + [f'{k}={json.dumps(v)}' for k, v in allsets.items()]
    print(f'\n[exp] ▶ {name}: mode={mode} {allsets}', flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=HERE)
    run_dir = os.path.join(HERE, 'runs', f'{os.path.basename(out_root)}__{name}')
    ev = os.path.join(run_dir, 'eval.json')
    row = {'exp': name, 'mode': mode, 'set': json.dumps(allsets), 'ok': r.returncode == 0, 'wall_min': round((time.time() - t0) / 60, 1)}
    if os.path.exists(ev):
        d = json.load(open(ev))
        row.update({k: d['summary'].get(k) for k in ('n', 'correct', 'unknown', 'false_alarm', 'miss', 'time_miss', 'accuracy', 'weighted_score', 't_err_mean_s')})
        row.update({k: d['cost'].get(k) for k in ('proc_s_mean', 'yolo_ms_mean', 'vlm_ms_mean', 'vlm_calls_sum', 'n_yolo_mean', 'energy_j_mean')})
        for typ, cnt in d['by_type'].items():
            row[f'acc_{typ}'] = f"{cnt.get('correct', 0)}/{cnt.get('n', 0)}"
    return row


def write_report(rows, out_root, title):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(out_root, 'results.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    show = ['exp', 'mode', 'set', 'accuracy', 'correct', 'unknown', 'false_alarm', 'miss', 'time_miss', 't_err_mean_s',
            'vlm_calls_sum', 'proc_s_mean', 'yolo_ms_mean', 'vlm_ms_mean', 'n_yolo_mean', 'energy_j_mean']
    show += [k for k in keys if k.startswith('acc_')]
    L = [f'# {title}', '', f'생성: {time.strftime("%Y-%m-%d %H:%M")}', '',
         '| ' + ' | '.join(show) + ' |', '|' + '---|' * len(show)]
    for r in rows:
        L.append('| ' + ' | '.join(str(r.get(k, '')) for k in show) + ' |')
    with open(os.path.join(out_root, 'report.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


def tune(a):
    """B1(경량만)로 한 번 돌려 경량 점수 분포를 보고 lo/hi를 제안한다."""
    out_root = os.path.join(HERE, 'experiments', 'tune_' + time.strftime('%m%d_%H%M'))
    os.makedirs(out_root, exist_ok=True)
    run('B1_scores', 'B1', {}, a, out_root)
    res = os.path.join(HERE, 'runs', f'{os.path.basename(out_root)}__B1_scores', 'results.jsonl')
    from evaluate import read_labels
    labels = read_labels(a.labels)
    own, thf, rows = [], [], []
    for line in open(res):
        r = json.loads(line)
        gt = labels.get(r['clip_id'])
        if gt is None or r.get('light') is None:
            rows.append((r['clip_id'], gt['answer'] if gt else '?', None, r.get('route')))
            continue
        (thf if gt['answer'] == 'THEFT' else own).append(r['light'])
        rows.append((r['clip_id'], gt['answer'], r['light'], r.get('comp')))
    L = ['# 경량 점수 분포 (B1)', '', '| clip | 정답 | 경량 점수 | 성분 |', '|---|---|---|---|']
    for cid, g, s, comp in sorted(rows, key=lambda x: (x[2] is None, x[2] or 0)):
        L.append(f'| {cid} | {g} | {s} | {comp} |')
    if own and thf:
        lo = round(min(thf) * 0.9, 3)
        hi = round(max(own) * 1.1, 3)
        if lo >= hi:                      # 완전히 갈린다 → 경계 주변만 애매 구간
            mid = (max(own) + min(thf)) / 2
            lo, hi = round(mid * 0.85, 3), round(mid * 1.15, 3)
        with open(os.path.join(out_root, 'suggested.json'), 'w') as f:
            json.dump({'lo': lo, 'hi': hi}, f)
        with open(os.path.join(HERE, 'experiments', 'latest_suggested.json'), 'w') as f:
            json.dump({'lo': lo, 'hi': hi, 'from': out_root}, f)
        L += ['', f'- OWNER 클립 경량 점수: 최대 {max(own):.3f} / THEFT 클립: 최소 {min(thf):.3f}',
              f'- **제안: lo={lo} hi={hi}** (이보다 작으면 즉시 OWNER, 크면 즉시 THEFT, 사이는 VLM)',
              f'- 적용: `--set lo={lo} hi={hi}` (core.py CFG 기본값을 바꿔도 됨)',
              '- 근거: lo = THEFT 최소값 × 0.9 (도난을 OWNER로 놓치지 않도록), hi = OWNER 최대값 × 1.1 (오경보 방지)']
    else:
        L += ['', '- 점수를 계산한 클립이 부족합니다 (OWNER·THEFT 둘 다 필요). 라벨·클립 확인']
    with open(os.path.join(out_root, 'report.md'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('plan', choices=['tune', 'main', 'ablation', 'all'])
    ap.add_argument('--clips', default=os.path.join(HERE, 'clips'))
    ap.add_argument('--labels', default=os.path.join(HERE, 'clips', 'labels.csv'))
    ap.add_argument('--split', default='all', choices=['all', 'dev', 'test'])
    ap.add_argument('--backend', default='trt')
    ap.add_argument('--set', nargs='*')
    ap.add_argument('--with-b2', action='store_true')
    ap.add_argument('--no-power', action='store_true')
    ap.add_argument('--no-auto-server', action='store_true')
    a = ap.parse_args()
    from run_clips import parse_set
    a.base_set = parse_set(a.set)
    if a.plan == 'tune':
        return tune(a)
    out_root = os.path.join(HERE, 'experiments', f'{a.plan}_' + time.strftime('%m%d_%H%M'))
    os.makedirs(out_root, exist_ok=True)
    srv = None if a.no_auto_server else ensure_server(out_root)
    rows = []
    lo, hi = a.base_set.get('lo', CFG['lo']), a.base_set.get('hi', CFG['hi'])
    mid = (lo + hi) / 2
    try:
        if a.plan in ('main', 'all'):
            for m in ['B1', 'P', 'B3'] + (['B2'] if a.with_b2 else []):
                rows.append(run(m, m, {}, a, out_root)); write_report(rows, out_root, '비교 실험 (B1 · P · B3' + (' · B2)' if a.with_b2 else ')'))
        if a.plan in ('ablation', 'all'):
            plan = [
                # 공지 정의: 특징 = 경량 특징만(B1) ↔ 경량+상위 판정(P) — T2–T4 유형별 정확도, 상위 판정 호출 수
                ('feat_light_only', 'B1', {}), ('feat_light_plus_vlm', 'P', {}),
                # 추가: 경량 판정 방식 — v3 규칙(성분 최댓값) ↔ v4 고정 칸 히스토그램+학습 ↔ v5 순위 기반 거리·사람 내부 변동 비율+학습
                ('light_v3_rule', 'B1', {'features': 'v3', 'lo': 0.27, 'hi': 0.312}),
                ('light_v4_fixedbin', 'B1', {'features': 'v4', 'lo': 0.35, 'hi': 0.65}),
                ('light_v5_rank_ratio', 'B1', {'features': 'v5'}),
                # 추가: 상위 판정 방식 (B3: 반출 때마다 VLM) — 나란히 1회 ↔ 좌우 바꿔 2회 ↔ 사람마다 속성 JSON(4회)
                ('vlm_pair', 'B3', {'vlm_mode': 'pair'}), ('vlm_pair2', 'B3', {'vlm_mode': 'pair2'}), ('vlm_attr', 'B3', {'vlm_mode': 'attr'}),
                # 추가: 조명 보정 켬/끔
                ('lightnorm_off', 'P', {'light_norm': False}), ('lightnorm_on', 'P', {'light_norm': True}),
                ('gate_off', 'P', {'gate': False}), ('gate_on', 'P', {'gate': True}),
            ]
            for wname, half in (('width_narrow', 0.05), ('width_mid', 0.25), ('width_wide', 0.6)):
                plan.append((wname, 'P', {'lo': round(max(0.0, mid * (1 - half)), 3), 'hi': round(mid * (1 + half), 3)}))
            for d in (0.5, 1.0, 2.0, 3.0):
                plan.append((f'debounce_{d}', 'P', {'debounce_sec': d}))
            for name, m, s in plan:
                rows.append(run(name, m, s, a, out_root)); write_report(rows, out_root, 'Ablation')
    finally:
        if srv is not None:
            srv.terminate()
    print(f'\n[exp] 완료: {out_root}/report.md')


if __name__ == '__main__':
    main()
