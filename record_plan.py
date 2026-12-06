# -*- coding: utf-8 -*-
"""
계획 csv대로 연속 촬영 (odai) — record_session.py 를 그대로 쓰고, 촬영 순서·이름·할 행동만 csv에서 읽는다.

  python3 record_plan.py 계획.csv --out data                        # 계획 순서대로 → data/c001_T1_on.mp4 …
  python3 record_plan.py 계획.csv --first 101 --out clips_extra    # 101번부터 (다른 세트와 이름이 안 겹치게)
  python3 record_plan.py 계획.csv --out data --list                # 순서만 보기

이름은 제출 규칙(tools.py check: c001_T1_on 형태)에 맞춰 c + 세 자리 번호 + 유형. 시작 번호는 --first로 바꾼다

csv 칸: type, answer, diff, desc(할 행동), takes(같은 장면 반복 횟수, 비우면 1)
키 (이 터미널 창에서): 스페이스 = 녹화 시작(3초 카운트다운 → 40초) · r = 방금 것 다시 · s = 건너뛰기 · q = 끝
화면: PC 브라우저 http://192.168.55.1:8080 — 다음 클립 이름 · 할 행동 · 녹화 중이면 ● REC · 구간 안내
라벨: <out>/labels.csv (clip_id,type,answer,t_take,diff — 제출 형식 5칸) 를 녹화할 때마다 채움.
      t_take 는 '?' → 나중에 `python3 tools.py clips --clips <out>` 으로 보면서 적기. 이미 적은 t_take 는 다시 녹화해도 지킴
끊겼다 다시 실행하면 이미 찍은 클립은 건너뛰고 이어서 찍는다.
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_plan(path, first=1):
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    out, idx = [], 0
    for k, r in enumerate(rows, 1):
        typ, ans = r['type'].strip(), r['answer'].strip()
        for j in range(1, int((r.get('takes') or '1').strip() or 1) + 1):
            idx += 1
            out.append({'idx': idx, 'name': f'c{first + idx - 1:03d}_{typ}_on', 'scenario': k, 'take': j, 'type': typ,
                        'answer': ans, 'diff': (r.get('diff') or '-').strip() or '-', 'desc': r['desc'].strip(),
                        't_take': '?' if (ans == 'THEFT' or typ == 'N1') else '-'})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('plan', help='촬영 계획 csv (칸: type, answer, diff, desc, takes)')
    ap.add_argument('--first', type=int, default=1, help='첫 클립 번호 (기본 1)')
    ap.add_argument('--out', required=True, help='저장 폴더 (예: data)')
    a, rest = ap.parse_known_args()
    plan = load_plan(a.plan, a.first)
    if not plan:
        sys.exit(f'[중단] {a.plan} 에 장면이 없음')
    import record_session as RS
    RS.clip_list = lambda: plan            # 촬영 순서 · 이름 · 할 행동 · 라벨 틀을 계획 csv로 바꿔 끼움 (녹화 · 화면 · 키 · 변환은 그대로)
    out = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
    sys.argv = [os.path.join(HERE, 'record_session.py'), '--out', out] + rest
    RS.main()


if __name__ == '__main__':
    main()
