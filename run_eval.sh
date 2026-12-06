#!/bin/bash
# 실험군 B1 · P · B3 · P 실시간을 한 폴더에 차례로 돌린다 (같은 클립 · 같은 라벨)
#   bash run_eval.sh <클립 폴더> [결과 폴더]      예) bash run_eval.sh data
#   결과: <결과 폴더>/{B1,P,B3,P_realtime}/results.csv  (기본 results/eval_<폴더 이름>)
cd "$(dirname "$0")" || exit 1
D=${1:?클립 폴더를 주세요 (labels.csv가 같은 폴더에 있어야 함)}
O=${2:-results/eval_$(basename "$D")}
[ -f "$D/labels.csv" ] || { echo "[중단] $D/labels.csv 없음"; exit 1; }
set -o pipefail
for m in B1 P B3; do
  extra=""; [ "$m" != "B1" ] && extra="--vlm-eager"
  echo "== $m"
  python3 pipeline.py "$D"/*.mp4 --mode $m --labels "$D/labels.csv" --detail --no-strip $extra --out "$O/$m" | grep -E "^>>> 모드|정답 .* → (miss|false_alarm|time_miss|unknown)"
done
echo "== P 실시간"
python3 pipeline.py "$D"/*.mp4 --mode P --labels "$D/labels.csv" --detail --no-strip --vlm-eager --realtime --out "$O/P_realtime" | grep -E "^>>> 모드|정답 .* → (miss|false_alarm|time_miss|unknown)"
echo "== 끝: $O"
