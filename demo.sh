#!/bin/bash
# 웹캠 실시간 판정 실행기 (12조) — 시나리오 사이 재실행도 이 명령 그대로 (코드 · 설정 · 카메라 값은 매번 같음)
#   bash demo.sh                     # 실시간 판정 (P: 경량 + 재식별 + 상태 카드 · VLM) → PC 브라우저 http://192.168.55.1:8080 (F11 전체 화면)
#   bash demo.sh calibrate           # 장소마다 한 번 (사람 없는 빈 장면): 노출 · 화이트밸런스 → ~/theft_demo_preset.json
#   bash demo.sh replay <클립>        # 카메라 없이 리허설 (같은 화면)
#   bash demo.sh --cam 1             # 웹캠 번호가 0이 아닐 때
#   llama-server는 처음 한 번 켠 뒤 계속 켜 둠 (끄기: pkill -f llama-server)
H=$HOME
D=$(dirname "$(readlink -f "$0")")
if pgrep -f '^python3 [^ ]*(pipeline|record_plan|record_session)\.py|^bash [^ ]*run_' > /dev/null; then
  echo "[중단] 평가가 도는 중 (pipeline.py) — 카메라 · GPU · VLM을 같이 쓰면 둘 다 느려짐. 끝난 뒤 다시"
  exit 1
fi
if pgrep -f '^python3 [^ ]*live_judge\.py' > /dev/null; then
  pkill -INT -f '^python3 [^ ]*live_judge\.py'; sleep 2; pkill -9 -f '^python3 [^ ]*live_judge\.py' 2> /dev/null; sleep 0.5    # 앞 실행이 남아 있으면 정리 (카메라 · 포트)
fi
CODE=$D
echo "== 실시간 판정: 코드 $CODE · 카메라 값 $( [ -f $H/theft_demo_preset.json ] && echo ~/theft_demo_preset.json || echo '없음 → calibrate 먼저 (지금은 기본값)')"
case "$1" in
  calibrate) shift; exec python3 $D/live_judge.py --code $CODE --calibrate "$@" ;;
  replay)    shift; exec python3 $D/live_judge.py --code $CODE --demo --replay "$@" ;;
  *)         exec python3 $D/live_judge.py --code $CODE --demo "$@" ;;
esac
