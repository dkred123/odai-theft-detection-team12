# 제출 데이터셋

공지 규격: 20클립(THEFT 10 · OWNER 10, 유형 T1–T5 · N1–N5 각 2개) + `labels.csv`.

| 파일 | 내용 |
|---|---|
| `plan_submit.csv` | 촬영 대본 20줄 (유형 · 정답 · 주인과 반출자의 차이 · 할 행동) |
| `c001_T1_on.mp4` … | 40초 클립 (1280×720 · 30 fps · 1200프레임 · H.264 yuv420p) — **저장소에 없음, 따로 제출** |
| `labels.csv` | `clip_id,type,answer,t_take,diff` (공지 5칸) |
| `meta/` | 클립마다 녹화 기록 (카메라 설정: 자동 WB · 노출 끔, 프레임 수, 코덱) |

- 촬영 방법: README 4절 (`record_plan.py data/plan_submit.csv --out data`).
- 검사: `python3 tools.py check --clips data --frames`
- 실행: `python3 pipeline.py data/*.mp4 --labels data/labels.csv` · 실험군 전부: `bash run_eval.sh data`
- 영상에는 출연자 모습이 담긴다. 수업 외 용도로 쓰거나 공개하지 않고(이 공개 저장소에 올리지 않음), 학기 종료 후 삭제한다. 받은 mp4를 이 폴더에 넣으면 위 명령으로 실행된다.
