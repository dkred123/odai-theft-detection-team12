# 온디바이스 도난 감지 시스템 — 12조

카메라 한 대와 Jetson Orin Nano 보드만으로, 책상 위 물건이 사라졌을 때 가져간 사람이 놓은 사람과 같은 옷차림인지 비교해 판정한다.

- **THEFT**: A가 물건을 놓고 나간 뒤 옷차림이 다른 B가 가져감
- **OWNER**: 그 밖의 경우 (주인이 다시 가져감 · 들었다 다시 놓음 · 화면 안 다른 곳으로 옮김 · 지나가기만 함)

모든 처리는 보드 안에서 한다. 인터넷 · torch · sudo가 없어도 되고, 얼굴은 쓰지 않는다.

이 문서 순서대로 따라 하면 처음 보는 사람도 ① 준비 → ② 녹화 영상 판정 → ③ 웹캠 실시간 판정 → ④ 공지 규격 데이터셋 촬영까지 할 수 있다.

---

## 0. 필요한 것

| 항목 | 내용 |
|---|---|
| 보드 | Jetson Orin Nano (JetPack / L4T R36.x). 수업 실습 보드 그대로 쓰면 된다 |
| 라이브러리 | Python 3.10 · OpenCV 4.8 · numpy · TensorRT. 보드에 이미 설치되어 있어 따로 설치할 것 없음 |
| VLM 서버 (선택) | `~/llama.cpp/build/bin/llama-server`와 `~/vlm_lab/models/smolvlm2/`의 SmolVLM2-2.2B-Instruct(Q4_K_M + mmproj Q8_0). 수업 실습 환경에 있는 것. **없어도 동작한다**: VLM 칸만 빼고 판정한다 |
| 웹캠 (실시간용) | USB 웹캠을 **보드에** 연결. 화면은 같은 USB로 연결한 PC의 브라우저로 본다 (보드 주소 `192.168.55.1`) |

---

## 1. 준비 (처음 한 번, 약 10분)

**[PC]** 저장소를 받아 보드로 복사하고 접속한다.
```powershell
git clone <이 저장소의 HTTPS 주소> theft     # 저장소 페이지 초록색 Code 버튼에서 복사
scp -r theft odai@192.168.55.1:~/
ssh odai@192.168.55.1
```

**[보드]** 준비 스크립트를 실행한다.
```bash
cd ~/theft && bash setup.sh
```
하는 일: 라이브러리 확인 → 사람 검출 TensorRT 엔진 생성(5–8분) → 재식별 엔진 생성(1–3분) → VLM 서버 · 모델 확인 → 합성 클립 1개로 시험.
마지막 줄에 `== 준비 완료`가 나오면 된다. 여러 번 실행해도 안전하다(이미 만든 엔진은 건너뜀).

---

## 2. 녹화 영상 판정

### 2-1. 들어 있는 시험 클립으로 바로 해 보기
```bash
cd ~/theft
python3 pipeline.py samples/s01_T1.mp4 samples/s03_N1.mp4 --labels samples/labels.csv
```
출력 (클립마다 판정 · 이유 · 사람이 보인 시간 · 물건이 사라진 시각, 마지막에 정확도와 지연):
```
[s01_T1] THEFT   | 다른 항목: top_brightness, top_color, … | VLM 0.0s, 전체 20.4s
    주인 …s | 두 번째 사람 …s | 물건 사라진 시각 19.5s
    정답 THEFT → correct
[s03_N1] OWNER   | 상태 카드: … 같음 → 경량 0.06: 같은 옷 | VLM 1.8s, 전체 21.6s
    정답 OWNER → correct
>>> 결과: /home/odai/theft/results/results.csv
>>> 모드 P · 정확도 2/2 · 판정 지연 평균 … / P95 … · VLM n회
>>> 메모리 최대: 파이프라인 프로세스 … MB · llama-server … MB · 보드 전체 RAM … MB
```
- 두 클립 모두 `correct`면 정상이다.
- VLM이 필요한 판정에서는 llama-server를 스스로 켜고, 끝나면 끈다(처음 켤 때 30초~1분).

### 2-2. 내 영상 판정하기
영상(.mp4)과 `labels.csv`를 한 폴더에 넣고 실행한다.
```bash
python3 pipeline.py <폴더>/*.mp4 --labels <폴더>/labels.csv
```
- `labels.csv` 형식(공지 5칸):
  ```
  clip_id,type,answer,t_take,diff
  c001_T1_on,T1,THEFT,30.8,color
  c006_N1_on,N1,OWNER,30.9,-
  ```
  `clip_id` = 파일 이름(확장자 빼고). 공지 예시처럼 앞 번호만(`c001`) 적어도 `c001_T1_on.mp4`와 짝을 찾는다. `t_take` = 물건이 들린 시각(초, 가져가지 않았으면 `-`).
- 라벨 없이 판정만 보려면 `--labels`를 빼면 된다.
- 영상 조건: 고정 카메라, 시작 5초는 사람 없는 빈 책상, 한 번에 한 사람씩 등장 (4절 규격).
- 결과 표: `results/results.csv` (판정 · 사라진 시각 · 경로 · 경량 확률 · 상태 카드 칸 값 · VLM 호출 · 판정 지연 · 메모리). 장면 요약 그림은 `results/strips/` (`--no-strip`이면 저장 안 함).

### 2-3. 자주 쓰는 옵션
| 옵션 | 뜻 |
|---|---|
| `--mode B1` · `P`(기본) · `B3` | 실험군. B1 = 경량만, P = 애매할 때만 상위 판정, B3 = 매번 상위 판정 전부 |
| `--detail` | 클립마다 경로 · 경량 확률 · 상위 판정 횟수 · 판정 지연을 한 줄 더 |
| `--realtime` | 영상을 카메라 속도로 넣고 실제 걸린 시간(벽시계 E2E)을 잰다 |
| `--no-vlm` | VLM 서버 없이 판정 |
| `--out <폴더>` | 결과를 저장할 폴더 (기본 `results/`) |
| `--set 이름=값` | 설정 바꾸기, 예: `--set debounce_sec=2.0`. 기본값은 `core.py`의 `CFG` |
| `--aug blackout` · `--aug freeze` | 고장 주입: 카메라 2초 끊김 · 멈춤 |
| `--backend cv2` | TensorRT 없는 PC에서 실행 (OpenCV, CPU, 느림) |

실험군 네 개(B1 · P · B3 · P 실시간)를 한 폴더에 한 번에 돌리려면:
```bash
bash run_eval.sh <폴더>        # 결과: results/eval_<폴더>/{B1,P,B3,P_realtime}/results.csv
```

---

## 3. 웹캠 실시간 판정

**① 웹캠을 보드 USB에 꽂고 확인한다.**
```bash
ls /dev/video*          # /dev/video0 이 보이면 된다
```

**② 밝기 · 색을 맞춘다** (장소마다 한 번, 사람 없이 책상만 보이게, 약 15초).
```bash
cd ~/theft && bash demo.sh calibrate
```
`저장 /home/odai/theft_demo_preset.json`이 나오면 끝. 이후 실행할 때마다 같은 값을 적용한다.

**③ 실행한다.**
```bash
bash demo.sh
```

**④ PC 브라우저**에서 `http://192.168.55.1:8080` 을 열고 F11(전체 화면).
처음에는 VLM 서버를 켜느라 30초~1분이 걸리고, 회색 `WAIT` → 초록 `SAFE`로 바뀐다. 띠 오른쪽에 `READY - watching`이 뜨면 준비가 끝난 것이다.

**⑤ 연출한다.**
- 도난: A가 물건을 책상에 놓고 화면 밖으로 나감 → 옷이 다른 B가 와서 들고 나감 → **빨강 THEFT!** (띠에 `B left -> alert 1.2 s`처럼 B가 나간 뒤 걸린 시간)
- 주인: A가 놓고 나갔다가 다시 와서 들고 나감 → **초록 OWNER**
- 그 밖(지나가기 · 옮기기 · 아무도 안 가져감) → **초록 SAFE**

**⑥ 끝내기:** 터미널에서 Ctrl+C. VLM 서버까지 끄려면 `pkill -f llama-server`.

동작 방식:
- 실행 뒤에는 키보드 · 마우스 · 카메라를 건드리지 않아도 된다. 사람이 없는 2초로 기준 화면을 잡고(사람이 보이면 기다림), 판정 뒤 화면이 3초 비면 다음 장면을 다시 준비한다. 판정 띠는 다음 사람이 들어올 때까지 남는다.
- 시나리오 사이에 다시 실행하려면 Ctrl+C 후 `bash demo.sh`. VLM 서버는 켜 둔 채라 약 10초면 다시 준비된다. 브라우저는 저절로 다시 연결된다.
- 터미널에는 판정마다 결과 줄과 물체 흐름(`[ev …] 물체 확정`, `가져감 확정`, `옮김` …)이 찍히고, `live_results/live_*.jsonl`에 글자로만 남는다. 사진 · 영상은 저장하지 않는다(`--save 파일.mp4`를 줄 때만 녹화).
- 화면 아래 상태줄에 FSM 상태(`FSM OWNER_AWAY` 등) · 처리 fps가, 판정 띠에 판정 경로(`바로 결론` · `상위 판정 (옷차림 카드)` · `보류 → …`)가 나온다.
- 시연 녹화본은 보드가 아니라 PC에서 브라우저 화면을 녹화한다(Windows `Win + Alt + R` 또는 OBS). 보드에는 영상이 남지 않는다.
- 카메라 없이 연습: `bash demo.sh replay samples_scene2/r01_T1.mp4`

잘 되는 장면: 딱딱하고 평평한 책상, 물건이 화면 안에 잘 보이는 위치, 사람 그림자가 책상에 덜 지는 조명. 이불 · 천처럼 모양이 바뀌는 면이나 그림자가 크게 지는 곳에서는 배경 변화가 물건으로 잘못 잡힐 수 있다.

---

## 4. 데이터셋 촬영 (공지 규격)

공지 규격: USB 웹캠 고정 · 높이 1.2–1.5 m · 물건까지 2–3 m · 사람의 상의와 하의 전체가 보이게 · 1280×720 · 30 fps · 자동 WB · 노출 끔 · 클립당 40초 · 20클립(THEFT 10 · OWNER 10, T1–T5 · N1–N5 각 2개). 출연은 본인 동의를 받고, 행인이 찍히지 않게 한다.

**① 구도를 맞추고 색 · 밝기를 고정한다** (장소마다 한 번).
```bash
python3 tools.py camview          # 구도 확인 (PC 브라우저 http://192.168.55.1:8080): 책상과 서 있는 사람의 상·하의가 모두 들어오게, 확인 뒤 Ctrl+C
python3 camcheck.py --auto-wb     # 카메라가 고른 색온도를 읽어 수동으로 고정하고, 밝기 · 흰색 · 포화를 점검
python3 camctl.py save            # 점검이 통과하면 지금 값을 cam_preset.json에 저장
```
흰 종이가 희게 보이고 하얗게 날아간 영역(포화)이 2 % 아래면 통과다. 너무 밝으면 `python3 camctl.py set exposure_time_absolute=100`처럼 노출을 낮추고 `python3 camcheck.py`로 다시 점검한다. 녹화 스크립트는 녹화할 때마다 저장한 값을 다시 적용한다(자동 WB · 자동 노출 끔).

**② 대본대로 찍는다.**
```bash
python3 record_plan.py data/plan_submit.csv --out data      # 스페이스 = 녹화 · r = 방금 것 다시 · s = 건너뛰기 · q = 끝
```
- PC 브라우저 `http://192.168.55.1:8080`에 다음 클립 이름 · 할 행동 · 구간 안내가 나온다: 0–5초 빈 책상 → 주인 등장 · 물건 놓기 · 3초 이상 머묾 → 퇴장 → 5초 이상 공백 → 두 번째 사람 등장 · 물건 앞에서 2–3초 전신 노출 → 행동 → 퇴장.
- 녹화는 카메라의 MJPEG를 그대로 mkv에 저장한다(인코딩 · 추론 없음, `ffmpeg -c:v copy`와 같음). 끝난 뒤 프레임 수(40초 = 1200)를 확인하고 mp4로 바꾼다. ffmpeg가 있으면 공지 명령(`-c:v libx264 -preset fast -crf 20 -pix_fmt yuv420p`)을 그대로 쓰고, 없으면 GStreamer x264enc를 쓴다. 변환본 프레임 수까지 맞으면 mkv를 지운다.
- 판정(`demo.sh` · `pipeline.py` · `run_eval.sh`)이 돌고 있으면 녹화하지 않는다(공지: 녹화 중 추론 금지).

**③ 반출 시각을 적는다.**
```bash
python3 tools.py clips --clips data     # PC 브라우저 http://192.168.55.1:8081 에서 클립을 보며 labels.csv의 t_take(물건이 들린 시각, 초)를 적는다
```

**④ 규격을 검사한다.**
```bash
python3 tools.py check --clips data --frames
```
파일명(`c001_T1_on.mp4`) · labels.csv 5칸 · THEFT 10 / OWNER 10 · 유형 분포 · 1280×720 · 30 fps · 1200프레임 · H.264 yuv420p를 확인한다. `✓ 형식 오류 없음`이 나오고 `△` 경고가 없으면 끝.

영상(mp4)에는 출연자가 담기므로 이 공개 저장소에는 올리지 않고(`.gitignore`) 따로 제출한다. 저장소의 `data/`에는 대본 `plan_submit.csv` · `labels.csv` · 녹화 기록 `meta/`(카메라 설정 · 프레임 수)만 둔다. 받은 mp4를 `data/`에 넣으면 2-2절 명령으로 그대로 판정할 수 있다.

---

## 5. 문제가 생기면

| 증상 | 해결 |
|---|---|
| `setup.sh`에서 `엔진 생성 실패` | `logs_setup_trtexec.log` 끝부분 확인. TensorRT(`trtexec`)가 `/usr/src/tensorrt/bin`에 있는지 확인 |
| `llama-server 없음` | VLM 없이도 동작한다(VLM 칸만 빠짐). 쓰려면 0절의 경로에 llama.cpp와 모델을 둔다 |
| `[오류] 카메라를 열 수 없습니다` | 다른 프로그램이 카메라를 쓰는지 `fuser /dev/video0`로 확인. 웹캠 번호가 다르면 `bash demo.sh --cam 1` |
| 브라우저에 아무것도 안 뜸 | 보드에서 `demo.sh`가 실행 중인지 확인, 주소 `http://192.168.55.1:8080`, 새로고침(F5) |
| 화면이 계속 회색 `WAIT` | 화면 안에 사람이 보이는 중이다. 비켜 주면 2초 뒤 시작 (15초가 지나면 그대로 시작) |
| 실시간 화면이 너무 어둡거나 밝음 | 사람 없이 `bash demo.sh calibrate`를 다시 |
| `[중단] 평가가 도는 중` | `pipeline.py` 평가가 돌고 있다. 끝난 뒤 실행 (카메라 · GPU를 같이 쓰면 둘 다 느려짐) |

---

## 6. 동작 원리

```
카메라 → S0 변화 게이트 → S1 YOLO11n(TensorRT) → 추적 → S2 물체 상태
        (빈 화면과 차이)    (사람 · 가방)         (사람별 옷 샘플)  (놓임 → 주인 자리 비움 → 사라짐 1초 확정 → 가져간 사람 나감)
→ S3 경량 판정: 옷 색 분포 + 재식별 임베딩 → 확률 p
   ├ p ≥ 0.65 이고 같은 사람이 아님 → THEFT
   └ 그 밖 → 옷차림 상태 카드
       CPU 칸: 소매 길이 · 팔뚝 색 · 어깨띠 · 머리 잘린 띠 · YOLO 가방
       VLM 칸: 가방 · 머플러 (결론이 바뀔 수 있을 때만, 사라진 시각 + 4.8초 안)
       칸 하나라도 다름 → THEFT / 모두 같음 → p로 결정
```
- 판정 기준: 화면 안 어디든 같은 크기 · 색의 물건이 다시 놓이면 '옮김'(OWNER). 같은 옷이라도 소매를 걷었거나 머플러가 다르면 다른 사람(THEFT).
- 실패 처리: 카메라 끊김 · 멈춤 구간에 물건이 사라지면 UNKNOWN. VLM이 3초를 넘기거나 서버가 없으면 VLM 칸을 건너뛰고 나머지로 판정.
- 모델(`models/`): YOLO11n 640(사람 · 가방, TensorRT FP16) · YOLO11n-pose 320(관절) · fast-reid ResNet50-IBN(재식별, TensorRT FP16) · SmolVLM2 2.2B(llama.cpp). 주요 기준값과 근거는 `core.py`의 `CFG` 주석에 있다.

검증 결과(보드, 4세트 143클립): P 142/143 정답 · 도난 놓침 0 · 오경보 0 · 판정 지연 P95 4.01초 · 메모리 최대 4.08 GB. 실행 결과 원본은 `results/v14_board/`.

---

## 7. 폴더 구성

| 경로 | 내용 |
|---|---|
| `setup.sh` · `demo.sh` · `run_eval.sh` | 준비 · 웹캠 실시간 판정 · 실험군 한 번에 실행 |
| `pipeline.py` | 녹화 영상 판정 (2절) |
| `core.py` | 판정 파이프라인 전체와 기본 설정 `CFG` |
| `live_judge.py` · `yolo_stream.py` | 실시간 판정과 브라우저 화면 |
| `run_clips.py` · `evaluate.py` · `video.py` · `aug.py` | 클립 실행 · 채점 · 영상 읽기 · 입력 변형 |
| `detector.py` · `parts.py` · `reid.py` · `vlm.py` · `emb.py` · `experiments.py` | 검출 · 관절 · 재식별 · VLM · 임베딩 · VLM 서버 명령 |
| `camcheck.py` · `camctl.py` · `record*.py` · `tools.py` · `train_light.py` | 카메라 점검 · 촬영 · 라벨 도구 · 경량 판정기 학습 |
| `models/` | ONNX 모델과 판정기 가중치 (TensorRT 엔진은 `setup.sh`가 보드마다 만듦) |
| `samples/` · `samples_scene2/` | 합성 시험 클립 (2-1절, 리허설용) |
| `data/` | 촬영 대본 `plan_submit.csv` · `labels.csv` · 녹화 기록 `meta/` (영상 mp4는 따로 제출, 4절) |
| `results/v14_board/` | 보드 최종 실행 결과 |
| `docs/` | 보고서 |

## 8. 라이선스 · AI 사용

- YOLO11 (Ultralytics, AGPL-3.0) · fast-reid (Apache-2.0) · SmolVLM2 (Apache-2.0) · llama.cpp (MIT).
- 문제 정의 · 판정 기준 · 설계 방향(옷 특징이 잘 보이는 부위끼리 비교, 같은 옷 계열 차이 탐지, 처음 보는 장면 일반화, 효과 없는 구성 요소는 버림) · 최종 구성 선택 · 데이터 촬영과 라벨 · 보드 실험은 팀이 했다.
- Anthropic Claude는 팀이 정한 방향에 맞춘 코드 구현 · 결과 분석과 개선안 제시 · 문서 초안에 도구로 썼고, 제안은 팀이 보드 결과로 확인한 뒤 채택 여부를 정했다.
