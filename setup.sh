#!/usr/bin/env bash
# 처음 실행하는 사람용 준비 (odai 계정, sudo·인터넷·torch 불필요). 여러 번 실행해도 안전하다.
#   cd ~/theft && bash setup.sh
# 하는 일: ① 라이브러리 버전 확인 ② YOLO11n TensorRT 엔진이 없으면 만들기(수 분) ③ VLM 서버·모델 파일 확인 ④ 판정 모델 파일 확인 ⑤ 합성 클립 1개로 시험 실행
cd "$(dirname "$0")" || exit 1
export PATH=/usr/local/cuda/bin:/usr/src/tensorrt/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$HOME/llama.cpp/build/bin:${LD_LIBRARY_PATH:-}
ok() { echo "  [OK] $*"; }
ng() { echo "  [!!] $*"; BAD=1; }
BAD=0
echo "== 1. 라이브러리"
python3 - <<'PY' || BAD=1
import sys
import cv2, numpy
print(f"  python {sys.version.split()[0]} · OpenCV {cv2.__version__} · numpy {numpy.__version__}")
b = cv2.getBuildInformation()
print("  OpenCV FFMPEG:", "YES" if "FFMPEG:                      YES" in b else "?", "· GStreamer:", "YES" if "GStreamer:                   YES" in b else "?")
try:
    import tensorrt
    print("  TensorRT", tensorrt.__version__)
except Exception as e:
    print("  [!!] TensorRT 없음:", e); sys.exit(1)
PY
echo "== 2. 사람 검출 엔진 (YOLO11n TensorRT FP16)"
if [ -f models/yolo11n_640_fp16.engine ]; then ok "models/yolo11n_640_fp16.engine 있음"; else
  echo "  엔진이 없어 만듭니다 (보드마다 한 번, 약 5~8분)…"
  trtexec --onnx=models/yolo11n_640.onnx --saveEngine=models/yolo11n_640_fp16.engine --fp16 > logs_setup_trtexec.log 2>&1 \
    && ok "엔진 생성 완료" || ng "엔진 생성 실패 → logs_setup_trtexec.log 확인"
fi
if [ -f models/reid_r50ibn_256x128.onnx ]; then
  echo "== 2b. 재식별 엔진 (v10: fast-reid R50-IBN TensorRT FP16)"
  if [ -f models/reid_r50ibn_256x128_fp16.engine ]; then ok "models/reid_r50ibn_256x128_fp16.engine 있음"; else
    echo "  엔진이 없어 만듭니다 (보드마다 한 번, 1~3분)…"
    python3 -c "import reid; r = reid.ReID('trt'); print('  backend', r.backend_name)" > logs_setup_reid.log 2>&1 \
      && ok "재식별 엔진 생성 완료" || echo "  [--] 재식별 엔진 생성 실패 → OpenCV(CPU)로 대신함 (logs_setup_reid.log)"
  fi
fi
echo "== 3. 상위 판정 (VLM: llama.cpp + SmolVLM2)"
M=$HOME/vlm_lab/models/smolvlm2
[ -x "$HOME/llama.cpp/build/bin/llama-server" ] && ok "llama-server 있음" || echo "  [--] llama-server 없음 → VLM 판정은 경량 결과로 대신함(실패 처리). 임베딩 판정(judge=emb)은 VLM 없이 동작"
[ -f "$M/SmolVLM2-2.2B-Instruct-Q4_K_M.gguf" ] && [ -f "$M/mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf" ] && ok "SmolVLM2 모델 있음 ($M)" || echo "  [--] SmolVLM2 모델 없음 ($M)"
echo "== 4. 판정 모델 파일"
for f in models/light_model.json models/vlm_calib.json models/emb_calib.json models/yolo11n_320_feat.onnx; do
  [ -f "$f" ] && ok "$f" || echo "  [--] $f 없음 (저장소에서 models/ 폴더를 다시 받으세요)"
done
echo "== 5. 시험 실행 (합성 클립 1개, 경량만)"
mkdir -p results
python3 pipeline.py samples/s01_T1.mp4 --mode B1 --labels samples/labels.csv --out results/setup_check --no-strip --no-power 2>&1 \
  | grep -v "\[TRT\] \[W\]" | tail -8
[ $BAD = 0 ] && echo "== 준비 완료: python3 pipeline.py <클립.mp4 …> 로 실행 (README 2절)" || echo "== 위 [!!] 항목을 먼저 해결하세요"
