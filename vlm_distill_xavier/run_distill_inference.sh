#!/usr/bin/env bash
# Distill Inference 노드 실행 — Xavier 실차 (Qwen2.5VL-3B LoRA)
# 사용법:
#   ./run_distill_inference.sh
#   VLM_MODEL_PATH=/path/to/lora ./run_distill_inference.sh
#   VLM_MODEL_SIZE=7b ./run_distill_inference.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── 한글 출력 깨짐 방지
export PYTHONIOENCODING=utf-8
export PYTHONUTF8=1
export LANG="${LANG:-C.UTF-8}"
export LC_ALL="${LC_ALL:-C.UTF-8}"

# ── HuggingFace 캐시 (Xavier 로컬 디스크 절약)
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${SCRIPT_DIR}/.hf_cache}"
export HF_HOME="${HF_HOME:-${SCRIPT_DIR}/.hf_cache}"

# ── ROS 환경
source /opt/ros/noetic/setup.bash

export ROS_MASTER_URI="${ROS_MASTER_URI:-http://192.168.11.10:11311}"

# ROS_IP 자동 감지 (Master 로 라우팅되는 실제 출발지 IP)
MASTER_HOST="$(echo "$ROS_MASTER_URI" | sed -E 's#^https?://([^:/]+).*#\1#')"
DETECTED_IP="$(ip -4 route get "$MASTER_HOST" 2>/dev/null | grep -oP 'src \K[0-9.]+' | head -1)"
[[ -z "$DETECTED_IP" ]] && DETECTED_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
if [[ -n "$DETECTED_IP" ]]; then
  export ROS_IP="$DETECTED_IP"
  echo "[INFO] ROS_IP=$ROS_IP  (master=$MASTER_HOST)"
else
  echo "[WARN] ROS_IP 자동 감지 실패 — 'export ROS_IP=<이 머신 IP>' 후 재실행하세요"
fi
unset ROS_HOSTNAME

# ── catkin workspace
for ws in \
  "$HOME/catkin_ws/devel/setup.bash" \
  "/home/nvidia/catkin_ws/devel/setup.bash" \
  "$HOME/capstone/devel/setup.bash"; do
  if [[ -f "$ws" ]]; then
    # shellcheck disable=SC1090
    source "$ws"
    echo "[INFO] workspace sourced: $ws"
    break
  fi
done

# ── 파라미터 (환경변수로 재정의 가능)
MODEL_PATH="${VLM_MODEL_PATH:-${SCRIPT_DIR}/models/qwen25vl_3b_obstacle_lora}"
MODEL_SIZE="${VLM_MODEL_SIZE:-3b}"
OUT_TOPIC="${VLM_OUT_TOPIC:-/xai/vlm_log}"

echo "[INFO] model_path=$MODEL_PATH"
echo "[INFO] model_size=$MODEL_SIZE"
echo "[INFO] output_topic=$OUT_TOPIC"

if [[ ! -f "${MODEL_PATH}/adapter_config.json" ]]; then
  echo "[ERROR] LoRA 어댑터 없음: ${MODEL_PATH}/adapter_config.json"
  echo "        Xavier에 모델 파일을 복사했는지 확인하세요:"
  echo "        scp -r vlm_distill/models/qwen25vl_3b_obstacle_lora nvidia@<xavier_ip>:~/vlm_distill/models/"
  exit 1
fi

exec python3 "${SCRIPT_DIR}/step6_inference_node.py" \
  --model-path "$MODEL_PATH" \
  --model-size "$MODEL_SIZE" \
  --output-topic "$OUT_TOPIC" \
  "$@"
