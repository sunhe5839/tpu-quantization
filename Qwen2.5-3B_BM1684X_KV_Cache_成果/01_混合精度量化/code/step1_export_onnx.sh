#!/bin/bash
# ==============================================================================
# 步骤1：导出 ONNX（embedding / lm_head / block / cache）
# ==============================================================================
set -e

# ====== 配置 ======
MODEL_PATH="/workspace/Qwen2.5-3B-Instruct"
OUT_DIR="/workspace/qwen_mixed_precision/onnx"
SEQ_LENGTH=512
DEVICE="cpu"           # 服务器有GPU可改为cuda
# ==================

mkdir -p ${OUT_DIR}

echo "============================================"
echo "导出 Qwen2.5-3B ONNX"
echo "模型: ${MODEL_PATH}"
echo "输出: ${OUT_DIR}"
echo "seq_length: ${SEQ_LENGTH}"
echo "device: ${DEVICE}"
echo "============================================"

cd /workspace/LLM-TPU/models/Qwen2_5/python_demo_opt

python3 export_onnx.py \
    --model_path ${MODEL_PATH} \
    --output ${OUT_DIR} \
    --seq_length ${SEQ_LENGTH} \
    --device ${DEVICE}

echo ""
echo "ONNX 导出完成！检查输出："
ls -lh ${OUT_DIR}/
echo ""
echo "block: $(ls ${OUT_DIR}/block/ 2>/dev/null)"
echo "cache: $(ls ${OUT_DIR}/cache/ 2>/dev/null)"
