#!/bin/bash
# ==============================================================================
# 步骤2：编译 F16+INT4 混合精度 bmodel
#
# 精度策略：
#   - qtable 中列出的 365 个敏感层 → F16 高精度保护
#   - qtable 中未列出的其他所有层 → W4BF16 (INT4) 激进量化
#
# 依赖：
#   - /workspace/qwen_mixed_precision/onnx/       （步骤1导出的ONNX）
#   - /workspace/qwen_mixed_precision/qtable_cos_kl_consensus.txt （365层敏感层）
# ==============================================================================
set -e

# ====== 配置 ======
ONNX_DIR="/workspace/qwen_mixed_precision/onnx"
OUTPUT_DIR="/workspace/qwen_mixed_precision"
# qtable 选择：交集(最可靠365层) 或 并集(最全面530层)
QTABLE="${OUTPUT_DIR}/qtable_cos_kl_consensus.txt"
# QTABLE="${OUTPUT_DIR}/qtable_cos_kl_union.txt"

SEQ_LENGTH=512
NUM_LAYERS=36
HIDDEN_SIZE=2048
CHIP="bm1684x"
NUM_DEVICE=1
# ==================

WORKDIR="${OUTPUT_DIR}/compile_f16_int4"
mkdir -p ${WORKDIR}

echo "============================================"
echo "Qwen2.5-3B F16+INT4 混合精度编译"
echo "============================================"
echo "ONNX 目录: ${ONNX_DIR}"
echo "QTABLE:   ${QTABLE}"
echo "输出目录: ${WORKDIR}"
echo "seq_len:  ${SEQ_LENGTH}"
echo ""

# ====== 检查 ======
if [ ! -f "$QTABLE" ]; then
    echo "ERROR: qtable 不存在: ${QTABLE}"
    exit 1
fi
if [ ! -d "$ONNX_DIR" ]; then
    echo "ERROR: ONNX 目录不存在: ${ONNX_DIR}，请先运行 step1_export_onnx.sh"
    exit 1
fi
QTABLE_LINES=$(grep -v "^#" ${QTABLE} | grep -v "^$" | wc -l)
echo "qtable 包含 ${QTABLE_LINES} 个敏感层（将用 F16 保护）"
echo ""

MODELS=""

# ==================================================================
# [1/4] embedding (BF16) — 输入是int32 token_ids，保持BF16
# ==================================================================
echo "[1/4] 编译 embedding..."
EMB_DIR="${WORKDIR}/embedding"
mkdir -p ${EMB_DIR}
pushd ${EMB_DIR} > /dev/null

model_transform.py \
    --model_name embedding \
    --model_def ${ONNX_DIR}/embedding.pt \
    --input_shapes "[[1,${SEQ_LENGTH}]]" \
    --input_types "int32" \
    --mlir embedding.mlir 2>&1 | tail -3

model_deploy.py \
    --mlir embedding.mlir \
    --quantize BF16 \
    --quant_output \
    --chip ${CHIP} \
    --num_device ${NUM_DEVICE} \
    --model embedding.bmodel 2>&1 | tail -3

model_transform.py \
    --model_name embedding_cache \
    --model_def ${ONNX_DIR}/embedding.pt \
    --input_shapes "[[1,1]]" \
    --input_types "int32" \
    --mlir embedding_cache.mlir 2>&1 | tail -3

model_deploy.py \
    --mlir embedding_cache.mlir \
    --quantize BF16 \
    --quant_output \
    --chip ${CHIP} \
    --num_device ${NUM_DEVICE} \
    --model embedding_cache.bmodel 2>&1 | tail -3

rm -f *.npz
MODELS="$MODELS ${EMB_DIR}/embedding.bmodel ${EMB_DIR}/embedding_cache.bmodel"
popd > /dev/null
echo "  -> embedding 完成"

# ==================================================================
# [2/4] lm_head + greedy_head + penalty_sample_head
#   lm_head 用 W4BF16（不在敏感层范围内，因为qtable只覆盖block内的层）
# ==================================================================
echo "[2/4] 编译 lm_head..."
LMH_DIR="${WORKDIR}/lm_head"
mkdir -p ${LMH_DIR}
pushd ${LMH_DIR} > /dev/null

model_transform.py \
    --model_name lm_head \
    --model_def ${ONNX_DIR}/lm_head.pt \
    --input_shapes "[[1,${HIDDEN_SIZE}]]" \
    --mlir lm_head.mlir 2>&1 | tail -3

model_deploy.py \
    --mlir lm_head.mlir \
    --quantize W4BF16 --q_group_size 64 \
    --quant_input \
    --chip ${CHIP} \
    --num_device ${NUM_DEVICE} \
    --model lm_head.bmodel 2>&1 | tail -3

model_transform.py \
    --model_name greedy_head \
    --model_def ${ONNX_DIR}/greedy_head.onnx \
    --mlir greedy_head.mlir 2>&1 | tail -3

model_deploy.py \
    --mlir greedy_head.mlir \
    --chip ${CHIP} \
    --num_device ${NUM_DEVICE} \
    --model greedy_head.bmodel 2>&1 | tail -3

model_transform.py \
    --model_name penalty_sample_head \
    --model_def ${ONNX_DIR}/penalty_sample_head.onnx \
    --mlir penalty_sample_head.mlir 2>&1 | tail -3

model_deploy.py \
    --mlir penalty_sample_head.mlir \
    --chip ${CHIP} \
    --num_device ${NUM_DEVICE} \
    --model penalty_sample_head.bmodel 2>&1 | tail -3

rm -f *.npz
MODELS="$MODELS ${LMH_DIR}/lm_head.bmodel ${LMH_DIR}/greedy_head.bmodel ${LMH_DIR}/penalty_sample_head.bmodel"
popd > /dev/null
echo "  -> lm_head 完成"

# ==================================================================
# [3/4] blocks（核心：prefill_block + decode_block，带 qtable 混合精度）
#   默认量化: W4BF16（--quantize W4BF16）
#   qtable覆盖: F16（不量化，保持高精度）
# ==================================================================
echo "[3/4] 编译 blocks（prefill + decode，带混合精度qtable）..."
BLK_DIR="${WORKDIR}/block"
mkdir -p ${BLK_DIR}
pushd ${BLK_DIR} > /dev/null

# ---- prefill_block ----
model_transform.py \
    --model_name prefill_block \
    --model_def ${ONNX_DIR}/block/block.onnx \
    --mlir prefill_block.mlir 2>&1 | tail -3

model_deploy.py \
    --mlir prefill_block.mlir \
    --quantize W4BF16 --q_group_size 64 \
    --quant_input \
    --quant_output \
    --chip ${CHIP} \
    --num_device ${NUM_DEVICE} \
    --quantize_table ${QTABLE} \
    --model prefill_block.bmodel 2>&1 | tail -5

echo "  -> prefill_block 完成"

# ---- decode_block ----
model_transform.py \
    --model_name decode_block \
    --model_def ${ONNX_DIR}/cache/cache.onnx \
    --mlir decode_block.mlir 2>&1 | tail -3

model_deploy.py \
    --mlir decode_block.mlir \
    --quantize W4BF16 --q_group_size 64 \
    --quant_input \
    --quant_output \
    --chip ${CHIP} \
    --num_device ${NUM_DEVICE} \
    --quantize_table ${QTABLE} \
    --addr_mode io_alone \
    --model decode_block.bmodel 2>&1 | tail -5

rm -f *.npz
MODELS="$MODELS ${BLK_DIR}/prefill_block.bmodel ${BLK_DIR}/decode_block.bmodel"
popd > /dev/null
echo "  -> blocks 完成"

# ==================================================================
# [4/4] combine：把所有子模型合并为一个 bmodel
# ==================================================================
echo "[4/4] 合并所有 bmodel..."
OUT_BMODEL="${OUTPUT_DIR}/qwen2.5-3b-mixed-f16-int4-seq${SEQ_LENGTH}-1dev.bmodel"
model_tool --combine $MODELS -o ${OUT_BMODEL} 2>&1 | tail -3

echo ""
echo "============================================"
echo "编译完成！"
echo "============================================"
echo "输出文件: ${OUT_BMODEL}"
ls -lh ${OUT_BMODEL}
echo ""
echo "qtable:    ${QTABLE} (${QTABLE_LINES} 层 F16)"
echo "默认精度:  W4BF16 (其余层)"
echo ""
echo "下一步（服务器测试）："
echo "  python3 /workspace/qwen2.5_INT8/python_demo/pipeline.py \\"
echo "      --bmodel_path ${OUT_BMODEL} \\"
echo "      --config_path /workspace/qwen2.5_INT8/config \\"
echo "      --tokenizer_path /workspace/qwen2.5_INT8/config"
