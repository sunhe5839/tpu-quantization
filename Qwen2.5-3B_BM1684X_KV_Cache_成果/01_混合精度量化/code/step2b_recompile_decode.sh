#!/bin/bash
# ==============================================================================
# step2b：重新编译 decode_block 并重新合并 bmodel
#
# 背景：修复 decode 阶段 RoPE 位置 bug（BlockCache 之前固定用 position 0 的
#       cos/sin），重新导出 cache.onnx 后，只需重编译 decode_block，其余
#       （embedding/lm_head/prefill_block）的子模型 bmodel 复用上次编译结果。
#
# 前提：已重跑 step1_export_onnx.sh 生成新的 cache.onnx（含 position_ids 输入）
# ==============================================================================
set -e

# ====== 配置 ======
ONNX_DIR="/workspace/qwen_mixed_precision/onnx"
OUTPUT_DIR="/workspace/qwen_mixed_precision"
QTABLE="${OUTPUT_DIR}/qtable_cos_kl_consensus.txt"

SEQ_LENGTH=512
HIDDEN_SIZE=2048
CHIP="bm1684x"
NUM_DEVICE=1
# ==================

WORKDIR="${OUTPUT_DIR}/compile_f16_int4"
mkdir -p ${WORKDIR}

echo "============================================"
echo "step2b: 重编译 decode_block + 重新合并"
echo "============================================"

if [ ! -f "$ONNX_DIR/cache/cache.onnx" ]; then
    echo "ERROR: 找不到新导出的 cache.onnx，请先重跑 step1_export_onnx.sh"
    exit 1
fi
if [ ! -f "$QTABLE" ]; then
    echo "ERROR: qtable 不存在: ${QTABLE}"
    exit 1
fi

# ====== 只重编译 decode_block ======
BLK_DIR="${WORKDIR}/block"
mkdir -p ${BLK_DIR}
pushd ${BLK_DIR} > /dev/null

echo ">> 编译 decode_block ..."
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
echo "  -> decode_block 完成"
popd > /dev/null

# ====== 重新合并（复用其他子模型，decode_block 用新编译的）=====
echo ">> 重新合并所有子模型 ..."
OUT_BMODEL="${OUTPUT_DIR}/qwen2.5-3b-mixed-f16-int4-seq${SEQ_LENGTH}-1dev.bmodel"
model_tool --combine ${WORKDIR}/embedding/embedding.bmodel \
    ${WORKDIR}/embedding/embedding_cache.bmodel \
    ${WORKDIR}/lm_head/lm_head.bmodel \
    ${WORKDIR}/lm_head/greedy_head.bmodel \
    ${WORKDIR}/lm_head/penalty_sample_head.bmodel \
    ${WORKDIR}/block/prefill_block.bmodel \
    ${WORKDIR}/block/decode_block.bmodel \
    -o ${OUT_BMODEL} 2>&1 | tail -3

echo ""
echo "============================================"
echo "合并完成！"
echo "============================================"
echo "输出文件: ${OUT_BMODEL}"
ls -lh ${OUT_BMODEL}