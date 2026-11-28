#!/bin/bash
# ==============================================================================
# Qwen2.5-3B QuaRot 旋转量化 —— 全流程脚本（全 W4BF16 版）
# ==============================================================================
# 阶段0: QuaRot 全局 Hadamard 旋转融合（严格等价校验 PASS 才保存）
# 阶段1: 导出 ONNX
# 阶段2: 全 W4BF16 编译 bmodel（无 qtable）
# 阶段3: combine 合并为单 bmodel
#
# 与 GSR 的唯一区别：用全局随机 Hadamard 旋转（无分组），
# 目标是对比"分组 sequency 序(GSR)" vs "全局(QuaRot)"哪个更贴合
# BM1684X 的 group=64 W4BF16 量化。
#
# 用法: bash run_quarot_workflow.sh [rotate|export|compile|combine|all]
# ==============================================================================
set -e

# ====== 配置 ======
MODEL_ORIG="/workspace/Qwen2.5-3B-Instruct"
MODEL_QROT="/workspace/qwen_quarot/model"        # 旋转后模型
ONNX_DIR="/workspace/qwen_quarot/onnx"
OUTPUT_DIR="/workspace/qwen_quarot"

SEQ_LENGTH=512
HIDDEN_SIZE=2048
CHIP="bm1684x"
NUM_DEVICE=1
FINAL_BMODEL="${OUTPUT_DIR}/qwen2.5-3b-quarot-w4f16-seq512-1dev.bmodel"
# ==================

# tpu-mlir 环境（与 GSR 工作流一致）
if [ -d /workspace/tpu-mlir/python ]; then
  export PATH="/workspace/tpu-mlir/python/tools:/workspace/tpu-mlir/bin:$PATH"
  export PYTHONPATH="/workspace/tpu-mlir/python:$PYTHONPATH"
fi
export LD_LIBRARY_PATH=/opt/sophon/libsophon-current/lib:${LD_LIBRARY_PATH}

echo "============================================"
echo "Qwen2.5-3B QuaRot 全局旋转量化流程 (全 W4BF16)"
echo "原始模型: ${MODEL_ORIG}"
echo "旋转输出: ${MODEL_QROT}"
echo "============================================"

# ---------- 0. QuaRot 旋转融合 ----------
do_rotate() {
  echo "[0/4] QuaRot 旋转融合 ..."
  python3 "$(dirname "$0")/apply_quarot_rotation.py" \
      --model_path "${MODEL_ORIG}" \
      --output_dir "${MODEL_QROT}" \
      --dtype float32 --verify
  echo "[0/4] 旋转融合完成: ${MODEL_QROT}"
}

# ---------- 1. 导出 ONNX ----------
do_export() {
  echo "[1/4] 导出 ONNX ..."
  mkdir -p "${ONNX_DIR}"
  export OMP_NUM_THREADS=$(nproc)
  export MKL_NUM_THREADS=$(nproc)
  export OPENBLAS_NUM_THREADS=$(nproc)
  python3 "$(dirname "$0")/export_onnx.py" \
      --model_path "${MODEL_QROT}" \
      --output "${ONNX_DIR}" \
      --seq_length ${SEQ_LENGTH} --device cpu
  echo "[1/4] ONNX 导出完成: ${ONNX_DIR}"
}

# ---------- 2. 编译全部子模型（全 W4BF16，无 qtable）----------
do_compile() {
  WORKDIR="${OUTPUT_DIR}/compile_w4f16"
  mkdir -p ${WORKDIR}
  echo "[2/4] 全 W4BF16 编译（无 qtable）..."

  MODELS=""

  # [2-a] embedding + embedding_cache (BF16)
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
      --quantize BF16 --quant_output \
      --chip ${CHIP} --num_device ${NUM_DEVICE} \
      --model embedding.bmodel 2>&1 | tail -3

  model_transform.py \
      --model_name embedding_cache \
      --model_def ${ONNX_DIR}/embedding.pt \
      --input_shapes "[[1,1]]" \
      --input_types "int32" \
      --mlir embedding_cache.mlir 2>&1 | tail -3
  model_deploy.py \
      --mlir embedding_cache.mlir \
      --quantize BF16 --quant_output \
      --chip ${CHIP} --num_device ${NUM_DEVICE} \
      --model embedding_cache.bmodel 2>&1 | tail -3

  rm -f *.npz
  MODELS="$MODELS ${EMB_DIR}/embedding.bmodel ${EMB_DIR}/embedding_cache.bmodel"
  popd > /dev/null
  echo "  -> embedding 完成"

  # [2-b] lm_head + greedy_head + penalty_sample_head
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
      --quantize W4BF16 --q_group_size 64 --quant_input \
      --chip ${CHIP} --num_device ${NUM_DEVICE} \
      --model lm_head.bmodel 2>&1 | tail -3

  model_transform.py \
      --model_name greedy_head \
      --model_def ${ONNX_DIR}/greedy_head.onnx \
      --mlir greedy_head.mlir 2>&1 | tail -3
  model_deploy.py \
      --mlir greedy_head.mlir \
      --chip ${CHIP} --num_device ${NUM_DEVICE} \
      --model greedy_head.bmodel 2>&1 | tail -3

  model_transform.py \
      --model_name penalty_sample_head \
      --model_def ${ONNX_DIR}/penalty_sample_head.onnx \
      --mlir penalty_sample_head.mlir 2>&1 | tail -3
  model_deploy.py \
      --mlir penalty_sample_head.mlir \
      --chip ${CHIP} --num_device ${NUM_DEVICE} \
      --model penalty_sample_head.bmodel 2>&1 | tail -3

  rm -f *.npz
  MODELS="$MODELS ${LMH_DIR}/lm_head.bmodel ${LMH_DIR}/greedy_head.bmodel ${LMH_DIR}/penalty_sample_head.bmodel"
  popd > /dev/null
  echo "  -> lm_head 完成"

  # [2-c] prefill_block + decode_block（全 W4BF16，去掉 qtable）
  BLK_DIR="${WORKDIR}/block"
  mkdir -p ${BLK_DIR}
  pushd ${BLK_DIR} > /dev/null

  model_transform.py \
      --model_name prefill_block \
      --model_def ${ONNX_DIR}/block/block.onnx \
      --mlir prefill_block.mlir 2>&1 | tail -3
  model_deploy.py \
      --mlir prefill_block.mlir \
      --quantize W4BF16 --q_group_size 64 --quant_input --quant_output \
      --chip ${CHIP} --num_device ${NUM_DEVICE} \
      --model prefill_block.bmodel 2>&1 | tail -5

  model_transform.py \
      --model_name decode_block \
      --model_def ${ONNX_DIR}/cache/cache.onnx \
      --mlir decode_block.mlir 2>&1 | tail -3
  model_deploy.py \
      --mlir decode_block.mlir \
      --quantize W4BF16 --q_group_size 64 --quant_input --quant_output \
      --chip ${CHIP} --num_device ${NUM_DEVICE} \
      --addr_mode io_alone \
      --model decode_block.bmodel 2>&1 | tail -5

  rm -f *.npz
  MODELS="$MODELS ${BLK_DIR}/prefill_block.bmodel ${BLK_DIR}/decode_block.bmodel"
  popd > /dev/null
  echo "  -> blocks 完成"

  echo "[2/4] 全部子模型编译完成"
}

# ---------- 3. 合并 bmodel ----------
do_combine() {
  echo "[3/4] 合并所有 bmodel ..."
  WORKDIR="${OUTPUT_DIR}/compile_w4f16"
  MODELS=""
  MODELS="$MODELS ${WORKDIR}/embedding/embedding.bmodel"
  MODELS="$MODELS ${WORKDIR}/embedding/embedding_cache.bmodel"
  MODELS="$MODELS ${WORKDIR}/lm_head/lm_head.bmodel"
  MODELS="$MODELS ${WORKDIR}/lm_head/greedy_head.bmodel"
  MODELS="$MODELS ${WORKDIR}/lm_head/penalty_sample_head.bmodel"
  MODELS="$MODELS ${WORKDIR}/block/prefill_block.bmodel"
  MODELS="$MODELS ${WORKDIR}/block/decode_block.bmodel"
  model_tool --combine $MODELS -o ${FINAL_BMODEL} 2>&1 | tail -3
  echo "[3/4] 合并完成: ${FINAL_BMODEL}"
  ls -lh ${FINAL_BMODEL}
}

# ---------- 入口 ----------
case "${1:-all}" in
  rotate)  do_rotate ;;
  export)  do_export ;;
  compile) do_compile ;;
  combine) do_combine ;;
  all)     do_rotate; do_export; do_compile; do_combine ;;
  *) echo "用法: $0 [rotate|export|compile|combine|all]"; exit 1 ;;
esac

echo ""
echo "============================================"
echo "流程结束。下一步：用 pipeline 推理测试"
echo "  python3 /workspace/qwen_opt_demo/pipeline.py -m ${FINAL_BMODEL} -c ..."
echo "============================================"