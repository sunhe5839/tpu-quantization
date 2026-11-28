#!/bin/bash
# ==============================================================================
# Qwen2.5-3B DFRot 旋转量化 —— 全流程脚本（全 W4BF16 版）
# ==============================================================================
# 论文: DFRot (COLM 2025) —— 需要"训练"的旋转量化方法
#
# 与 GSR/QuaRot (train-free) 的区别：
#   DFRot 的旋转矩阵不是固定的 Hadamard，而是通过正交 Procrustes 变换
#   (SVD 闭式解) 在校准数据上迭代优化得到的，最小化旋转后激活的量化误差。
#   优化过程是纯线性代数 (SVD/QR)，不需要梯度反传，CPU 可跑。
#
# 阶段0: calibrate —— 跑一次模型前向，收集每层 RMSNorm 激活 (CPU)
# 阶段1: optimize  —— Procrustes 迭代优化旋转矩阵 (CPU, 纯 SVD)
# 阶段2: rotate    —— 将学到的旋转融合进模型权重 (等价校验 PASS 才保存)
# 阶段3: export    —— 导出 ONNX
# 阶段4: compile   —— 全 W4BF16 编译 bmodel
# 阶段5: combine   —— 合并为单 bmodel
#
# 用法: bash run_dfrot_workflow.sh [calibrate|optimize|rotate|export|compile|combine|all]
# ==============================================================================
set -e

# ====== 配置 ======
MODEL_ORIG="/workspace/Qwen2.5-3B-Instruct"
CALIB_DIR="/workspace/qwen_dfrot/calibration"
ROTATION_DIR="/workspace/qwen_dfrot/rotation"
MODEL_QROT="/workspace/qwen_dfrot/model"        # 旋转后模型
ONNX_DIR="/workspace/qwen_dfrot/onnx"
OUTPUT_DIR="/workspace/qwen_dfrot"

# Procrustes 优化超参（论文默认）
ROTATE_MODE="hadamard"     # 初始旋转: hadamard 或 random
ALPHA=5                    # massive activation 重要性权重（原100太激进，降为5）
ALTER_NUM=100              # 交替优化轮数
N_BITS=4                   # 模拟量化位宽
NSAMPLES=8                 # 校准样本数（1 个太少，8 个更稳定）

SEQ_LENGTH=512
HIDDEN_SIZE=2048
CHIP="bm1684x"
NUM_DEVICE=1
FINAL_BMODEL="${OUTPUT_DIR}/qwen2.5-3b-dfrot-w4f16-seq512-1dev.bmodel"
ROTATION_NPY="${ROTATION_DIR}/Qwen2.5-3B-${N_BITS}.npy"
# ==================

# tpu-mlir 环境（与 GSR/QuaRot 工作流一致）
if [ -d /workspace/tpu-mlir/python ]; then
  export PATH="/workspace/tpu-mlir/python/tools:/workspace/tpu-mlir/bin:$PATH"
  export PYTHONPATH="/workspace/tpu-mlir/python:$PYTHONPATH"
fi
export LD_LIBRARY_PATH=/opt/sophon/libsophon-current/lib:${LD_LIBRARY_PATH}

echo "============================================"
echo "Qwen2.5-3B DFRot 旋转量化流程 (全 W4BF16)"
echo "原始模型: ${MODEL_ORIG}"
echo "旋转输出: ${MODEL_QROT}"
echo "============================================"

# ---------- 0. 生成校准数据 ----------
do_calibrate() {
  echo "[0/5] 生成校准数据 (CPU 前向, ${NSAMPLES} 样本) ..."
  mkdir -p "${CALIB_DIR}"
  python3 "$(dirname "$0")/generate_calibration_cpu.py" \
      --model "${MODEL_ORIG}" \
      --nsamples ${NSAMPLES} \
      --seqlen ${SEQ_LENGTH} \
      --output_dir "${CALIB_DIR}"
  echo "[0/5] 校准数据完成: ${CALIB_DIR}"
}

# ---------- 1. Procrustes 优化旋转矩阵 ----------
do_optimize() {
  echo "[1/5] Procrustes 优化旋转矩阵 (CPU, SVD) ..."
  mkdir -p "${ROTATION_DIR}"
  python3 "$(dirname "$0")/optimize_procrustes_cpu.py" \
      --calibration "${CALIB_DIR}/qwen2.5-3b_rmsnorm.pkl" \
      --rotate_mode "${ROTATE_MODE}" \
      --alpha ${ALPHA} \
      --alter_num ${ALTER_NUM} \
      --n_bits ${N_BITS} \
      --output_dir "${ROTATION_DIR}"
  echo "[1/5] 旋转矩阵优化完成: ${ROTATION_NPY}"
}

# ---------- 2. 旋转融合 ----------
do_rotate() {
  echo "[2/5] DFRot 旋转融合 ..."
  python3 "$(dirname "$0")/apply_dfrot_rotation.py" \
      --model_path "${MODEL_ORIG}" \
      --rotation_matrix "${ROTATION_NPY}" \
      --output_dir "${MODEL_QROT}" \
      --dtype float32 --verify
  echo "[2/5] 旋转融合完成: ${MODEL_QROT}"
}

# ---------- 3. 导出 ONNX ----------
do_export() {
  echo "[3/5] 导出 ONNX ..."
  mkdir -p "${ONNX_DIR}"
  export OMP_NUM_THREADS=$(nproc)
  export MKL_NUM_THREADS=$(nproc)
  export OPENBLAS_NUM_THREADS=$(nproc)
  python3 "$(dirname "$0")/export_onnx.py" \
      --model_path "${MODEL_QROT}" \
      --output "${ONNX_DIR}" \
      --seq_length ${SEQ_LENGTH} --device cpu
  echo "[3/5] ONNX 导出完成: ${ONNX_DIR}"
}

# ---------- 4. 编译全部子模型（全 W4BF16，无 qtable）----------
do_compile() {
  WORKDIR="${OUTPUT_DIR}/compile_w4f16"
  mkdir -p ${WORKDIR}
  echo "[4/5] 全 W4BF16 编译（无 qtable）..."

  MODELS=""

  # [4-a] embedding + embedding_cache (BF16)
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

  # [4-b] lm_head + greedy_head + penalty_sample_head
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

  # [4-c] prefill_block + decode_block（全 W4BF16）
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

  echo "[4/5] 全部子模型编译完成"
}

# ---------- 5. 合并 bmodel ----------
do_combine() {
  echo "[5/5] 合并所有 bmodel ..."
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
  echo "[5/5] 合并完成: ${FINAL_BMODEL}"
  ls -lh ${FINAL_BMODEL}
}

# ---------- 入口 ----------
case "${1:-all}" in
  calibrate) do_calibrate ;;
  optimize)  do_optimize ;;
  rotate)    do_rotate ;;
  export)    do_export ;;
  compile)   do_compile ;;
  combine)   do_combine ;;
  all)       do_calibrate; do_optimize; do_rotate; do_export; do_compile; do_combine ;;
  *) echo "用法: $0 [calibrate|optimize|rotate|export|compile|combine|all]"; exit 1 ;;
esac

echo ""
echo "============================================"
echo "流程结束。下一步：用 pipeline 推理测试"
echo "  python3 /workspace/qwen_opt_demo/pipeline.py -m ${FINAL_BMODEL} -c ..."
echo "============================================"
