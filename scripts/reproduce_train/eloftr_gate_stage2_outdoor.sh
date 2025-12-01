#!/usr/bin/env bash
set -e  # 只要有一步报错就退出

############################
# User config（自己改这几行）
############################

# 使用哪块 GPU（例如 0 或 "0,1"）
export CUDA_VISIBLE_DEVICES=0

# Stage1 random-exit ELoFTR 的权重路径（相对项目根目录）
PRETRAINED_CKPT="weights/eloftr_stage1_outdoor_random_exit.ckpt"

# 日志 & ckpt 保存目录
EXP_NAME="gate_stage2_outdoor"
LOG_DIR="logs/${EXP_NAME}"

# 训练超参（主要是 DataLoader 的）
BATCH_SIZE=4
NUM_WORKERS=4
GPUS=1   # 单机多卡就填 GPU 数

############################
# 不太需要改的部分
############################

echo "====================================="
echo " Stage2: Train EfficientLoFTR Gate  "
echo "  CKPT     : ${PRETRAINED_CKPT}"
echo "  LOG_DIR  : ${LOG_DIR}"
echo "  BATCH    : ${BATCH_SIZE}"
echo "  N_WORKER : ${NUM_WORKERS}"
echo "  GPUS     : ${GPUS}"
echo "====================================="

# 切到项目根目录（假设脚本是从项目根目录或 scripts/reproduce_train/ 调用）
PROJECT_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/../.." && pwd )"
cd "${PROJECT_ROOT}"

# 如果你用的是 conda 环境，可以在这里手动激活（按自己情况改）：
# source ~/anaconda3/etc/profile.d/conda.sh
# conda activate eloftr

python -u train_gate.py \
  --pretrained_ckpt "${PRETRAINED_CKPT}" \
  --gpus ${GPUS} \
  --batch_size ${BATCH_SIZE} \
  --num_workers ${NUM_WORKERS} \
  --logdir "${LOG_DIR}"
