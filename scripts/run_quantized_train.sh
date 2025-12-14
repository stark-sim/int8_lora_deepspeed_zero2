#!/bin/bash
# INT8 + LoRA + DeepSpeed ZeRO-2 高功率训练脚本
# 功率: ~240W/GPU (vs QLoRA+ZeRO-3 的 ~70W)

set -e

# 项目路径
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 节点配置
NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

# 环境变量
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

# 代理配置
export http_proxy="${http_proxy:-http://100.64.0.93:7890}"
export https_proxy="${https_proxy:-http://100.64.0.93:7890}"

# 禁用 conda
conda deactivate 2>/dev/null || true
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_EXE CONDA_PYTHON_EXE CONDA_SHLVL

# 虚拟环境路径
VENV_PATH="${VENV_PATH:-$PROJECT_DIR/.venv}"

# 缓存目录 - 放在用户目录下以共用资源
export HF_HOME="$HOME/.cache/huggingface"
export HF_DATASETS_CACHE="$HOME/.cache/huggingface/datasets"
export TRANSFORMERS_CACHE="$HOME/.cache/huggingface/transformers"
export TORCH_EXTENSIONS_DIR="$HOME/.cache/torch_extensions"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_EXTENSIONS_DIR"

# 输出目录
OUTPUT_DIR="$PROJECT_DIR/outputs"
mkdir -p "$OUTPUT_DIR"

# PATH 配置
export PATH="$VENV_PATH/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export LD_LIBRARY_PATH="$VENV_PATH/lib/python3.13/site-packages/torch/lib:/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64"
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6"

# NCCL 配置
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"

# 计算 world size
WORLD_SIZE=$((NNODES * NPROC_PER_NODE))

# 训练配置
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-16}"
TRAIN_STEPS="${TRAIN_STEPS:-200}"
LR="${LR:-2e-5}"
SEQ_LENGTH="${SEQ_LENGTH:-512}"

# 模型配置
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-7B-Instruct}"

echo "=============================================="
echo "INT8 + LoRA + DeepSpeed ZeRO-2 训练"
echo "=============================================="
echo "Project: $PROJECT_DIR"
echo "Node: $NODE_RANK / $NNODES"
echo "Master: $MASTER_ADDR:$MASTER_PORT"
echo "World size: $WORLD_SIZE"
echo "Model: $MODEL_NAME"
echo "Batch: micro=$MICRO_BATCH_SIZE, global=$GLOBAL_BATCH_SIZE"
echo "Seq length: $SEQ_LENGTH"
echo "Output: $OUTPUT_DIR"
echo "=============================================="

# 激活虚拟环境
if [ -f "$VENV_PATH/bin/activate" ]; then
    source "$VENV_PATH/bin/activate"
fi

# 训练脚本路径
TRAIN_SCRIPT="$PROJECT_DIR/src/train_quantized.py"

# 使用 torchrun 启动
torchrun \
    --nnodes=$NNODES \
    --nproc_per_node=$NPROC_PER_NODE \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    --rdzv_conf=timeout=600 \
    "$TRAIN_SCRIPT" \
    --model_name "$MODEL_NAME" \
    --micro_batch_size $MICRO_BATCH_SIZE \
    --global_batch_size $GLOBAL_BATCH_SIZE \
    --seq_length $SEQ_LENGTH \
    --train_steps $TRAIN_STEPS \
    --lr $LR \
    --use_int8

echo "=== 训练完成 ==="
