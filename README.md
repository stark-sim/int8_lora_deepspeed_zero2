# INT8 + LoRA + DeepSpeed ZeRO-2 高功率训练方案

## 方案特点

- **量化**: bitsandbytes INT8 (`load_in_8bit`)
- **微调**: LoRA (r=16, alpha=32)
- **并行**: DeepSpeed ZeRO-2 数据并行
- **功率**: ~240W/GPU (vs QLoRA+ZeRO-3 的 ~70W)
- **显存**: ~13.6 GB/GPU

## 核心原理

与 QLoRA + ZeRO-3 方案的关键差别：

| 对比项 | 本方案 (高功率) | QLoRA + ZeRO-3 (低功率) |
|--------|----------------|------------------------|
| 量化 | INT8 | 4bit NF4 |
| ZeRO Stage | **ZeRO-2** | ZeRO-3 |
| 模型加载 | `device_map={"": local_rank}` 固定 | DeepSpeed 管理 |
| Gradient Checkpointing | ✅ 启用 | ❌ 禁用 |
| 功率 | **~240W** | ~70W |

**高功率原因**: ZeRO-2 只分片优化器状态和梯度，模型参数完整保留在每个 GPU，无需频繁跨 GPU 同步参数。

## 文件结构

```
int8_lora_deepspeed/
├── src/
│   └── train_quantized.py      # 主训练脚本
├── scripts/
│   └── run_quantized_train.sh  # 启动脚本
├── pyproject.toml              # 依赖配置
├── .gitignore
└── README.md
```

## 快速开始

### 1. 创建虚拟环境并安装依赖

```bash
cd int8_lora_deepspeed

# 使用 uv (推荐)
uv venv
source .venv/bin/activate
uv pip install -e .

# 或使用 pip
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. 单节点训练 (2 GPU)

```bash
NNODES=1 NPROC_PER_NODE=2 NODE_RANK=0 ./scripts/run_quantized_train.sh
```

### 3. 多节点训练 (2 节点 x 2 GPU)

**节点 0 (主节点)**:
```bash
NNODES=2 NPROC_PER_NODE=2 NODE_RANK=0 \
MASTER_ADDR=<主节点IP> \
NCCL_SOCKET_IFNAME=<网络接口> \
./scripts/run_quantized_train.sh
```

**节点 1**:
```bash
NNODES=2 NPROC_PER_NODE=2 NODE_RANK=1 \
MASTER_ADDR=<主节点IP> \
NCCL_SOCKET_IFNAME=<网络接口> \
./scripts/run_quantized_train.sh
```

### 4. 自定义参数

```bash
# 使用不同模型
MODEL_NAME=Qwen/Qwen2.5-3B-Instruct ./scripts/run_quantized_train.sh

# 调整训练参数
MICRO_BATCH_SIZE=2 GLOBAL_BATCH_SIZE=32 TRAIN_STEPS=500 ./scripts/run_quantized_train.sh

# 使用代理下载模型
http_proxy=http://proxy:7890 https_proxy=http://proxy:7890 ./scripts/run_quantized_train.sh
```

## 目录说明

运行后会自动创建以下目录（已在 .gitignore 中忽略）：

- `.cache/` - HuggingFace 模型和数据集缓存
- `outputs/` - 训练输出
- `.venv/` - Python 虚拟环境

## 测试结果

- **模型**: Qwen/Qwen2.5-7B-Instruct
- **GPU**: 2 x RTX 4080 SUPER (16GB)
- **显存**: ~13.6 GB/GPU
- **功率**: ~240W/GPU
- **吞吐量**: ~2.3 samples/sec

## 注意事项

1. **显存要求**: INT8 量化比 4bit 占用更多显存，7B 模型需要 ~14GB/GPU
2. **NCCL 配置**: 多节点需要配置 `NCCL_SOCKET_IFNAME` 为正确的网络接口
3. **代理设置**: 如需下载模型，配置 `http_proxy` 和 `https_proxy` 环境变量
