#!/usr/bin/env python3
"""
INT8 + LoRA + DeepSpeed ZeRO-2 高功率训练脚本

特点:
- 量化: bitsandbytes INT8
- 微调: LoRA (r=16, alpha=32)
- 并行: DeepSpeed ZeRO-2 数据并行
- 功率: ~240W/GPU
"""

import argparse
import os
import time
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from datasets import load_dataset
import deepspeed
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


def parse_args():
    parser = argparse.ArgumentParser(description="INT8 + LoRA + DeepSpeed ZeRO-2 Training")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--global_batch_size", type=int, default=16)
    parser.add_argument("--seq_length", type=int, default=512)
    parser.add_argument("--train_steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--use_int8", action="store_true")
    parser.add_argument("--use_int4", action="store_true")
    parser.add_argument("--local_rank", type=int, default=-1)
    return parser.parse_args()


def setup_distributed():
    """初始化分布式环境"""
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    
    return {
        "world_size": dist.get_world_size(),
        "rank": dist.get_rank(),
        "local_rank": local_rank,
    }


def get_quantization_config(args):
    """获取量化配置"""
    if args.use_int4:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    elif args.use_int8:
        return BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_threshold=6.0,
        )
    return None


def create_dataset(tokenizer, seq_length, rank, world_size):
    """创建训练数据集"""
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=seq_length,
            padding="max_length",
            return_tensors="pt",
        )
    
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
    )
    tokenized_dataset.set_format(type="torch")
    
    sampler = DistributedSampler(
        tokenized_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
    )
    
    return tokenized_dataset, sampler


def main():
    args = parse_args()
    
    # 初始化分布式
    dist_info = setup_distributed()
    rank = dist_info["rank"]
    local_rank = dist_info["local_rank"]
    world_size = dist_info["world_size"]
    
    if rank == 0:
        print("=" * 50)
        print("INT8 + LoRA + DeepSpeed ZeRO-2 Training")
        print("=" * 50)
        print(f"Model: {args.model_name}")
        print(f"World size: {world_size}")
        print(f"Quantization: INT8={args.use_int8}, INT4={args.use_int4}")
        print(f"Batch: micro={args.micro_batch_size}, global={args.global_batch_size}")
        print(f"Seq length: {args.seq_length}")
        print(f"Output dir: {args.output_dir}")
        print("=" * 50)
    
    # 创建输出目录
    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载 tokenizer
    if rank == 0:
        print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 量化配置
    quant_config = get_quantization_config(args)
    
    # 加载量化模型
    if rank == 0:
        quant_type = 'INT8' if args.use_int8 else 'INT4' if args.use_int4 else 'BF16'
        print(f"Loading model with {quant_type}...")
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=quant_config,
        device_map={"": local_rank},
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    
    # 为量化模型准备 LoRA 训练
    if quant_config is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
    
    # 配置 LoRA
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    
    if rank == 0:
        model.print_trainable_parameters()
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params / 1e9:.2f}B")
        print(f"Trainable parameters: {trainable_params / 1e6:.2f}M")
    
    # 创建数据集
    if rank == 0:
        print("Creating dataset...")
    dataset, sampler = create_dataset(tokenizer, args.seq_length, rank, world_size)
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.micro_batch_size,
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
    )
    
    # DeepSpeed 配置 - ZeRO-2
    ds_config = {
        "train_micro_batch_size_per_gpu": args.micro_batch_size,
        "gradient_accumulation_steps": max(1, args.global_batch_size // (args.micro_batch_size * world_size)),
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": args.lr,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": 0.01,
            }
        },
        "scheduler": {
            "type": "WarmupLR",
            "params": {
                "warmup_min_lr": 0,
                "warmup_max_lr": args.lr,
                "warmup_num_steps": 100,
            }
        },
        "bf16": {
            "enabled": True,
        },
        "zero_optimization": {
            "stage": 2,
            "offload_optimizer": {"device": "none"},
            "contiguous_gradients": True,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 5e7,
            "allgather_bucket_size": 5e7,
        },
        "gradient_clipping": 1.0,
        "steps_per_print": 10,
        "wall_clock_breakdown": False,
    }
    
    # 禁用 DeepSpeed 的设备移动 (量化模型已固定在 GPU)
    def make_noop_method(m):
        def noop(*args, **kwargs):
            return m
        return noop
    
    model.to = make_noop_method(model)
    model.half = make_noop_method(model)
    model.bfloat16 = make_noop_method(model)
    model.float = make_noop_method(model)
    
    # DeepSpeed 初始化
    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        config=ds_config,
    )
    
    # 训练循环
    if rank == 0:
        print("Starting training...")
    
    model_engine.train()
    global_step = 0
    total_loss = 0.0
    start_time = time.time()
    
    for epoch in range(100):
        sampler.set_epoch(epoch)
        
        for batch in dataloader:
            if global_step >= args.train_steps:
                break
            
            input_ids = batch["input_ids"].to(local_rank)
            attention_mask = batch["attention_mask"].to(local_rank)
            
            outputs = model_engine(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
            )
            loss = outputs.loss
            
            model_engine.backward(loss)
            model_engine.step()
            
            total_loss += loss.item()
            global_step += 1
            
            if global_step % 10 == 0 and rank == 0:
                elapsed = time.time() - start_time
                avg_loss = total_loss / global_step
                samples_per_sec = (global_step * args.micro_batch_size * world_size) / elapsed
                iter_time = elapsed / global_step
                
                print(f"Step {global_step}/{args.train_steps} | "
                      f"Loss: {avg_loss:.4f} | "
                      f"Time/iter: {iter_time:.3f}s | "
                      f"Samples/sec: {samples_per_sec:.2f}")
        
        if global_step >= args.train_steps:
            break
    
    # 训练完成
    if rank == 0:
        total_time = time.time() - start_time
        print("=" * 50)
        print("Training completed!")
        print(f"Total steps: {global_step}")
        print(f"Total time: {total_time:.2f}s")
        print(f"Average loss: {total_loss / global_step:.4f}")
        print("=" * 50)
    
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
