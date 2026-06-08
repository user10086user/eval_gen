# eval_gen — Qwen3-8B 多轮对话评估实验

基于四象限（情感共情 × 问题解决）框架，对比 **Qwen3-8B 基座模型** 与 **LoRA 微调模型** 在多轮对话场景下的表现。

## 文件说明

| 文件 | 系统提示 | 模型 |
|------|---------|------|
| `test_qwen_baseline_small.py` | 简单英文提示（v1） | 基座 Qwen3-8B |
| `test_qwen_baseline2_small.py` | 四象限简要说明 | 基座 Qwen3-8B |
| `test_qwen_sft_small.py` | 完整象限定制 | 基座 Qwen3-8B + LoRA SFT |

## 数据集

`eval_final_small.json` — 包含约 15,000 条多轮对话评估记录，按以下四象限分类：

| 象限 | 情感需求 | 问题解决需求 | 样本数 |
|------|---------|------------|--------|
| Q1 | 高 | 高 | ~2,859 |
| Q2 | 高 | 低 | ~4,046 |
| Q3 | 低 | 高 | ~4,197 |
| Q4 | 低 | 低 | ~4,289 |

## 目录结构要求

模型目录需要与 `eval_gen/` 放在同一父目录下：

```
your_project/
├── eval_gen/          # 本仓库
│   ├── eval_final_small.json
│   ├── test_qwen_baseline_small.py
│   ├── test_qwen_baseline2_small.py
│   └── test_qwen_sft_small.py
├── qwen_3_8b/         # 基座模型（Qwen3-8B）
└── qwen3_8b_lora2/    # LoRA 适配器权重
```

## 使用方法

```bash
# 基线测试 v1（简单提示）
python test_qwen_baseline_small.py --model_path ../qwen_3_8b

# 基线测试 v2（四象限提示）
python test_qwen_baseline2_small.py --model_path ../qwen_3_8b

# SFT LoRA 测试（完整象限定制）
python test_qwen_sft_small.py --base_model_path ../qwen_3_8b --lora_model_path ../qwen3_8b_lora2
```

支持断点续跑：
```bash
python test_qwen_baseline_small.py --resume results_previous.json
```

## 实验目的

对比三种配置在约 15,000 条多轮对话上的情感共情和问题解决能力：

1. **Baseline**：基座模型 + 极简提示（仅要求英文对话）
2. **Baseline2**：基座模型 + 四象限标签注入
3. **SFT**：LoRA 微调模型 + 完整四象限行为规范
