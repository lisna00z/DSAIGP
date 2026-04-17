# 金融领域命名实体识别 (NER) 项目 - Qwen3.5-27B + LoRA

## 项目概述

本项目旨在**微调开源大语言模型 Qwen3.5-27B**，使用 **LoRA 技术**实现金融领域的命名实体识别任务。

### 任务定义

输入：金融文本（如新闻、财报、研报等）
输出：文本中包含的金融实体及其实体类型

### 实体类型

| 实体标签 | 含义 | 示例 |
|----------|------|------|
| ORG | 机构/公司 | 阿里巴巴、摩根士丹利 |
| MONEY | 货币金额 | 100万美元、5亿元 |
| PERCENT | 百分比 | 增长率 3.5%、同比下降 10% |
| DATE | 日期 | 2024年Q3、3月15日 |
| STOCK | 股票代码 | AAPL、600519 |
| PRODUCT | 金融产品 | 期权、期货、ETF |

---

## 技术方案

### 核心技术栈

| 组件 | 技术选型 | 说明 |
|------|----------|------|
| **预训练模型** | Qwen3.5-27B | 阿里最新模型，原生多模态，27B 参数 |
| **微调方式** | **LoRA (Low-Rank Adaptation)** | 高效微调，可训练参数少，显存占用低 |
| **训练框架** | PyTorch + Transformers + Accelerate | 官方推荐的训练方式，支持多卡分布式训练 |
| **评估指标** | Entity-level F1 | 严格评估，实体边界完全匹配才算正确 |

### 硬件需求

| 配置 | 最低要求 | 推荐配置 |
|------|----------|----------|
| GPU | 3× RTX 2080 Ti (22GB each) | **当前配置** |
| 总显存 | 66GB | **当前配置** |
| 内存 | 32GB RAM | 推荐配置 |
| 存储 | 50GB+ | 推荐配置 |

### 软件依赖

```
torch>=2.0.0
transformers>=4.40.0
accelerate>=0.30.0
peft>=0.11.0
datasets>=2.14.0
seqeval>=1.2.2
tqdm>=4.65.0
matplotlib>=3.7.0
seaborn>=0.12.0
numpy>=1.24.0
pandas>=2.0.0
bitsandbytes>=0.43.1
```

---

## 目录结构

```
DSAIGP/fine-tune/
├── README.md                    # 项目文档
├── requirements.txt             # 依赖列表
├── data/                        # 数据目录
│   ├── raw/                     # 原始数据（CoNLL 格式）
│   │   ├── train.conll          # 训练数据
│   │   ├── dev.conll            # 验证数据
│   │   └── test.conll           # 测试数据
│   └── processed/              # 处理后的数据
├── models/                      # 模型保存目录
│   └── qwen3.5-27b-lora-ner/  # 微调后的模型权重
│       ├── final_lora_model/       # LoRA 模型
│       ├── pytorch_model_ner_head.bin  # NER 分类头
│       └── training_config.json   # 训练配置
├── src/                         # 源代码
│   ├── __init__.py
│   ├── config.py               # 配置参数（Qwen3.5-27B + LoRA）
│   ├── data_loader.py          # 数据加载模块（CoNLL 格式）
│   ├── model.py                # 模型定义（Qwen3.5 + LoRA + NER 头）
│   ├── trainer.py              # 训练逻辑（多GPU DDP 支持）
│   ├── evaluator.py            # 评估逻辑（Entity-level F1）
│   ├── predict.py              # 推理脚本
│   └── utils.py                # 工具函数
├── logs/                        # 训练日志
│   └── training_logs/          # 每个实验的日志
├── scripts/                     # 脚本
│   ├── train.sh                # 训练启动脚本（多GPU）
│   └── evaluate.sh             # 评估脚本
└── docs/                        # 文档
    └── training_report.md      # 训练报告模板
```

---

## 数据集说明

### CoNLL 格式数据

- **格式**: CoNLL 格式，每行一个 token，实体标签在最后一列
- **数据文件**:
  - `data/raw/train.conll` - 训练集
  - `data/raw/dev.conll` - 验证集
  - `data/raw/test.conll` - 测试集
- **标签体系**: BIO 标注（B-XXX, I-XXX, O）

### 数据格式示例

```
金	O
融	O
机	O
构	O
马	B-ORG
克	I-ORG
·	O
亚	I-ORG
马	I-ORG
逊	I-ORG
```

其中：
- `B-XXX`: 实体开始 (Begin)
- `I-XXX`: 实体延续 (Inside)
- `O`: 非实体 (Outside)

### 预处理流程

1. **数据加载**: 读取 CoNLL 格式文件
2. **分词**: 使用 Qwen3.5 的 tokenizer
3. **标签对齐**: 将词级别标签映射到 token 级别（处理 BPE 分词）
4. **数据增强**: 可选 - 同行实体替换

---

## 模型架构

### Qwen3.5-27B 模型配置

```python
{
    "model_name": "Qwen/Qwen3.5-27B",
    "hidden_size": 15360,  # Qwen3.5-27B 的隐藏层大小
    "num_hidden_layers": 40,   # Qwen3.5-27B 的层数
    "num_attention_heads": 40,  # Qwen3.5-27B 的注意力头数
    "intermediate_size": 40960,
    "vocab_size": 152064,
}
```

### LoRA 配置

```python
{
    "r": 16,                    # LoRA 秩
    "lora_alpha": 32,           # LoRA alpha
    "lora_dropout": 0.05,       # Dropout
    "target_modules": [          # 目标模块
        "q_proj", "v_proj",        # 注意力投影
        "k_proj", "o_proj",
        "gate_proj", "up_proj",     # MLP 投影
        "down_proj",
    ],
    "bias": "none",              # 不训练 bias
}
```

### NER 头 (Classification Head)

```
Qwen3.5-27B Base Model → LoRA Adapters → NER Classification Head → Entity Labels
```

### 实体标签体系

| 标签 | ID | 说明 |
|------|-----|------|
| O | 0 | 非实体 |
| B-ORG | 1 | 机构开始 |
| I-ORG | 2 | 机构延续 |
| B-MONEY | 3 | 金额开始 |
| I-MONEY | 4 | 金额延续 |
| ... | ... | ... |

---

## 训练策略

### 超参数配置

| 参数 | 值 | 说明 |
|------|-----|------|
| learning_rate | 2e-4 | 学习率（LoRA 需要更低） |
| batch_size | 4 | 批次大小（每 GPU） |
| gradient_accumulation_steps | 8 | 梯度累积（有效批次 = 32） |
| epochs | 3 | 训练轮数 |
| max_length | 512 | 最大序列长度（金融文本较长） |
| warmup_ratio | 0.03 | 预热比例（3%） |
| weight_decay | 0.01 | 权重衰减 |

### 显存估算

```
Qwen3.5-27B + LoRA 训练显存占用：
├── 基础模型（冻结）: 54GB
├── LoRA 参数: ~200MB
├── LoRA 梯度: ~400MB
├── NER 分类头: ~10MB
├── 优化器状态: ~800MB
├── 激活值（batch_size=4, max_length=512）: ~8-10GB
└── 总计: ~63-65GB ✅ 适合 3×22GB 显存
```

### 训练配置

```python
training_args = {
    "output_dir": "./models/qwen3.5-27b-lora-ner",
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,
    "per_device_eval_batch_size": 8,
    "learning_rate": 2e-4,
    "warmup_ratio": 0.03,
    "weight_decay": 0.01,
    "logging_dir": "./logs/training_logs",
    "logging_steps": 10,
    "eval_strategy": "epoch",
    "save_strategy": "epoch",
    "load_best_model_at_end": True,
    "metric_for_best_model": "entity_f1",
    "greater_is_better": True,
    "save_total_limit": 3,
    "fp16": True,  # 使用 FP16 混合精度
}
```

---

## 评估方法

### Entity-level F1 分数

这是比 token-level 更严格的评估方式：

| 指标 | 计算方式 |
|------|----------|
| **Precision** | 预测正确的实体数 / 预测的实体总数 |
| **Recall** | 预测正确的实体数 / 真实的实体总数 |
| **F1** | 2 × (Precision × Recall) / (Precision + Recall) |

---

## 使用方法

### 1. 环境配置

```bash
# 创建虚拟环境
python -m venv venv
.\venv\Scripts\activate   # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据准备

将 CoNLL 格式数据放入 `data/raw/` 目录：
- `train.conll` - 训练数据
- `dev.conll` - 验证数据
- `test.conll` - 测试数据

### 3. 训练模型（多GPU）

```bash
# 使用 accelerate 进行多 GPU 训练
accelerate launch \
    --num_processes=3 \
    --mixed_precision=fp16 \
    python -m src.trainer \
    --train-file data/raw/train.conll \
    --val-file data/raw/dev.conll \
    --test-file data/raw/test.conll
```

**或使用启动脚本**：
```bash
bash scripts/train.sh
```

### 4. 评估模型

```bash
python -m src.evaluator \
    --model-path models/qwen3.5-27b-lora-ner/final_lora_model \
    --test-file data/raw/test.conll
```

**或使用启动脚本**：
```bash
bash scripts/evaluate.sh
```

### 5. 实体识别推理

```python
from src.predict import NERPredictor

predictor = NERPredictor("models/qwen3.5-27b-lora-ner/final_lora_model")

text = "阿里巴巴2024年Q3营收同比增长10%，达到2000亿元人民币。"
entities = predictor.predict(text)

print(entities)
# [
#     {"text": "阿里巴巴", "type": "ORG", "start": 0, "end": 4},
#     {"text": "2024年Q3", "type": "DATE", "start": 5, "end": 12},
#     {"text": "10%", "type": "PERCENT", "start": 20, "end": 23},
#     {"text": "2000亿元人民币", "type": "MONEY", "start": 30, "end": 41},
# ]
```

---

## 预期结果

| 指标 | 预期范围 |
|------|----------|
| Entity-level F1 | 0.80 - 0.92 |
| 训练时间 (1 epoch) | 1-2 小时（3 GPU，LoRA） |
| GPU 显存占用 | 58-65GB |

---

## 项目交付物

1. ✅ **完整的 Python 项目代码**（src/, scripts/, requirements.txt）
2. ⏳ **训练好的模型权重**（LoRA 模型 + NER 头）
3. ⏳ **训练日志**（Loss 曲线、F1 变化曲线）
4. ✅ **README 文档**（本文件）
5. ✅ **可运行的脚本**（训练、评估、推理）

---

## 注意事项

1. **LoRA 优势**：显存占用低（~63GB vs 全参数微调的 100GB+），训练速度快
2. **显存不足**：如果显存不足，可以减小 batch_size（从 4 降到 2）
3. **过拟合**：如果验证 F1 下降而训练 Loss 还在下降，启用 EarlyStopping
4. **标签对齐**：Qwen3.5 使用 BPE 分词，需要处理 token 与 label 的对齐问题（已实现）
5. **中文分词**：代码已处理中文无空格分隔的 tokenization
6. **多 GPU 训练**：使用 `accelerate` 框架，自动支持 3 卡并行训练

---

## 参考资料

- [Qwen3.5 官方 GitHub](https://github.com/QwenLM/Qwen3.5)
- [Qwen3.5 模型卡片（Hugging Face）](https://huggingface.co/Qwen)
- [Transformers 文档](https://huggingface.co/docs/transformers)
- [PEFT 文档](https://huggingface.co/docs/peft)
- [Accelerate 文档](https://huggingface.co/docs/accelerate)
- [FinNER 数据集](https://github.com/Finnish-NER/Finnish-NER)
- [NLP 中的 NER 任务最佳实践](https://www.kaggle.com/learn/named-entity-recognition)

---

**更新日志**：
- 2026-04-04: 从 Qwen2-1.5B 升级到 Qwen3.5-27B + LoRA 微调
- 2026-04-04: 添加多 GPU 训练支持（Accelerate）
- 2026-04-04: 完整项目结构实现
