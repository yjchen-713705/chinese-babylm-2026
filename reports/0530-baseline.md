# Baseline 实验报告：拼音增强模型评测分析

## 一、实验概览

本报告总结了两个 baseline 模型在汉字拼音评测任务上的实验结果及问题分析：

| 模型名称 | 训练策略 | 训练轮数 | batch_size |
|----------|----------|----------|------------|
| `0527_curriculum_bs8_ep1` | Curriculum Learning | 1 | 8 |
| `0530_discriminativePinyin_bs8_ep1` | Discriminative Pinyin | 1 | 8 |

---

## 二、评测结果

### 2.1 汉字拼音任务 (hanzi_pinyin)

| 模型 | 准确率 | TP | FP | FN | TN |
|------|--------|----|----|----|----|
| `0527_curriculum_bs8_ep1` | 40.80% | 408 | 592 | 0 | 0 |
| `0530_discriminativePinyin_bs8_ep1` | 41.20% | ~412 | ~588 | 0 | 0 |

### 2.2 汉字结构任务 (hanzi_structure)

| 模型 | 准确率 |
|------|--------|
| `0530_discriminativePinyin_bs8_ep1` | 59.50% |

---

## 三、关键发现

### 3.1 问题一：模型严重偏向预测"相同"

**现象**：两个模型的所有 1000 个预测样本**全部输出"完全相同"**，从未预测"不同"。

```python
# 预测分布统计
预测结果全部为'完全相同': True
FN = 0 (模型从未预测不同)
TN = 0 (模型从未预测不同)
```

**影响**：准确率停留在 ~40%（接近随机水平），无法区分同音对和干扰对。

### 3.2 问题二：TLM 任务存在严重的数据泄漏

**根本原因**：在 `dataset.py` 中，当 token 被 MLM mask 时，对应的拼音特征（initial/final/tone）**没有被 mask**：

```python
# 当前实现（有问题）
input_ids_masked[i] = tok.mask_id  # token被mask
# 但拼音特征仍然完整保留！
initial_ids[i] = b  # 未被mask
final_ids[i] = ang  # 未被mask  
tone_ids[i] = 1     # 未被mask
```

**后果**：
- TLM 任务变成"作弊任务"，模型直接读取输入中的拼音特征即可预测
- TLM loss 轻松降到 0，但没有推动 MLM 学习任何拼音知识

### 3.3 问题三：MLM 未学会拼音信息

通过验证实验发现，MLM 在预测 `[MASK]` 位置时：

```python
# 测试句子："帮"和"[MASK]"的声母、韵母和声调完全相同。
# 同音字列表：['傍', '梆', '棒', '榜', '绑', '膀', '蚌', '谤', '邦', ...]
# MLM Top-20 预测：
#   1. [UNK] (1.0000)
#   2. ， (0.0000)
#   ...
# 同音字命中数: 0/23 ❌
```

**结论**：拼音信息完全没有进入 MLM 的预测空间。

---

## 四、问题根源分析

```
┌─────────────────────────────────────────────────────────────┐
│                    模型架构                                  │
├─────────────────────────────────────────────────────────────┤
│  输入层                                                      │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                   │
│  │  token   │  │ initial  │  │ final    │  │ tone     │     │
│  │  [MASK]  │  │    b     │  │   ang    │  │    1     │     │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬──────┘     │
├───────┼──────────────┼────────────┼──────────────┼───────────┤
│  Embedding层 (问题所在!)                                      │
│       │              │            │              │            │
│       ▼              ▼            ▼              ▼            │
│  ┌─────────────────────────────────────────────────────┐     │
│  │  x = char_emb + pinyin_emb  ← 拼音直接混入!        │     │
│  └─────────────────────────────────────────────────────┘     │
├───────────────────────────────────────────────────────────────┤
│  Transformer Encoder                                         │
│  └───────────────────────────────────────────────────────────┘
├───────────────────────────────────────────────────────────────┤
│  输出层                                                       │
│  ┌──────────┐              ┌──────────┐                      │
│  │  MLM     │              │  TLM     │                      │
│  │ (学不到) │              │ (作弊成功)│                      │
│  └──────────┘              └──────────┘                      │
└─────────────────────────────────────────────────────────────┘
```

---

## 五、修复方案

### 5.1 方案一：修复 Dataset 的 Mask 逻辑（推荐）

修改 `babylm/data/dataset.py`，在 mask token 时同时 mask 拼音特征：

```python
for i in range(1, L - 1):
    if random.random() < self.mlm_prob:
        mlm_labels[i] = input_ids[i]
        input_ids_masked[i] = tok.mask_id
        
        # ✅ 同时 mask 拼音特征
        initial_ids[i] = 0
        final_ids[i] = 0
        tone_ids[i] = 0
```

**预期效果**：强制模型通过上下文学习字符→拼音的映射关系。

### 5.2 方案二：修改评测策略

如果不重新训练，可以修改评测方式：

```python
# 不依赖 MLM 生成完整句子
# 1. 用 TLM 头分别预测两个字符的拼音
pinyin_A = model.predict_pinyin(char_A)
pinyin_B = model.predict_pinyin(char_B)
# 2. 比较拼音是否相同
if pinyin_A == pinyin_B:
    pred = "相同"
else:
    pred = "不同"
```

### 5.3 方案三：重新设计训练任务

添加对比学习任务，直接训练"判断两个字是否同音"的能力。

---

## 六、下一步计划

| 优先级 | 任务 | 说明 |
|--------|------|------|
| **P0** | 修复 Dataset 的 Mask 逻辑 | 解决 TLM 泄漏问题 |
| **P1** | 重新训练模型 | 使用修复后的数据集 |
| **P2** | 验证 MLM 拼音学习效果 | 再次运行 verify_mlm_pinyin.py |
| **P3** | 重新评测 | 在 hanzi_pinyin 任务上验证效果 |

---

## 七、结论

当前 baseline 模型存在**根本性缺陷**：TLM 任务因拼音特征泄漏而变得过于简单，导致模型没有动力学习字符与拼音之间的映射关系。这直接导致：

1. MLM 无法利用拼音信息进行预测
2. 评测任务（判断同音）无法得到正确结果
3. 准确率停留在随机水平

**核心修复**：必须在 mask token 时同时 mask 对应的拼音特征，强制模型通过上下文学习拼音知识。

---

## 八、修复记录

### 8.1 修复内容

| 修复日期 | 修复文件 | 修复内容 |
|----------|----------|----------|
| 2026-06-01 | `babylm/data/dataset.py` | 在 mask token 时同时 mask 对应的拼音特征（initial_ids、final_ids、tone_ids） |

### 8.2 修复代码对比

**修复前（第 56-65 行）：**
```python
input_ids_masked = input_ids[:]
mlm_labels = [-100] * L
for i in range(1, L - 1):
    if random.random() < self.mlm_prob:
        mlm_labels[i] = input_ids[i]
        r = random.random()
        if r < 0.8:
            input_ids_masked[i] = tok.mask_id
        elif r < 0.9:
            input_ids_masked[i] = random.randint(5, tok.vocab_size - 1)
```

**修复后（第 56-69 行）：**
```python
input_ids_masked = input_ids[:]
mlm_labels = [-100] * L
for i in range(1, L - 1):
    if random.random() < self.mlm_prob:
        mlm_labels[i] = input_ids[i]
        r = random.random()
        if r < 0.8:
            input_ids_masked[i] = tok.mask_id
        elif r < 0.9:
            input_ids_masked[i] = random.randint(5, tok.vocab_size - 1)
        
        initial_ids[i] = 0
        final_ids[i] = 0
        tone_ids[i] = 0
```

### 8.3 修复效果预期

| 指标 | 修复前 | 修复后预期 |
|------|--------|-----------|
| TLM 任务难度 | 简单（直接读取输入） | 困难（需从上下文推断） |
| MLM 拼音学习 | 无动力 | 有动力学习字符→拼音映射 |
| hanzi_pinyin 准确率 | ~40%（随机水平） | > 60%（超越随机） |

### 8.4 后续验证步骤

1. **重新训练模型**：使用修复后的数据集训练新模型
2. **验证 MLM 拼音学习**：运行 `scripts/verify_mlm_pinyin.py` 检查同音字预测能力
3. **重新评测**：在 hanzi_pinyin 和 hanzi_structure 任务上验证效果