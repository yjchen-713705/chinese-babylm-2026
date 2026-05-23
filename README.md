# 环境配置

## 1. 创建 Conda 环境

```bash
conda create -n babylm python=3.10 -y
conda activate babylm
```

## 2. 安装 PyTorch (CUDA 12.1)

```bash
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121
```

## 3. 安装 NLP 依赖

```bash
# babylm/requirements.txt
pip install -r requirements.txt
```

## 4. 验证 CUDA

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## 5. 可选工具

```bash
sudo apt install tmux htop nvtop
```

用途：

* 长时间训练任务的管理
* GPU 监控
* 远程服务器工作流

---

# 汉字赛道评测

## 1. 安装评测依赖

```bash
pip install -r external/chinese-babylm-eval-pipeline/requirements.txt
```

## 2. 下载评测数据

```bash
cd external/chinese-babylm-eval-pipeline
python pipeline.py download --eval_dir evaluation_data
```

下载后两个汉字数据集（`hanzi_structure`、`hanzi_pinyin`）存放在 `evaluation_data/full_eval/` 下。

## 3. 运行评测

### 汉字结构 (hanzi_structure)

```bash
python -m evaluation_pipeline.sentence_zero_shot.run \
  --model_path_or_name <your_model_path> \
  --backend causal \
  --task hanzi_structure \
  --data_path evaluation_data/full_eval/hanzi_structure \
  --save_predictions
```

### 汉字拼音 (hanzi_pinyin)

```bash
python -m evaluation_pipeline.sentence_zero_shot.run \
  --model_path_or_name <your_model_path> \
  --backend causal \
  --task hanzi_pinyin \
  --data_path evaluation_data/full_eval/hanzi_pinyin \
  --save_predictions
```

### 同时运行两个任务

使用 `pipeline.py` 配合配置文件：

```bash
python pipeline.py eval --config configs/config.yaml
```

或使用 shell 脚本：

```bash
bash eval_zero_shot.sh <your_model_path> causal
```

结果写入 `results/<model_name>/main/zero_shot/causal/<task>/`。

### 后端选项

`causal`、`mlm`、`mntp`、`enc_dec_mask`、`enc_dec_prefix`
