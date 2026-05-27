#!/bin/bash
set -e

MODEL_PATH="/home/ubuntu/quan/BabyLM/526/hf_model"
EVAL_DIR="/home/ubuntu/quan/BabyLM/chinese-babylm-eval-pipeline"

cd $EVAL_DIR

# 注册自定义模型
python - << 'PYEOF'
import sys
sys.path.insert(0, "/home/ubuntu/quan/BabyLM/526/hf_model")
from modeling_babybertmlm import BabyBERTForMaskedLM, BabyBERTHFConfig
from transformers import AutoConfig, AutoModelForMaskedLM
AutoConfig.register("babybertmlm", BabyBERTHFConfig)
AutoModelForMaskedLM.register(BabyBERTHFConfig, BabyBERTForMaskedLM)
model = AutoModelForMaskedLM.from_pretrained("/home/ubuntu/quan/BabyLM/526/hf_model")
print("OK:", sum(p.numel() for p in model.parameters()), "params")
PYEOF

echo "评测 hanzi_structure..."
bash eval_zero_shot.sh $MODEL_PATH mlm
