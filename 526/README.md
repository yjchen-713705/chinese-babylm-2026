# Chinese BabyLM 2026

Submission for the [Chinese BabyLM Challenge](https://chinese-babylm.github.io/) (NLPCC 2026).

## Model

We train a BERT-style masked language model (encoder-only, MLM objective) augmented with character-level phonological and structural embeddings.

### Augmented Embedding

Standard BERT uses character embeddings + positional embeddings. We add six additional embedding tables that inject pinyin and component information directly at the input layer:

| Embedding | Dim | Content |
|-----------|-----|---------|
| `initial_emb` | 64 | Pinyin initial (声母, e.g. q/sh/zh) |
| `final_emb` | 64 | Pinyin final (韵母, e.g. ing/an/ong) |
| `tone_emb` | 64 | Tone (声调, 1/2/3/4/neutral) |
| `radical_emb` | 32 | Semantic component (形旁) |
| `phonetic_emb` | 32 | Phonetic component (声旁) |
| `struct_emb` | 32 | Character structure type (左右/上下/etc.) |

Pinyin embeddings (192-dim) and structural embeddings (96-dim) are each projected to hidden size via linear layers and added to the character embedding.

## Training Data

Trained on the [Chinese BabyLM 100M dataset](https://huggingface.co/datasets/chinese-babylm-org/babylm-zho-100M) with additional pinyin-augmented and structure-augmented corpora built from the same source.
Evaluation datasets (hanzi-pinyin.csv, hanzi-structure.csv) are included in 526/data/ and follow the Chinese BabyLM evaluation format.

## Evaluation Results

Evaluated on the Chinese BabyLM evaluation pipeline (zero-shot sentence tasks, MLM backend):

| Task | Accuracy |
|------|----------|
| hanzi_structure | 60.20 |
| hanzi_pinyin | 36.70 |

### hanzi_structure breakdown

| Field | Accuracy |
|-------|----------|
| sx (形声) | 59.03 |
| szx (声旁形旁) | 62.04 |
| zy (字义) | 54.00 |
| pin (拼音) | 88.89 |
| zzy (组字义) | 69.70 |
| bw (部位) | 62.77 |
| xq (形旁) | 66.67 |

## Repository Structure

```
526/
├── src/
│   ├── train.py                   # Training script
│   ├── build_corpus.py            # Corpus preparation
│   ├── gen_structure_corpus.py    # Structure-augmented corpus generation
│   ├── ids_parser.py              # Character component (IDS) parser
│   └── export_hf.py              # Convert checkpoint to HuggingFace format
├── data/
│   ├── char_info.json             # Pinyin and component lookup table
│   ├── ids.txt                    # IDS data
│   ├── hanzi-pinyin.csv           # Evaluation dataset: hanzi_pinyin task
│   └── hanzi-structure.csv        # Evaluation dataset: hanzi_structure task
├── hf_model/
│   ├── modeling_babybertmlm.py    # Model definition (HuggingFace compatible)
│   ├── config.json
│   ├── tokenizer.json
│   └── tokenizer_config.json
└── run_eval.sh                    # Evaluation script
environment.yml                    # Conda environment
requirements.txt                   # pip dependencies
```

## Setup

### 1. Create Conda environment

```bash
conda env create -f environment.yml
conda activate babylm
```

### 2. Install PyTorch (CUDA 12.1)

```bash
pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify CUDA

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Evaluation

```bash
cd 526
python -m evaluation_pipeline.sentence_zero_shot.run \
    --model_path_or_name hf_model/ \
    --backend mlm \
    --task hanzi_structure \
    --data_path data/hanzi-structure.csv \
    --save_predictions

python -m evaluation_pipeline.sentence_zero_shot.run \
    --model_path_or_name hf_model/ \
    --backend mlm \
    --task hanzi_pinyin \
    --data_path data/hanzi-pinyin.csv \
    --save_predictions
```

## Authors

- laura.cai
