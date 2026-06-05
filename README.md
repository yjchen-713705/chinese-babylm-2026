# BabyDeBERTa-24M (hanzi-aug v8s) — ChineseBabyLM 2026 submission

A small from-scratch **DeBERTa-v2 masked language model (~26M params)** for the
ChineseBabyLM 2026 all-track challenge. Trained only on the official
`chinese-babylm-org/babylm-zho-100M` corpus (≤102M tokens), with synthesized
**HANZI auxiliary data** (pinyin homophone + character-structure facts) up-weighted
at training time via weighted sampling.

## Final scores (full eval pipeline, step-030000)

| Track | Task | Score |
|---|---|---|
| HANZI | hanzi_pinyin | 98.30 |
| | hanzi_structure | 83.70 |
| NLU | zhoblimp | 75.67 |
| | afqmc / ocnli / tnews / cluewsc2020 | 69.14 / 67.93 / 54.08 / 64.14 |
| Cog | word_fmri / fmri | 55.86 / 8.57 |

Aggregates: **HANZI 91.0 · NLU 66.2 · Cog 32.2 → Overall ≈ 63.1**
(structure peaks 84.55 @ step-10000.)

## What's here

```
model/        final weights (step-030000): HF DeBERTa-v2 MLM + tokenizer (loadable directly)
tokenizer/    12k WordPiece tokenizer (NFKC; force-covers structure components)
data/         babylm-zho-natural.parquet  (official corpus, subtitles trimmed to fit budget)
              babylm-zho-aux-v8s.parquet  (HANZI aux: 50k pinyin homophone + ~97k structure facts)
              structure_facts_strict.txt  (unique structure facts, both directions)
scripts/      training + data-build pipeline
configs/      babydeberta_24m_hanzi_aug_v8s.yaml (train) + eval config
```

## Method (key ideas)

1. **12k WordPiece tokenizer**, NFKC, force-includes structure-component chars
   (built only from training data + general hanzi dictionaries — **not** the eval set).
2. **HANZI aux** synthesized from general sources:
   - pinyin homophones from `char↔pinyin` alignment,
   - character structure (whole↔component, both directions) from
     makemeahanzi + cjkvi-ids + structure_sents.
3. **Weighted sampling** (`aux_fraction=0.4`): aux is ~1.5% of the corpus but
   contributes ~40% of training batches — keeps NLU strong while teaching HANZI.
4. **Anti-leakage**: corpus selection never uses the eval set; exact eval test
   sentences are removed; pinyin eval pairs excluded.

## Load the model

```python
from transformers import AutoModelForMaskedLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("model")
model = AutoModelForMaskedLM.from_pretrained("model")
```
