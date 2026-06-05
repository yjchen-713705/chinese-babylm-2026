from __future__ import annotations

import argparse
import json
import unicodedata
from itertools import chain
from pathlib import Path

import jieba
from datasets import load_dataset
from transformers import BertTokenizerFast

from check_eval_overlap import collect_eval_strings, normalize, sentence_chunks
from common import ensure_dirs, load_config


def jieba_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    cursor = 0
    for word in jieba.cut(text, HMM=False):
        if not word:
            continue
        start = text.find(word, cursor)
        if start < 0:
            start = cursor
        end = start + len(word)
        spans.append((start, end))
        cursor = end
    return spans


def assign_word_ids(offsets: list[tuple[int, int]], spans: list[tuple[int, int]], start_id: int) -> list[int]:
    word_ids = []
    span_idx = 0
    for begin, end in offsets:
        if begin == end:
            word_ids.append(-1)
            continue
        while span_idx + 1 < len(spans) and spans[span_idx][1] <= begin:
            span_idx += 1
        if spans and spans[span_idx][0] <= begin < spans[span_idx][1]:
            word_ids.append(start_id + span_idx)
        else:
            word_ids.append(start_id + len(spans))
    return word_ids


def find_eval_overlaps(text: str, eval_set: set[str]) -> list[str]:
    matches: list[str] = []
    norm = normalize(text)
    if norm and norm in eval_set:
        matches.append(norm)
    for chunk in sentence_chunks(text):
        if chunk in eval_set and chunk not in matches:
            matches.append(chunk)
    return matches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--eval-dir", default="evaluation_data")
    parser.add_argument("--stats-out", default=None)
    parser.add_argument("--sample-limit", type=int, default=50)
    parser.add_argument("--parquet", default=None, help="override cfg.paths.parquet")
    parser.add_argument("--tokenized-dir", default=None, help="override cfg.paths.tokenized_dir")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.parquet:
        cfg["paths"]["parquet"] = args.parquet
    if args.tokenized_dir:
        cfg["paths"]["tokenized_dir"] = args.tokenized_dir
    ensure_dirs(cfg)

    block_size = int(cfg["dataset"]["block_size"])
    chunk_size = block_size - 2
    tokenizer = BertTokenizerFast.from_pretrained(cfg["paths"]["tokenizer_dir"])
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id

    eval_strings = collect_eval_strings(Path(args.eval_dir))
    eval_set = set(eval_strings)

    raw = load_dataset("parquet", data_files=cfg["paths"]["parquet"], split="train")
    removed_samples: list[dict[str, object]] = []
    removed_count = 0

    def keep_example(example, idx):
        nonlocal removed_count
        text = example.get("text", "")
        if not isinstance(text, str):
            return True
        matches = find_eval_overlaps(text, eval_set)
        if matches:
            removed_count += 1
            if len(removed_samples) < args.sample_limit:
                removed_samples.append(
                    {
                        "train_row": idx,
                        "matches": matches[:5],
                        "eval_sources": {
                            match: sorted(eval_strings.get(match, []))[:5] for match in matches[:5]
                        },
                    }
                )
            return False
        return True

    filtered = raw.filter(
        keep_example,
        with_indices=True,
        desc="Filtering rows with evaluation text overlap",
    )

    stats = {
        "parquet": cfg["paths"]["parquet"],
        "eval_dir": args.eval_dir,
        "eval_unique_text_strings": len(eval_strings),
        "original_rows": len(raw),
        "kept_rows": len(filtered),
        "removed_rows": removed_count,
        "removed_samples": removed_samples,
        "method": "Drop any raw training row whose NFKC-normalized full text or sentence-like chunk exactly matches visible evaluation_data text.",
    }
    if args.stats_out:
        stats_path = Path(args.stats_out)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    split = filtered.train_test_split(
        test_size=float(cfg["dataset"]["validation_fraction"]),
        seed=int(cfg["project"]["seed"]),
    )

    def tokenize(batch):
        input_ids = []
        word_ids = []
        offset = 0
        for raw_text in batch["text"]:
            text = unicodedata.normalize("NFKC", raw_text) if isinstance(raw_text, str) else ""
            if not text.strip():
                input_ids.append([])
                word_ids.append([])
                continue
            spans = jieba_spans(text)
            encoded = tokenizer(
                text,
                add_special_tokens=False,
                return_attention_mask=False,
                return_token_type_ids=False,
                return_offsets_mapping=True,
            )
            ids = encoded["input_ids"]
            wids = assign_word_ids(encoded["offset_mapping"], spans, offset)
            offset += max(1, len(spans) + 1)
            input_ids.append(ids)
            word_ids.append(wids)
        return {"input_ids": input_ids, "word_ids": word_ids}

    tokenized = split.map(
        tokenize,
        batched=True,
        batch_size=int(cfg["dataset"]["map_batch_size"]),
        num_proc=int(cfg["dataset"]["num_proc"]),
        remove_columns=raw.column_names,
        desc="Tokenizing filtered text with jieba word ids",
    )

    def group_texts(batch):
        concatenated_ids = list(chain.from_iterable(batch["input_ids"]))
        concatenated_words = list(chain.from_iterable(batch["word_ids"]))
        total_length = min(len(concatenated_ids), len(concatenated_words))
        total_length = (total_length // chunk_size) * chunk_size
        blocks = []
        word_blocks = []
        for i in range(0, total_length, chunk_size):
            blocks.append([cls_id] + concatenated_ids[i : i + chunk_size] + [sep_id])
            word_blocks.append([-1] + concatenated_words[i : i + chunk_size] + [-1])
        return {"input_ids": blocks, "word_ids": word_blocks}

    lm = tokenized.map(
        group_texts,
        batched=True,
        batch_size=int(cfg["dataset"]["map_batch_size"]),
        num_proc=int(cfg["dataset"]["num_proc"]),
        desc="Packing filtered WWM blocks",
    )
    lm.save_to_disk(cfg["paths"]["tokenized_dir"])
    print(f"Saved filtered WWM tokenized dataset to {cfg['paths']['tokenized_dir']}")
    print(lm)


if __name__ == "__main__":
    main()
