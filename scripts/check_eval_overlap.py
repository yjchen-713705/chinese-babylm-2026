from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from datasets import load_dataset


TEXT_KEYS = {
    "sentence",
    "sentence1",
    "sentence2",
    "sentence_good",
    "sentence_bad",
    "text",
    "query",
    "title",
    "keywords",
}

SPLIT_RE = re.compile(r"(?<=[。！？!?；;])\s*|\r?\n+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip()


def sentence_chunks(text: str) -> list[str]:
    norm = normalize(text)
    if not norm:
        return []
    parts = [p.strip() for p in SPLIT_RE.split(norm) if p and p.strip()]
    return parts if parts else [norm]


def add_text(value: Any, out: dict[str, set[str]], source: str) -> None:
    if isinstance(value, str):
        for chunk in sentence_chunks(value):
            if len(chunk) >= 3:
                out.setdefault(chunk, set()).add(source)
    elif isinstance(value, list):
        for item in value:
            add_text(item, out, source)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in TEXT_KEYS:
                add_text(item, out, source)


def collect_eval_strings(eval_dir: Path) -> dict[str, set[str]]:
    strings: dict[str, set[str]] = {}
    for path in eval_dir.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(eval_dir).as_posix()
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    add_text(obj, strings, rel)
        elif path.suffix == ".txt":
            text = path.read_text(encoding="utf-8", errors="replace")
            add_text(text, strings, rel)
    return strings


def scan_training(parquet: Path, eval_strings: dict[str, set[str]], sample_limit: int) -> dict[str, Any]:
    raw = load_dataset("parquet", data_files=str(parquet), split="train")
    eval_set = set(eval_strings)
    exact_matches: list[dict[str, Any]] = []
    chunk_matches: list[dict[str, Any]] = []
    train_rows = 0
    train_chunks = 0
    exact_match_total = 0
    chunk_match_total = 0

    for item in raw:
        train_rows += 1
        text = item.get("text", "")
        if not isinstance(text, str):
            continue
        norm = normalize(text)
        if norm in eval_set:
            exact_match_total += 1
            if len(exact_matches) < sample_limit:
                exact_matches.append(
                    {
                        "train_row": train_rows - 1,
                        "text": norm,
                        "eval_sources": sorted(eval_strings[norm])[:5],
                    }
                )
        for chunk in sentence_chunks(text):
            train_chunks += 1
            if chunk in eval_set:
                chunk_match_total += 1
                if len(chunk_matches) < sample_limit:
                    chunk_matches.append(
                        {
                            "train_row": train_rows - 1,
                            "text": chunk,
                            "eval_sources": sorted(eval_strings[chunk])[:5],
                        }
                    )

    return {
        "train_rows": train_rows,
        "train_sentence_like_chunks": train_chunks,
        "exact_train_text_matches_sampled": exact_matches,
        "sentence_chunk_matches_sampled": chunk_matches,
        "exact_train_text_match_total": exact_match_total,
        "sentence_chunk_match_total": chunk_match_total,
        "exact_train_text_match_sample_count": len(exact_matches),
        "sentence_chunk_match_sample_count": len(chunk_matches),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default="babylm-zho-100M.parquet")
    parser.add_argument("--eval-dir", default="evaluation_data")
    parser.add_argument("--out", default="runs/babydeberta_24m_experiment/reports/eval_overlap_check.json")
    parser.add_argument("--sample-limit", type=int, default=50)
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    parquet = Path(args.parquet)
    eval_strings = collect_eval_strings(eval_dir)
    result = {
        "parquet": str(parquet),
        "eval_dir": str(eval_dir),
        "eval_unique_text_strings": len(eval_strings),
        "method": "NFKC + whitespace normalization; exact checks against full training text and sentence-like chunks split on Chinese/ASCII sentence punctuation/newlines.",
    }
    result.update(scan_training(parquet, eval_strings, args.sample_limit))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
