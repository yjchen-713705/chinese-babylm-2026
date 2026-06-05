from __future__ import annotations

import argparse
import unicodedata
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import BertWordPieceTokenizer, normalizers

from common import ensure_dirs, load_config


COMMON_ASCII = (
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    " \t\n"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)
COMMON_CJK_PUNCT = "，。！？；：「」『』（）《》〈〉、…—“”‘’·￥"


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def iter_texts(parquet_path: str, batch_size: int):
    parquet = pq.ParquetFile(parquet_path)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=["text"]):
        for text in batch.column(0).to_pylist():
            if isinstance(text, str) and text.strip():
                yield normalize(text)


def load_force_chars(paths: list[str]) -> set[str]:
    """Every non-space character appearing in these files is guaranteed in the vocab.

    Used to force-include rare hanzi components (e.g. from structure_sents.txt) so the
    hanzi_structure task has zero OOV. Only TRAINING-side files are read here — never
    evaluation_data — so this stays leakage-clean.
    """
    forced: set[str] = set()
    for p in paths:
        fp = Path(p)
        if not fp.exists():
            print(f"  [force_char_files] WARNING: {p} not found, skipping")
            continue
        with fp.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                for ch in normalize(line):
                    if not ch.isspace():
                        forced.add(ch)
    return forced


def collect_alphabet(
    parquet_path: str,
    batch_size: int,
    max_chars: int,
    min_frequency: int,
    force_chars: set[str] | None = None,
) -> list[str]:
    counts: Counter[str] = Counter()
    for text in iter_texts(parquet_path, batch_size):
        counts.update(text)

    # Guaranteed chars are ALWAYS included and never dropped by max_chars.
    guaranteed: list[str] = []
    seen: set[str] = set()
    for ch in list(COMMON_ASCII + COMMON_CJK_PUNCT) + sorted(force_chars or set()):
        if ch.isspace() or ch in seen:
            continue
        seen.add(ch)
        guaranteed.append(ch)

    alphabet = list(guaranteed)
    # Fill remaining budget with most-frequent corpus chars.
    for ch, n in counts.most_common():
        if len(alphabet) >= max(max_chars, len(guaranteed)):
            break
        if n < min_frequency or ch.isspace() or ch in seen:
            continue
        seen.add(ch)
        alphabet.append(ch)
    return alphabet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    tok_cfg = cfg["tokenizer"]

    force_chars = load_force_chars(tok_cfg.get("force_char_files", []))
    print(f"force_chars from {tok_cfg.get('force_char_files', [])}: {len(force_chars)} chars")
    alphabet = collect_alphabet(
        cfg["paths"]["parquet"],
        int(tok_cfg["batch_size"]),
        int(tok_cfg.get("initial_alphabet_size", 6000)),
        int(tok_cfg["min_frequency"]),
        force_chars,
    )

    tokenizer = BertWordPieceTokenizer(
        clean_text=True,
        handle_chinese_chars=True,
        strip_accents=False,
        lowercase=False,
    )
    tokenizer.normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.BertNormalizer(
                clean_text=True,
                handle_chinese_chars=True,
                strip_accents=False,
                lowercase=False,
            ),
        ]
    )
    tokenizer.train_from_iterator(
        iter_texts(cfg["paths"]["parquet"], int(tok_cfg["batch_size"])),
        vocab_size=int(tok_cfg["vocab_size"]),
        min_frequency=int(tok_cfg["min_frequency"]),
        limit_alphabet=int(tok_cfg.get("limit_alphabet", len(alphabet))),
        initial_alphabet=alphabet,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
        wordpieces_prefix="##",
        show_progress=True,
    )

    out_dir = Path(cfg["paths"]["tokenizer_dir"])
    tokenizer.save_model(str(out_dir))
    tokenizer.save(str(out_dir / "tokenizer.json"))
    print(f"Saved compact WordPiece tokenizer to {out_dir}")
    print(f"initial_alphabet={len(alphabet)} vocab={tokenizer.get_vocab_size()}")


if __name__ == "__main__":
    main()
