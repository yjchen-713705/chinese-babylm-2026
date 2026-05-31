import os
import re
from pathlib import Path
from typing import Optional

from babylm.utils.text import is_cjk
from babylm.constants import PUNCT

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def annotate(text: str):
    from pypinyin import lazy_pinyin, Style

    chars = [c for c in text if is_cjk(c) or c in set(PUNCT)]
    if sum(1 for c in chars if is_cjk(c)) < 2:
        return None

    joined = ''.join(chars)
    tone3 = lazy_pinyin(joined, style=Style.TONE3, errors='default')
    initial = lazy_pinyin(joined, style=Style.INITIALS, errors='default')
    final = lazy_pinyin(joined, style=Style.FINALS, errors='default')

    if not (len(tone3) == len(initial) == len(final) == len(chars)):
        tone3 = [lazy_pinyin(c, style=Style.TONE3, errors='default')[0] for c in chars]
        initial = [lazy_pinyin(c, style=Style.INITIALS, errors='default')[0] for c in chars]
        final = [lazy_pinyin(c, style=Style.FINALS, errors='default')[0] for c in chars]

    tones = [p[-1] if p and p[-1].isdigit() else '0' for p in tone3]

    for i, c in enumerate(chars):
        if not is_cjk(c):
            tone3[i] = c
            initial[i] = '_'
            final[i] = '_'
            tones[i] = '_'

    return chars, tone3, initial, final, tones


def split_sentences(text: str, max_len: int = 128):
    segs = re.split(r'(?<=[。！？\n])', text)
    out = []
    for s in segs:
        s = s.strip()
        if not s:
            continue
        if len(s) > max_len:
            for i in range(0, len(s), max_len):
                chunk = s[i:i + max_len].strip()
                if chunk:
                    out.append(chunk)
        else:
            out.append(s)
    return out


def fmt_char(chars):
    return ' '.join(chars)


def fmt_tlm(chars, tone3, initial, final, tones):
    lines = [
        '[CHAR]', ' '.join(chars),
        '[PINYIN]', ' '.join(tone3),
        '[INITIAL]', ' '.join(initial),
        '[FINAL]', ' '.join(final),
        '[TONE]', ' '.join(tones),
    ]
    return '\n'.join(lines)


def build_corpus(output_dir: str, max_samples: Optional[int] = None, max_len: int = 128):
    from datasets import load_dataset

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    ds = load_dataset("chinese-babylm-org/babylm-zho-100M")

    sample = ds['train'][0]
    text_key = None
    for k in ['text', 'content', 'sentence', 'data']:
        if k in sample:
            text_key = k
            break
    if text_key is None:
        text_key = list(sample.keys())[0]
    print(f"Using text key: '{text_key}'")

    train_data = ds['train']
    if max_samples:
        train_data = train_data.select(range(max_samples))

    total = len(train_data)
    n_sentences = 0
    n_chars = 0
    n_skip = 0

    f_char = open(out / 'corpus.char.txt', 'w', encoding='utf-8')
    f_tlm = open(out / 'corpus.tlm.txt', 'w', encoding='utf-8')

    print(f"Processing {total:,} samples...")

    for i, row in enumerate(train_data):
        if i % 10000 == 0:
            print(f"  {i:>8,} / {total:,}  |  sentences={n_sentences:,}  chars={n_chars:,}")

        raw_text = row[text_key]
        if not isinstance(raw_text, str):
            continue

        for sent in split_sentences(raw_text, max_len):
            result = annotate(sent)
            if result is None:
                n_skip += 1
                continue

            chars, tone3, initial, final, tones = result
            n_sentences += 1
            n_chars += sum(1 for c in chars if is_cjk(c))

            f_char.write(fmt_char(chars) + '\n')
            f_tlm.write(fmt_tlm(chars, tone3, initial, final, tones) + '\n\n')

    f_char.close()
    f_tlm.close()

    print(f"\nDone. sentences={n_sentences:,} chars={n_chars:,} skipped={n_skip:,}")
    return str(out)
