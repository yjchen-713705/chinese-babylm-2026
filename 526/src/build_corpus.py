"""
Chinese BabyLM — 语料构建脚本
================================
1. 从 HuggingFace 加载官方 babylm-zho-100M 数据集
2. 对每句话标注拼音（整体+声母+韵母+声调）
3. 输出两个文件：
   - corpus.char.txt     纯汉字 MLM 训练语料（一句一行，字间空格）
   - corpus.tlm.txt      TLM 多视图语料（[CHAR]/[PINYIN] 交错格式）

用法：
    python build_corpus.py
    python build_corpus.py --max_samples 10000   # 快速调试
    python build_corpus.py --output_dir ./data/processed/
"""

import os
import re
import argparse
from pathlib import Path

# HF 镜像（国内网络用）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from datasets import load_dataset
from pypinyin import lazy_pinyin, Style

# ─────────────────────────────────────────────
# 汉字检测
# ─────────────────────────────────────────────

def is_hanzi(ch):
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0xF900 <= cp <= 0xFAFF)

KEEP_PUNCT = set('，。！？、；：""''（）【】《》…—～·')

# ─────────────────────────────────────────────
# 拼音标注（四维）
# ─────────────────────────────────────────────

def annotate(text: str):
    """
    输入：原始字符串
    输出：(chars, tones3, initials, finals, tones) 五个等长列表
          只保留汉字和中文标点，非汉字拼音位置用 '_' 占位
    """
    # 过滤：只保留汉字 + 中文标点
    chars = [c for c in text if is_hanzi(c) or c in KEEP_PUNCT]
    if sum(1 for c in chars if is_hanzi(c)) < 2:
        return None

    joined = ''.join(chars)

    # 整体传入 pypinyin，利用上下文做多音字消歧
    tone3   = lazy_pinyin(joined, style=Style.TONE3,   errors='default')
    initial = lazy_pinyin(joined, style=Style.INITIALS, errors='default')
    final   = lazy_pinyin(joined, style=Style.FINALS,   errors='default')

    # 长度对齐保险（pypinyin 偶尔对非汉字合并输出）
    if not (len(tone3) == len(initial) == len(final) == len(chars)):
        # fallback：逐字独立转换
        tone3 = [lazy_pinyin(c, style=Style.TONE3,   errors='default')[0] for c in chars]
        initial = [lazy_pinyin(c, style=Style.INITIALS, errors='default')[0] for c in chars]
        final   = [lazy_pinyin(c, style=Style.FINALS,   errors='default')[0] for c in chars]

    # 提取声调数字
    tones = [p[-1] if p and p[-1].isdigit() else '0' for p in tone3]

    # 标点位置统一用 '_' 占位
    for i, c in enumerate(chars):
        if not is_hanzi(c):
            tone3[i]   = c       # 标点原样保留在 CHAR 行
            initial[i] = '_'
            final[i]   = '_'
            tones[i]   = '_'

    return chars, tone3, initial, final, tones

# ─────────────────────────────────────────────
# 句子切分
# ─────────────────────────────────────────────

def split_sentences(text: str, max_len: int = 128):
    segs = re.split(r'(?<=[。！？\n])', text)
    out = []
    for s in segs:
        s = s.strip()
        if not s:
            continue
        if len(s) > max_len:
            for i in range(0, len(s), max_len):
                chunk = s[i:i+max_len].strip()
                if chunk:
                    out.append(chunk)
        else:
            out.append(s)
    return out

# ─────────────────────────────────────────────
# 格式化
# ─────────────────────────────────────────────

def fmt_char(chars):
    """纯汉字行，字间空格"""
    return ' '.join(chars)

def fmt_tlm(chars, tone3, initial, final, tones):
    """
    [CHAR]
    清 情 请
    [PINYIN]
    qing1 qing2 qing3
    [INITIAL]
    q q q
    [FINAL]
    ing ing ing
    [TONE]
    1 2 3
    """
    lines = [
        '[CHAR]',    ' '.join(chars),
        '[PINYIN]',  ' '.join(tone3),
        '[INITIAL]', ' '.join(initial),
        '[FINAL]',   ' '.join(final),
        '[TONE]',    ' '.join(tones),
    ]
    return '\n'.join(lines)

# ─────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', default='./processed')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='调试用：只处理前 N 条样本')
    parser.add_argument('--max_len', type=int, default=128)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── 1. 加载数据集 ──
    print("Loading dataset...")
    ds = load_dataset("chinese-babylm-org/babylm-zho-100M")
    print(ds)

    # 查找 text 字段
    sample = ds['train'][0]
    print("Sample keys:", list(sample.keys()))
    print("Sample[0]:", str(sample)[:300])

    # 自动找 text key
    text_key = None
    for k in ['text', 'content', 'sentence', 'data']:
        if k in sample:
            text_key = k
            break
    if text_key is None:
        text_key = list(sample.keys())[0]
    print(f"Using text key: '{text_key}'")

    # ── 2. 处理 ──
    train_data = ds['train']
    if args.max_samples:
        train_data = train_data.select(range(args.max_samples))

    total = len(train_data)
    n_sentences = 0
    n_chars = 0
    n_skip = 0

    f_char = open(out / 'corpus.char.txt', 'w', encoding='utf-8')
    f_tlm  = open(out / 'corpus.tlm.txt',  'w', encoding='utf-8')

    print(f"Processing {total:,} samples...")

    for i, row in enumerate(train_data):
        if i % 10000 == 0:
            print(f"  {i:>8,} / {total:,}  |  sentences={n_sentences:,}  chars={n_chars:,}")

        raw_text = row[text_key]
        if not isinstance(raw_text, str):
            continue

        for sent in split_sentences(raw_text, args.max_len):
            result = annotate(sent)
            if result is None:
                n_skip += 1
                continue

            chars, tone3, initial, final, tones = result
            n_sentences += 1
            n_chars += sum(1 for c in chars if is_hanzi(c))

            f_char.write(fmt_char(chars) + '\n')
            f_tlm.write(fmt_tlm(chars, tone3, initial, final, tones) + '\n\n')

    f_char.close()
    f_tlm.close()

    print("\n" + "="*50)
    print(f"完成！")
    print(f"  样本数:     {total:>10,}")
    print(f"  输出句子数:  {n_sentences:>10,}")
    print(f"  总汉字数:   {n_chars:>10,}")
    print(f"  跳过句子数:  {n_skip:>10,}")
    print(f"\n输出文件：")
    print(f"  {out/'corpus.char.txt'}  ← MLM 训练用")
    print(f"  {out/'corpus.tlm.txt'}   ← TLM 多视图训练用")
    print("="*50)

if __name__ == '__main__':
    main()
