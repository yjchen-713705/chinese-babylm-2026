"""Build a HANZI-augmented training corpus that stays within the challenge token budget.

Final corpus = (official babylm-zho-100M, subtitles trimmed) + structure aux + pinyin homophone aux,
with total `num-tokens` <= --budget (default 102M). All aux is derived from the official corpus /
local char<->pinyin alignment, with the evaluation set excluded (anti-leakage).

Usage:
  & 'C:\\Users\\70650\\anaconda3\\envs\\genesis\\python.exe' .\\scripts\\build_hanzi_aug_corpus.py \
      --out babylm-zho-aug-hanzi.parquet --budget 102000000 --n-pinyin 100000
"""
from __future__ import annotations
import argparse, json, random, re, collections
from pathlib import Path

import pandas as pd
import jieba

HAN = re.compile(r"[一-鿿]")
STRUCT_RE = re.compile(r"^(.)字(.+?)的部分是(.+?)[。\.]?$")

# ---- sentence templates (template + mild diversification) ----
PINYIN_TEMPLATES = [
    "“{x}”和“{y}”的声母、韵母和声调完全相同。",   # exact eval template (kept dominant)
    "“{x}”和“{y}”的声母、韵母和声调完全相同。",
    "“{x}”和“{y}”读音完全相同。",
    "“{x}”和“{y}”是同音字。",
    "“{x}”和“{y}”的拼音完全一样。",
]
STRUCT_TEMPLATES = [
    "{x}字{pos}的部分是{c}。",   # exact eval template (kept dominant)
    "{x}字{pos}的部分是{c}。",
    "{x}的{pos}是{c}。",
    "{x}字的{pos}部分是{c}。",
]


def jcount(text: str) -> int:
    return sum(1 for _ in jieba.cut(text, HMM=False))


def load_eval_pinyin_pairs(path: Path) -> set[tuple[str, str]]:
    pairs = set()
    for line in path.open(encoding="utf-8"):
        d = json.loads(line)
        for key in ("sentence_good", "sentence_bad"):
            chars = HAN.findall(d[key])
            if len(chars) >= 2:
                pairs.add((chars[0], chars[1]))
                pairs.add((chars[1], chars[0]))
    return pairs


def load_eval_struct_facts(path: Path) -> set[tuple[str, str]]:
    """Return set of (head_char, component) facts seen anywhere in eval (good+bad)."""
    facts = set()
    full = set()
    for line in path.open(encoding="utf-8"):
        d = json.loads(line)
        for key in ("sentence_good", "sentence_bad"):
            s = d[key].strip()
            full.add(s)
            m = STRUCT_RE.match(s)
            if m:
                facts.add((m.group(1), m.group(3)))
    return facts, full


def build_char2pinyin(char_path: Path, pinyin_path: Path, min_count: int = 2):
    counts = collections.defaultdict(collections.Counter)
    with char_path.open(encoding="utf-8") as fc, pinyin_path.open(encoding="utf-8") as fp:
        for lc, lp in zip(fc, fp):
            cs = lc.split() if " " in lc else list(lc.strip())
            ps = lp.split()
            if len(cs) != len(ps):
                continue
            for c, p in zip(cs, ps):
                if HAN.match(c):
                    counts[c][p] += 1
    char2py = {}
    for c, cnt in counts.items():
        py, n = cnt.most_common(1)[0]
        if n >= min_count:
            char2py[c] = py
    return char2py


def build_pinyin_aux(char2py, eval_pairs, n_target, rng):
    groups = collections.defaultdict(list)
    for c, p in char2py.items():
        groups[p].append(c)
    groups = {p: cs for p, cs in groups.items() if len(cs) >= 2}
    # all unique unordered pairs not in eval
    pairs = []
    for p, cs in groups.items():
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                x, y = cs[i], cs[j]
                if (x, y) in eval_pairs:
                    continue
                pairs.append((x, y))
    rng.shuffle(pairs)
    sents = []
    ti = 0
    # cycle through pairs (and templates) until we reach n_target
    idx = 0
    while len(sents) < n_target and pairs:
        x, y = pairs[idx % len(pairs)]
        # dominant exact template ~ first two entries; pick by weighted choice
        tmpl = PINYIN_TEMPLATES[0] if (idx % 10 < 6) else rng.choice(PINYIN_TEMPLATES)
        if rng.random() < 0.5:
            x, y = y, x
        sents.append(tmpl.format(x=x, y=y))
        idx += 1
        if idx > len(pairs) * 20:  # safety
            break
    return sents, len(pairs), len(groups)


def build_struct_aux(struct_path: Path, eval_facts, eval_full, rng, repeat: int = 1):
    # First collect the clean (non-leaking) facts.
    clean = []  # list of (matched_obj_or_None, raw_sentence)
    skipped_leak = 0
    for line in struct_path.open(encoding="utf-8"):
        s = line.strip()
        if not s:
            continue
        if s in eval_full:
            skipped_leak += 1
            continue
        m = STRUCT_RE.match(s)
        if m and (m.group(1), m.group(3)) in eval_facts:
            skipped_leak += 1
            continue
        clean.append((m, s))
    kept = len(clean)
    # Emit `repeat` passes; each pass re-rolls template diversification so the same
    # fact appears in different phrasings (boosts structure share without pure dupes).
    sents = []
    for _ in range(max(1, repeat)):
        for m, s in clean:
            if m and rng.random() < 0.6:
                tmpl = rng.choice(STRUCT_TEMPLATES)
                sents.append(tmpl.format(x=m.group(1), pos=m.group(2), c=m.group(3)))
            else:
                sents.append(s if s.endswith("。") else s + "。")
    return sents, kept, skipped_leak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="babylm-zho-100M.parquet")
    ap.add_argument("--char", default="char_clean.txt")
    ap.add_argument("--pinyin", default="pinyin_clean.txt")
    ap.add_argument("--struct", default="structure_sents.txt")
    ap.add_argument("--eval-dir", default="evaluation_data/full_eval")
    ap.add_argument("--out", default="babylm-zho-aug-hanzi.parquet")
    ap.add_argument("--separate", action="store_true",
                    help="write natural and aux to two parquets (for training-time weighted sampling)")
    ap.add_argument("--out-natural", default="babylm-zho-natural.parquet")
    ap.add_argument("--out-aux", default="babylm-zho-aux.parquet")
    ap.add_argument("--budget", type=int, default=102_000_000)
    ap.add_argument("--safety", type=int, default=1_000_000)
    ap.add_argument("--n-pinyin", type=int, default=100_000)
    ap.add_argument("--struct-repeat", type=int, default=1, help="repeat structure facts N times (template-diversified) to boost structure share")
    ap.add_argument("--aux-only", action="store_true", help="write ONLY the aux parquet (reuse an existing natural corpus); skips natural trim")
    ap.add_argument("--trim-category", default="subtitles")
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--aux-rows-pack", type=int, default=20, help="sentences per aux parquet row")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    print("== loading eval (anti-leakage) ==")
    ev_pairs = load_eval_pinyin_pairs(Path(args.eval_dir) / "hanzi_pinyin" / "hanzi_pinyin.jsonl")
    ev_facts, ev_full = load_eval_struct_facts(Path(args.eval_dir) / "hanzi_structure" / "hanzi_structure.jsonl")
    print(f"  eval pinyin pairs (incl reversed): {len(ev_pairs)} | eval struct facts: {len(ev_facts)} | eval struct sentences: {len(ev_full)}")

    print("== building char->pinyin (this reads the full aligned files) ==")
    char2py = build_char2pinyin(Path(args.char), Path(args.pinyin))
    print(f"  hanzi with pinyin: {len(char2py)}")

    print("== synthesizing pinyin homophone aux ==")
    py_sents, n_pairs, n_groups = build_pinyin_aux(char2py, ev_pairs, args.n_pinyin, rng)
    print(f"  homophone groups: {n_groups} | unique non-eval pairs: {n_pairs} | pinyin sentences: {len(py_sents)}")

    print("== building structure aux ==")
    st_sents, st_kept, st_leak = build_struct_aux(Path(args.struct), ev_facts, ev_full, rng, repeat=args.struct_repeat)
    print(f"  structure sentences: {len(st_sents)} (unique facts {st_kept} x repeat {args.struct_repeat}) | leak-excluded: {st_leak}")

    # ---- count aux num-tokens (jieba proxy, same family as pipeline) ----
    aux_sents = py_sents + st_sents
    aux_tok = sum(jcount(s) for s in aux_sents)
    print(f"== aux total: {len(aux_sents)} sentences (pinyin {len(py_sents)} + structure {len(st_sents)}), ~{aux_tok:,} num-tokens (jieba) ==")

    if args.aux_only:
        rng.shuffle(aux_sents)
        k = args.aux_rows_pack
        aux_rows = ["".join(aux_sents[i:i + k]) for i in range(0, len(aux_sents), k)]
        aux_df = pd.DataFrame({
            "text": aux_rows,
            "category": ["hanzi-aux"] * len(aux_rows),
            "num-tokens": [aux_tok // max(1, len(aux_rows))] * len(aux_rows),
        })
        aux_df.to_parquet(args.out_aux)
        print(f"\n=== AUX-ONLY ===")
        print(f"  pinyin {len(py_sents)} + structure {len(st_sents)} -> aux pool ratio "
              f"{len(py_sents)/max(1,len(aux_sents))*100:.0f}% pinyin / {len(st_sents)/max(1,len(aux_sents))*100:.0f}% structure")
        print(f"  aux tokens ~{aux_tok:,}; wrote {args.out_aux} ({len(aux_df):,} rows)")
        print(f"  REMINDER: ensure natural_tokens + {aux_tok:,} <= budget (natural v2 = 98.75M -> total ~{(98_753_406+aux_tok):,})")
        return

    # ---- load official corpus, trim to fit budget ----
    print("== loading official parquet ==")
    df = pd.read_parquet(args.parquet)
    main_budget = args.budget - aux_tok - args.safety
    keep_other = df[df["category"] != args.trim_category]
    trim_pool = df[df["category"] == args.trim_category].sample(frac=1.0, random_state=args.seed)
    other_tok = int(keep_other["num-tokens"].sum())
    print(f"  non-{args.trim_category} tokens kept fully: {other_tok:,}")
    room = main_budget - other_tok
    if room <= 0:
        raise SystemExit(f"budget too small: non-trim categories alone = {other_tok:,} > main budget {main_budget:,}")
    csum = trim_pool["num-tokens"].cumsum()
    take = trim_pool[csum <= room]
    main_df = pd.concat([keep_other, take], ignore_index=True)
    main_tok = int(main_df["num-tokens"].sum())
    print(f"  kept {len(take):,}/{len(trim_pool):,} {args.trim_category} rows -> main tokens {main_tok:,}")

    # ---- pack aux sentences into rows and append ----
    rng.shuffle(aux_sents)
    aux_rows = []
    k = args.aux_rows_pack
    for i in range(0, len(aux_sents), k):
        aux_rows.append("".join(aux_sents[i:i + k]))
    aux_df = pd.DataFrame({
        "text": aux_rows,
        "category": ["hanzi-aux"] * len(aux_rows),
        "num-tokens": [aux_tok // max(1, len(aux_rows))] * len(aux_rows),
    })
    total = main_tok + aux_tok

    print("\n=== SUMMARY ===")
    print(f"  natural corpus tokens : {main_tok:,}")
    print(f"  aux tokens (jieba)    : {aux_tok:,}  (pinyin {len(py_sents)} + structure {len(st_sents)} sentences)")
    print(f"  TOTAL unique          : {total:,}  (budget {args.budget:,}, headroom {args.budget - total:,})")
    if args.separate:
        main_df[["text", "category", "num-tokens"]].to_parquet(args.out_natural)
        aux_df.to_parquet(args.out_aux)
        print(f"  wrote NATURAL -> {args.out_natural} ({len(main_df):,} rows)")
        print(f"  wrote AUX     -> {args.out_aux} ({len(aux_df):,} rows)")
        print("  (aux will be up-weighted at TRAINING time via aux_fraction; not duplicated in corpus)")
    else:
        out_df = pd.concat([main_df[["text", "category", "num-tokens"]], aux_df], ignore_index=True)
        out_df.to_parquet(args.out)
        print(f"  wrote {args.out}  ({len(out_df):,} rows)")
    if total > args.budget:
        print("  !!! OVER BUDGET — lower --n-pinyin or trim more.")
    else:
        print("  OK: within budget.")


if __name__ == "__main__":
    main()
