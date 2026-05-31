#!/usr/bin/env python3
import json
import argparse
from pathlib import Path
from babylm.data.generation import generate_training_sentences

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Generate training sentences')
    p.add_argument('--char_info', required=True, help='char_info.json path')
    p.add_argument('--output_dir', default='./data/processed')
    args = p.parse_args()

    print("Loading char_info.json...")
    with open(args.char_info, encoding='utf-8') as f:
        data = json.load(f)
    chars = data['chars']
    print(f"  {len(chars)} characters")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    result = generate_training_sentences(chars)

    for name in ['structure', 'pinyin', 'extra', 'all']:
        sents = result[name]
        path = out / f'train_{name}.txt'
        path.write_text('\n'.join(sents), encoding='utf-8')
        print(f"  {name}: {len(sents)} sentences → {path}")

    print("\nPreview:")
    for name in ['structure', 'pinyin', 'extra']:
        if result[name]:
            print(f"  [{name}] {result[name][0]}")
