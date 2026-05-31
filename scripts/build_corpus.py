#!/usr/bin/env python3
import argparse
from babylm.data.corpus import build_corpus

if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Build Chinese BabyLM training corpus')
    p.add_argument('--output_dir', default='./data/processed')
    p.add_argument('--max_samples', type=int, default=None)
    p.add_argument('--max_len', type=int, default=128)
    args = p.parse_args()
    build_corpus(args.output_dir, args.max_samples, args.max_len)
