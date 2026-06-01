import random
from typing import Dict, List, Tuple
import torch
from torch.utils.data import Dataset
from babylm.data.tokenizer import CharTokenizer


class MLMDataset(Dataset):
    def __init__(self, corpus_path: str, tokenizer: CharTokenizer,
                 max_len: int = 64, mlm_prob: float = 0.15):
        self.tok = tokenizer
        self.max_len = max_len
        self.mlm_prob = mlm_prob

        self.sentences = []
        with open(corpus_path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    self.sentences.append(line)

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.sentences[idx]
        tok = self.tok

        char_ids = tok.encode(text)[:self.max_len - 2]
        chars = list(text)[:self.max_len - 2]

        input_ids = [tok.cls_id] + char_ids + [tok.sep_id]
        chars = ['[CLS]'] + chars + ['[SEP]']
        L = len(input_ids)

        initial_ids, final_ids, tone_ids = [0], [0], [0]
        for ch in chars[1:-1]:
            i, f, t = tok.get_pinyin_ids(ch)
            initial_ids.append(i)
            final_ids.append(f)
            tone_ids.append(t)
        initial_ids.append(0)
        final_ids.append(0)
        tone_ids.append(0)

        radical_ids, phonetic_ids, struct_ids = [0], [0], [0]
        for ch in chars[1:-1]:
            r, p, s = tok.get_struct_ids(ch)
            radical_ids.append(r)
            phonetic_ids.append(p)
            struct_ids.append(s)
        radical_ids.append(0)
        phonetic_ids.append(0)
        struct_ids.append(0)

        input_ids_masked = input_ids[:]
        mlm_labels = [-100] * L
        for i in range(1, L - 1):
            if random.random() < self.mlm_prob:
                mlm_labels[i] = input_ids[i]
                r = random.random()
                if r < 0.8:
                    input_ids_masked[i] = tok.mask_id
                elif r < 0.9:
                    input_ids_masked[i] = random.randint(5, tok.vocab_size - 1)

                # Prevent phonology label leakage:
                # masked tokens must not expose original pinyin features.
                initial_ids[i] = 0
                final_ids[i] = 0
                tone_ids[i] = 0

        pad_len = self.max_len - L

        def pad(lst, val=0):
            return lst + [val] * pad_len

        return {
            'input_ids': torch.tensor(pad(input_ids_masked), dtype=torch.long),
            'mlm_labels': torch.tensor(pad(mlm_labels, -100), dtype=torch.long),
            'initial_ids': torch.tensor(pad(initial_ids), dtype=torch.long),
            'final_ids': torch.tensor(pad(final_ids), dtype=torch.long),
            'tone_ids': torch.tensor(pad(tone_ids), dtype=torch.long),
            'radical_ids': torch.tensor(pad(radical_ids), dtype=torch.long),
            'phonetic_ids': torch.tensor(pad(phonetic_ids), dtype=torch.long),
            'struct_ids': torch.tensor(pad(struct_ids), dtype=torch.long),
            'tlm_initial_labels': torch.tensor(
                [initial_ids[i] if mlm_labels[i] != -100 else -100
                 for i in range(L)] + [-100] * pad_len, dtype=torch.long),
            'tlm_final_labels': torch.tensor(
                [final_ids[i] if mlm_labels[i] != -100 else -100
                 for i in range(L)] + [-100] * pad_len, dtype=torch.long),
            'tlm_tone_labels': torch.tensor(
                [tone_ids[i] if mlm_labels[i] != -100 else -100
                 for i in range(L)] + [-100] * pad_len, dtype=torch.long),
        }
