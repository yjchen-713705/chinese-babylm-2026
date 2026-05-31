import json
from typing import Dict, List, Tuple

from babylm.constants import SPECIAL_TOKENS, PUNCT, STRUCT_TYPES


class CharTokenizer:
    def __init__(self, char_info_path: str):
        with open(char_info_path, encoding='utf-8') as f:
            data = json.load(f)
        self.char_info: Dict = data['chars']
        self.comp_vocab: List[str] = data['comp_vocab']

        hanzi_list = list(self.char_info.keys())
        all_tokens = SPECIAL_TOKENS + hanzi_list + PUNCT
        seen, unique = set(), []
        for t in all_tokens:
            if t not in seen:
                seen.add(t)
                unique.append(t)
        self.token2id = {t: i for i, t in enumerate(unique)}
        self.id2token = {i: t for t, i in self.token2id.items()}
        self.vocab_size = len(unique)

        self.pad_id = self.token2id['[PAD]']
        self.unk_id = self.token2id['[UNK]']
        self.cls_id = self.token2id['[CLS]']
        self.sep_id = self.token2id['[SEP]']
        self.mask_id = self.token2id['[MASK]']

        all_initials = sorted(set(v['initial'] for v in self.char_info.values()))
        self.initial2id = {s: i for i, s in enumerate(all_initials)}
        self.n_initial = len(all_initials)

        all_finals = sorted(set(v['final'] for v in self.char_info.values()))
        self.final2id = {s: i for i, s in enumerate(all_finals)}
        self.n_final = len(all_finals)

        self.tone2id = {'0': 0, '1': 1, '2': 2, '3': 3, '4': 4}
        self.n_tone = 5

        comp_tokens = ['[UNK_COMP]'] + self.comp_vocab
        self.comp2id = {c: i for i, c in enumerate(comp_tokens)}
        self.n_comp = len(comp_tokens)

        self.struct2id = {s: i for i, s in enumerate(STRUCT_TYPES)}
        self.n_struct = len(STRUCT_TYPES)

    def encode(self, text: str) -> List[int]:
        return [self.token2id.get(ch, self.unk_id) for ch in text]

    def get_pinyin_ids(self, char: str) -> Tuple[int, int, int]:
        info = self.char_info.get(char)
        if info is None:
            return 0, 0, 0
        return (self.initial2id.get(info['initial'], 0),
                self.final2id.get(info['final'], 0),
                self.tone2id.get(info['tone'], 0))

    def get_struct_ids(self, char: str) -> Tuple[int, int, int]:
        info = self.char_info.get(char)
        if info is None:
            return 0, 0, 0
        return (self.comp2id.get(info.get('radical', ''), 0),
                self.comp2id.get(info.get('phonetic', ''), 0),
                self.struct2id.get(info.get('struct', '未知'), self.struct2id['未知']))

    def save(self, path: str):
        obj = {'token2id': self.token2id, 'initial2id': self.initial2id,
               'final2id': self.final2id, 'comp2id': self.comp2id,
               'struct2id': self.struct2id}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False)
