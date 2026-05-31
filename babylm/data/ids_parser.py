import re
from pathlib import Path
from typing import Dict, List, Optional
from collections import Counter

from babylm.constants import IDS_OPS, STRUCT_NAME, RADICAL_POSITION
from babylm.utils.text import is_cjk


def _pick_chinese_ids(parts: List[str]) -> Optional[str]:
    for ids_field in parts[2:]:
        ids_clean = re.sub(r'\[[GTJKV]+\]', '', ids_field).strip()
        if not ids_clean or ids_clean == parts[1]:
            continue
        tag = re.search(r'\[([GTJKV]+)\]', ids_field)
        if tag is None:
            return ids_clean
        if 'G' in tag.group(1):
            return ids_clean
    for ids_field in parts[2:]:
        ids_clean = re.sub(r'\[[GTJKV]+\]', '', ids_field).strip()
        if ids_clean and ids_clean != parts[1]:
            return ids_clean
    return None


def _parse_ids_tree(ids_str: str) -> List[str]:
    if not ids_str:
        return []
    if ids_str[0] not in IDS_OPS:
        return [ids_str]

    components = []
    i = 1
    while i < len(ids_str):
        ch = ids_str[i]
        if ch in IDS_OPS:
            sub_start = i
            n_operands = 2 if ch in '⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻' else 3
            collected = 0
            j = i + 1
            while j < len(ids_str) and collected < n_operands:
                c = ids_str[j]
                if c in IDS_OPS:
                    inner_n = 2 if c in '⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻' else 3
                    inner_collected = 0
                    j += 1
                    while j < len(ids_str) and inner_collected < inner_n:
                        if ids_str[j] not in IDS_OPS:
                            inner_collected += 1
                        j += 1
                else:
                    collected += 1
                    j += 1
            components.append(ids_str[sub_start:j])
            i = j
        else:
            components.append(ch)
            i += 1
    return components


def _leaf_char(comp: str) -> str:
    if not comp:
        return ''
    if comp[0] not in IDS_OPS:
        return comp
    comps = _parse_ids_tree(comp)
    if comps:
        return _leaf_char(comps[0])
    return ''


class IDSParser:
    def __init__(self, ids_path: str):
        self.char2ids: Dict[str, str] = {}
        self.char2info: Dict[str, Dict] = {}
        self._load(ids_path)
        self._analyze_all()

    def _load(self, ids_path: str):
        with open(ids_path, encoding='utf-8') as f:
            for line in f:
                if line.startswith('#'):
                    continue
                parts = line.strip().split('\t')
                if len(parts) < 3:
                    continue
                char = parts[1]
                if len(char) != 1 or not is_cjk(char):
                    continue
                ids = _pick_chinese_ids(parts)
                if ids:
                    self.char2ids[char] = ids

    def _analyze_all(self):
        for char, ids in self.char2ids.items():
            self.char2info[char] = self._analyze(char, ids)

    def _analyze(self, char: str, ids: str) -> Dict:
        if not ids or ids[0] not in IDS_OPS:
            return {
                'struct': '原子', 'struct_op': '',
                'comps': [char], 'radical': char,
                'phonetic': '', 'ids': ids or char,
            }

        op = ids[0]
        struct = STRUCT_NAME.get(op, '未知')
        comps = _parse_ids_tree(ids)
        rad_pos = RADICAL_POSITION.get(op, 0)
        comp_chars = [_leaf_char(c) for c in comps]
        comp_chars = [c for c in comp_chars if c]
        radical = comp_chars[rad_pos] if rad_pos < len(comp_chars) else (comp_chars[0] if comp_chars else '')
        phonetic_chars = [c for i, c in enumerate(comp_chars) if i != rad_pos]
        phonetic = phonetic_chars[0] if phonetic_chars else ''

        return {
            'struct': struct, 'struct_op': op, 'comps': comp_chars,
            'radical': radical, 'phonetic': phonetic, 'ids': ids,
        }

    def get(self, char: str) -> Optional[Dict]:
        return self.char2info.get(char)

    def get_radical(self, char: str) -> str:
        info = self.char2info.get(char)
        return info['radical'] if info else ''

    def get_phonetic(self, char: str) -> str:
        info = self.char2info.get(char)
        return info['phonetic'] if info else ''

    def get_struct(self, char: str) -> str:
        info = self.char2info.get(char)
        return info['struct'] if info else '未知'

    def build_component_vocab(self) -> List[str]:
        all_comps = set()
        special_strokes = '一丨丿丶乙亅二亠人儿入八冖冫几凵刀力勹匕匚匸十卜卩厂厶又口囗土士夂夊夕大女子宀寸小尢尸屮山巛工己巾干幺广廴廾弋弓彐彡彳'
        for info in self.char2info.values():
            for c in info['comps']:
                if len(c) == 1 and (is_cjk(c) or c in special_strokes):
                    all_comps.add(c)
        return sorted(all_comps)

    def coverage(self, chars: List[str]):
        found = sum(1 for c in chars if c in self.char2info)
        return found, len(chars)
