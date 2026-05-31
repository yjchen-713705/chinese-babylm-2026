from typing import Dict, List, Tuple
from collections import defaultdict

from babylm.utils.text import is_valid_comp

LEFT_QUOTE = '\u201c'
RIGHT_QUOTE = '\u201d'

WHOLE2COMP_POS = {
    '⿰': [('左边', 0), ('右边', 1)],
    '⿱': [('上边', 0), ('下边', 1)],
    '⿲': [('左边', 0), ('中间', 1), ('右边', 2)],
    '⿳': [('上边', 0), ('中间', 1), ('下边', 2)],
    '⿴': [('外围', 0), ('内部', 1)],
    '⿵': [('外围', 0), ('内部', 1)],
    '⿶': [('外围', 0), ('内部', 1)],
    '⿷': [('外围', 0), ('内部', 1)],
    '⿸': [('外围', 0), ('内部', 1)],
    '⿹': [('外围', 0), ('内部', 1)],
    '⿺': [('外围', 0), ('内部', 1)],
}

COMP2WHOLE_TMPL = {
    '⿰': lambda comps, char: f"左边是{comps[0]}，右边是{comps[1]}，这个字是{char}。",
    '⿱': lambda comps, char: f"上边是{comps[0]}，下边是{comps[1]}，这个字是{char}。",
    '⿲': lambda comps, char: f"左边是{comps[0]}，中间是{comps[1]}，右边是{comps[2]}，这个字是{char}。",
    '⿳': lambda comps, char: f"上边是{comps[0]}，中间是{comps[1]}，下边是{comps[2]}，这个字是{char}。",
    '⿴': lambda comps, char: f"外围是{comps[0]}，内部是{comps[1]}，这个字是{char}。",
    '⿵': lambda comps, char: f"外围是{comps[0]}，内部是{comps[1]}，这个字是{char}。",
    '⿶': lambda comps, char: f"外围是{comps[0]}，内部是{comps[1]}，这个字是{char}。",
    '⿷': lambda comps, char: f"外围是{comps[0]}，内部是{comps[1]}，这个字是{char}。",
    '⿸': lambda comps, char: f"外围是{comps[0]}，内部是{comps[1]}，这个字是{char}。",
    '⿹': lambda comps, char: f"外围是{comps[0]}，内部是{comps[1]}，这个字是{char}。",
    '⿺': lambda comps, char: f"外围是{comps[0]}，内部是{comps[1]}，这个字是{char}。",
}


def generate_structure_sents(chars: Dict) -> List[str]:
    sentences = []
    for char, info in chars.items():
        op = info.get('struct_op', '')
        comps = info.get('comps', [])
        if not op or not comps:
            continue
        if not all(is_valid_comp(c) for c in comps):
            continue

        pos_list = WHOLE2COMP_POS.get(op, [])
        for pos_name, idx in pos_list:
            if idx < len(comps):
                sentences.append(f"{char}字{pos_name}的部分是{comps[idx]}。")

        tmpl = COMP2WHOLE_TMPL.get(op)
        if tmpl and len(comps) >= 2:
            try:
                sentences.append(tmpl(comps, char))
            except (IndexError, KeyError):
                pass
    return sentences


def generate_pinyin_sents(chars: Dict) -> List[str]:
    reading2chars: Dict[Tuple, List[str]] = defaultdict(list)
    for char, info in chars.items():
        key = (info['initial'], info['final'], info['tone'])
        reading2chars[key].append(char)

    sentences = []
    for key, char_list in reading2chars.items():
        if len(char_list) < 2:
            continue
        for i in range(len(char_list)):
            for j in range(i + 1, len(char_list)):
                a, b = char_list[i], char_list[j]
                sentences.append(
                    f'{LEFT_QUOTE}{a}{RIGHT_QUOTE}和{LEFT_QUOTE}{b}{RIGHT_QUOTE}的声母、韵母和声调完全相同。')
    return sentences


def generate_extra_sents(chars: Dict) -> List[str]:
    sentences = []

    phonetic2chars: Dict[str, List[str]] = defaultdict(list)
    for char, info in chars.items():
        ph = info.get('phonetic', '')
        if ph and is_valid_comp(ph):
            phonetic2chars[ph].append(char)

    for phonetic, char_list in phonetic2chars.items():
        if len(char_list) < 2:
            continue
        for i in range(min(len(char_list), 8)):
            for j in range(i + 1, min(len(char_list), 8)):
                a, b = char_list[i], char_list[j]
                sentences.append(
                    f'{LEFT_QUOTE}{a}{RIGHT_QUOTE}和{LEFT_QUOTE}{b}{RIGHT_QUOTE}'
                    f'含有相同的声旁{LEFT_QUOTE}{phonetic}{RIGHT_QUOTE}。')

    radical2chars: Dict[str, List[str]] = defaultdict(list)
    for char, info in chars.items():
        rad = info.get('radical', '')
        if rad and is_valid_comp(rad):
            radical2chars[rad].append(char)

    for radical, char_list in radical2chars.items():
        if len(char_list) < 2:
            continue
        for i in range(min(len(char_list), 6)):
            for j in range(i + 1, min(len(char_list), 6)):
                a, b = char_list[i], char_list[j]
                sentences.append(
                    f'{LEFT_QUOTE}{a}{RIGHT_QUOTE}和{LEFT_QUOTE}{b}{RIGHT_QUOTE}'
                    f'含有相同的偏旁{LEFT_QUOTE}{radical}{RIGHT_QUOTE}。')

    return sentences


def generate_training_sentences(chars: Dict) -> Dict[str, List[str]]:
    struct_sents = list(dict.fromkeys(generate_structure_sents(chars)))
    pinyin_sents = list(dict.fromkeys(generate_pinyin_sents(chars)))
    extra_sents = list(dict.fromkeys(generate_extra_sents(chars)))
    all_sents = list(dict.fromkeys(struct_sents + pinyin_sents + extra_sents))

    return {
        'structure': struct_sents,
        'pinyin': pinyin_sents,
        'extra': extra_sents,
        'all': all_sents,
    }
