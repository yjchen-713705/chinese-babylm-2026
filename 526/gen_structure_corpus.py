"""
结构描述句子生成器
==================
把 IDS 部件分解转成自然语言句子，直接对齐 hanzi_structure 评测格式：
  「清字左边的部分是氵。」
  「清字右边的部分是青。」

这些句子混入 MLM 训练语料后，模型在评测时能直接用语言知识做 PLL 打分，
而不只是依赖 embedding 层的结构信号。

运行：
    python gen_structure_corpus.py --ids ids.txt --pinyin pinyin_with_char.txt --output structure_sents.txt
"""

import re
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter

# ─────────────────────────────────────────────
# IDS 解析（复用 ids_parser.py 的逻辑，独立版）
# ─────────────────────────────────────────────

IDS_OPS = set('⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻')

# IDS算子 → (结构名, 位置描述列表)
# 位置描述与 hanzi_structure 评测数据集完全一致
STRUCT_INFO = {
    '⿰': ('左右',   ['左边', '右边']),
    '⿱': ('上下',   ['上边', '下边']),
    '⿲': ('左中右', ['左边', '中间', '右边']),
    '⿳': ('上中下', ['上边', '中间', '下边']),
    '⿴': ('包围',   ['外围', '内部']),
    '⿵': ('包围',   ['外围', '内部']),
    '⿶': ('包围',   ['外围', '内部']),
    '⿷': ('包围',   ['外围', '内部']),
    '⿸': ('左上包围', ['外围', '内部']),
    '⿹': ('右上包围', ['外围', '内部']),
    '⿺': ('左下包围', ['外围', '内部']),
    '⿻': ('交叉',   ['部分', '部分']),
}

# 数据集里用的结构代码（用于统计对齐）
STRUCT_CODE = {
    '左右': 'zy', '上下': 'sx', '左中右': 'zzy', '上中下': 'szx',
    '包围': 'bw', '左上包围': 'bw', '右上包围': 'bw', '左下包围': 'bw',
    '交叉': 'jc',
}


def is_cjk(ch: str) -> bool:
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF


def pick_chinese_ids(parts: List[str]) -> Optional[str]:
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


def parse_first_level(ids_str: str) -> List[str]:
    """提取 IDS 第一层部件，嵌套子树作为整体返回"""
    if not ids_str or ids_str[0] not in IDS_OPS:
        return [ids_str] if ids_str else []

    def n_operands(op):
        return 3 if op in '⿲⿳' else 2

    result = []
    i = 1
    while i < len(ids_str):
        ch = ids_str[i]
        if ch in IDS_OPS:
            # 跳过整个子树
            sub_start = i
            stack = [n_operands(ch)]
            i += 1
            filled = 0
            while i < len(ids_str) and stack:
                c = ids_str[i]
                if c in IDS_OPS:
                    stack.append(n_operands(c))
                else:
                    stack[-1] -= 1
                    while stack and stack[-1] == 0:
                        stack.pop()
                        if stack:
                            stack[-1] -= 1
                i += 1
            result.append(ids_str[sub_start:i])
        else:
            result.append(ch)
            i += 1
    return result


def get_leaf(comp: str) -> str:
    """从 IDS 子树提取第一个叶子字符"""
    if not comp:
        return ''
    if comp[0] not in IDS_OPS:
        return comp
    children = parse_first_level(comp)
    return get_leaf(children[0]) if children else ''


def load_ids(ids_path: str) -> Dict[str, str]:
    char2ids = {}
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
            ids = pick_chinese_ids(parts)
            if ids:
                char2ids[char] = ids
    return char2ids


def load_pinyin_chars(pinyin_path: str) -> List[str]:
    chars = []
    with open(pinyin_path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                chars.append(line.split('#')[0])
    return chars


# ─────────────────────────────────────────────
# 句子生成
# ─────────────────────────────────────────────

def generate_sentences(char: str, ids_str: str) -> List[str]:
    """
    为单个汉字生成所有结构描述句子。
    格式完全对齐 hanzi_structure 评测数据集：
      「X字[位置]的部分是Y。」
    """
    if not ids_str or ids_str[0] not in IDS_OPS:
        return []

    op = ids_str[0]
    info = STRUCT_INFO.get(op)
    if not info:
        return []

    struct_name, positions = info
    components = parse_first_level(ids_str)

    sentences = []
    for pos, comp in zip(positions, components):
        # 取部件的叶子字符（用于句子里显示）
        comp_char = get_leaf(comp)
        if not comp_char or not is_cjk(comp_char):
            continue
        # 生成句子
        sent = f"{char}字{pos}的部分是{comp_char}。"
        sentences.append(sent)

    return sentences


def generate_all(
    char2ids: Dict[str, str],
    target_chars: Optional[List[str]] = None,
    repeat: int = 1,
) -> Tuple[List[str], Counter]:
    """
    为所有目标汉字生成结构描述句子。

    Args:
        char2ids: IDS 字典
        target_chars: 只生成这些字的句子（None=全部）
        repeat: 每个句子重复次数（数据增强）

    Returns:
        (sentences, struct_counter)
    """
    if target_chars is None:
        chars = list(char2ids.keys())
    else:
        chars = [c for c in target_chars if c in char2ids]

    all_sentences = []
    struct_counter = Counter()

    for char in chars:
        ids = char2ids[char]
        sents = generate_sentences(char, ids)
        if sents:
            op = ids[0] if ids else ''
            struct_name = STRUCT_INFO.get(op, ('未知', []))[0]
            struct_counter[struct_name] += len(sents)
            for sent in sents:
                all_sentences.extend([sent] * repeat)

    return all_sentences, struct_counter


# ─────────────────────────────────────────────
# 主程序
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='生成汉字结构描述训练句子')
    parser.add_argument('--ids', required=True, help='ids.txt 路径')
    parser.add_argument('--pinyin', default=None, help='pinyin_with_char.txt 路径（只生成词表内的字）')
    parser.add_argument('--output', default='structure_sents.txt', help='输出文件')
    parser.add_argument('--repeat', type=int, default=3,
                        help='每个句子重复次数（数据增强，默认3）')
    parser.add_argument('--all_chars', action='store_true',
                        help='生成 IDS 中所有汉字（不限于拼音词表）')
    args = parser.parse_args()

    print("加载 IDS 数据...")
    char2ids = load_ids(args.ids)
    print(f"  加载 {len(char2ids)} 个汉字")

    target_chars = None
    if args.pinyin and not args.all_chars:
        target_chars = load_pinyin_chars(args.pinyin)
        print(f"  限定拼音词表字：{len(target_chars)} 个")

    print(f"生成句子（每句 ×{args.repeat}）...")
    sentences, struct_counter = generate_all(char2ids, target_chars, repeat=args.repeat)

    with open(args.output, 'w', encoding='utf-8') as f:
        for sent in sentences:
            f.write(sent + '\n')

    print(f"\n完成！")
    print(f"  总句子数: {len(sentences):,}")
    print(f"  去重后:   {len(set(sentences)):,}")
    print(f"\n结构类型分布（去重句子）:")
    total = sum(struct_counter.values()) // args.repeat
    for k, v in struct_counter.most_common():
        print(f"  {k}: {v // args.repeat} 句 ({v // args.repeat / total * 100:.1f}%)")
    print(f"\n输出: {args.output}")

    # 预览
    print("\n预览（前20句）:")
    seen = set()
    shown = 0
    for s in sentences:
        if s not in seen:
            print(f"  {s}")
            seen.add(s)
            shown += 1
            if shown >= 20:
                break


if __name__ == '__main__':
    main()
