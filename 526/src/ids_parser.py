"""
汉字部件分解模块
================
基于 cjkvi-ids 的 ids.txt，提取每个汉字的：
  - 结构类型（左右 / 上下 / 全包围 …）
  - 第一层部件（形旁 + 声旁）
  - 形旁（左右结构取左边，上下结构取上边，包围结构取外框）
  - 声旁（其余部件，通常与读音相关）

用法：
    parser = IDSParser('ids.txt')
    result = parser.get('清')
    # {'struct': '左右', 'radical': '氵', 'phonetic': '青', 'comps': ['氵', '青']}
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter


IDS_OPS = set('⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻')

STRUCT_NAME = {
    '⿰': '左右',    '⿱': '上下',    '⿲': '左中右',  '⿳': '上中下',
    '⿴': '全包围',  '⿵': '上三包围','⿶': '下三包围', '⿷': '左三包围',
    '⿸': '左上包围','⿹': '右上包围','⿺': '左下包围', '⿻': '交叉',
}

# 对每种结构类型，哪个位置的部件是「形旁」（义符）
# 形声字规律：形旁决定语义域，声旁决定读音
RADICAL_POSITION = {
    '⿰': 0,   # 左右：左边是形旁
    '⿱': 1,   # 上下：下边是形旁（多数情况，如：忘=亡+心，心是形旁）
    '⿲': 0,   # 左中右：左边
    '⿳': 2,   # 上中下：下边
    '⿴': 0,   # 全包围：外框是形旁
    '⿵': 0,   # 上三包围：框
    '⿶': 0,
    '⿷': 0,
    '⿸': 0,   # 左上包围：左上是形旁（如：病=疒+丙，疒是形旁）
    '⿹': 0,
    '⿺': 0,   # 左下包围：左下是形旁（如：道=辶+首，辶是形旁）
    '⿻': 0,
}
# 注：上下结构比较复杂，如「草=艹+早」上面是形旁；「忘=亡+心」下面是形旁
# 简化处理：上下结构取上边（艹草茶花等更常见），后续可加规则优化


def is_cjk(ch: str) -> bool:
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0xF900 <= cp <= 0xFAFF)


def _pick_chinese_ids(parts: List[str]) -> Optional[str]:
    """从多个候选IDS中选择大陆简体（G）版本"""
    # 优先：无地区标注（通用）或含G（大陆简体）
    for ids_field in parts[2:]:
        ids_clean = re.sub(r'\[[GTJKV]+\]', '', ids_field).strip()
        if not ids_clean or ids_clean == parts[1]:
            continue
        tag = re.search(r'\[([GTJKV]+)\]', ids_field)
        if tag is None:
            return ids_clean
        if 'G' in tag.group(1):
            return ids_clean
    # fallback：第一个有效候选
    for ids_field in parts[2:]:
        ids_clean = re.sub(r'\[[GTJKV]+\]', '', ids_field).strip()
        if ids_clean and ids_clean != parts[1]:
            return ids_clean
    return None


def _parse_ids_tree(ids_str: str) -> List[str]:
    """
    解析 IDS 字符串，提取第一层部件列表。
    处理嵌套结构：把嵌套子树作为整体返回。

    示例：
      ⿰氵青       → ['氵', '青']
      ⿱艹⿰氵青   → ['艹', '⿰氵青']（茶类字，第二部件本身是复合的）
      ⿴囗玉        → ['囗', '玉']
    """
    if not ids_str:
        return []
    if ids_str[0] not in IDS_OPS:
        return [ids_str]

    components = []
    i = 1
    while i < len(ids_str):
        ch = ids_str[i]
        if ch in IDS_OPS:
            # 这个算子引导一个子树，找到子树边界
            sub_start = i
            # 计算这个算子需要几个操作数
            n_operands = 2 if ch in '⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻' else 3  # ⿲⿳ 需要3个
            collected = 0
            j = i + 1
            while j < len(ids_str) and collected < n_operands:
                c = ids_str[j]
                if c in IDS_OPS:
                    # 递归跳过这个子树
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
            # 普通字符（汉字部件或占位符）
            components.append(ch)
            i += 1

    return components


def _leaf_char(comp: str) -> str:
    """从部件（可能是IDS子树）提取叶子字符（最外层字符）"""
    if not comp:
        return ''
    if comp[0] not in IDS_OPS:
        return comp  # 已经是原子部件
    # 递归提取：取子树的第一个叶子
    comps = _parse_ids_tree(comp)
    if comps:
        return _leaf_char(comps[0])
    return ''


class IDSParser:
    """
    汉字部件分解器。

    主要接口：
        get(char) → dict  # 单字查询
        build_component_vocab() → List[str]  # 获取所有部件词表
    """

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
        """分析单个汉字的结构"""
        if not ids or ids[0] not in IDS_OPS:
            return {
                'struct': '原子',
                'struct_op': '',
                'comps': [char],
                'radical': char,   # 原子字本身就是部件
                'phonetic': '',
                'ids': ids or char,
            }

        op = ids[0]
        struct = STRUCT_NAME.get(op, '未知')
        comps = _parse_ids_tree(ids)

        # 确定形旁位置
        rad_pos = RADICAL_POSITION.get(op, 0)

        # 提取叶子字符（用于 embedding 查找）
        comp_chars = [_leaf_char(c) for c in comps]
        comp_chars = [c for c in comp_chars if c]  # 去掉空的

        # 形旁
        radical = comp_chars[rad_pos] if rad_pos < len(comp_chars) else (comp_chars[0] if comp_chars else '')

        # 声旁：其余部件中的第一个（通常是右边/上边）
        phonetic_chars = [c for i, c in enumerate(comp_chars) if i != rad_pos]
        phonetic = phonetic_chars[0] if phonetic_chars else ''

        return {
            'struct': struct,
            'struct_op': op,
            'comps': comp_chars,
            'radical': radical,
            'phonetic': phonetic,
            'ids': ids,
        }

    def get(self, char: str) -> Optional[Dict]:
        """查询单个汉字的部件信息"""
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
        """
        提取所有出现过的部件字符，构建部件词表。
        只保留单字符部件（CJK字符），不包含IDS子树。
        """
        all_comps = set()
        for info in self.char2info.values():
            for c in info['comps']:
                if len(c) == 1 and (is_cjk(c) or c in '一丨丿丶乙亅二亠人儿入八冖冫几凵刀力勹匕匚匸十卜卩厂厶又口囗土士夂夊夕大女子宀寸小尢尸屮山巛工己巾干幺广廴廾弋弓彐彡彳'):
                    all_comps.add(c)
        return sorted(all_comps)

    def coverage(self, chars: List[str]) -> Tuple[int, int]:
        """统计给定字符列表中有IDS分解的比例"""
        found = sum(1 for c in chars if c in self.char2info)
        return found, len(chars)


# ─────────────────────────────────────────────
# 快速验证
# ─────────────────────────────────────────────

if __name__ == '__main__':
    import sys

    ids_path = sys.argv[1] if len(sys.argv) > 1 else 'ids.txt'
    pinyin_path = sys.argv[2] if len(sys.argv) > 2 else 'pinyin_with_char.txt'

    print("加载 IDS 数据...")
    parser = IDSParser(ids_path)
    print(f"已加载 {len(parser.char2ids)} 个汉字的部件信息")

    # 验证常用字
    print("\n部件分析示例：")
    print(f"{'字':<3} {'结构':<8} {'形旁':<4} {'声旁':<4} {'所有部件'}")
    print("-" * 40)
    for c in '清情请湖语明国思好妈花草河江':
        info = parser.get(c)
        if info:
            print(f"{c:<3} {info['struct']:<8} {info['radical']:<4} {info['phonetic']:<4} {' + '.join(info['comps'])}")
        else:
            print(f"{c}: 未找到")

    # 与拼音字典交叉统计
    if Path(pinyin_path).exists():
        print("\n与拼音字典交叉统计：")
        pinyin_chars = []
        with open(pinyin_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    pinyin_chars.append(line.split('#')[0])
        found, total = parser.coverage(pinyin_chars)
        print(f"  拼音字典 {total} 字，IDS覆盖 {found} 字（{found/total*100:.1f}%）")

    # 部件词表
    comp_vocab = parser.build_component_vocab()
    print(f"\n部件词表大小: {len(comp_vocab)}")
    print(f"示例: {comp_vocab[:20]}")

    # 结构类型分布
    print("\n结构类型分布：")
    struct_count = Counter(info['struct'] for info in parser.char2info.values())
    for k, v in struct_count.most_common():
        print(f"  {k}: {v}")
