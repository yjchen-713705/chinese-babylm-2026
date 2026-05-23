import re
from tqdm import tqdm

INPUT_PATH = "/home/ubuntu/babylm/data/raw/babylm_zho_100M.txt"
OUTPUT_PATH = "/home/ubuntu/babylm/data/cleaned/char/char_clean.txt"

# 中文 + 数字 + 中文标点
VALID_PATTERN = re.compile(
    r'[\u4e00-\u9fff'
    r'0-9'
    r'，。！？；：“”‘’（）《》、…—·]'
)

# 统一全角数字/符号
DIGIT_MAP = str.maketrans({
    '０':'0','１':'1','２':'2','３':'3','４':'4',
    '５':'5','６':'6','７':'7','８':'8','９':'9'
})

def clean_line(line: str):
    line = line.strip()

    if not line:
        return []

    # 统一数字（防止① / 全角数字）
    line = line.translate(DIGIT_MAP)

    # 去掉空白
    line = re.sub(r'\s+', '', line)

    out = []
    for ch in line:
        if VALID_PATTERN.fullmatch(ch):
            out.append(ch)

    return out


def chunk_writer(chars, fout, max_len=512):
    """避免超长序列"""
    for i in range(0, len(chars), max_len):
        chunk = chars[i:i+max_len]
        if len(chunk) > 10:
            fout.write(" ".join(chunk) + "\n")


with open(INPUT_PATH, 'r', encoding='utf-8') as fin, \
     open(OUTPUT_PATH, 'w', encoding='utf-8') as fout:

    for line in tqdm(fin):

        chars = clean_line(line)

        if not chars:
            continue

        chunk_writer(chars, fout)

print("done")