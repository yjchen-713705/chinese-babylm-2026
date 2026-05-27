from pypinyin import pinyin, Style
from tqdm import tqdm

INPUT_PATH = "/home/ubuntu/babylm/data/cleaned/char/char_clean.txt"
OUTPUT_PATH = "/home/ubuntu/babylm/data/cleaned/pinyin/pinyin_clean.txt"

def convert_line(chars_line: str):
    chars = chars_line.strip().split()

    if not chars:
        return None

    # pinyin conversion (tone-aware)
    py = pinyin(chars, style=Style.TONE3, strict=False)

    # flatten
    py = [p[0] for p in py]

    # safety check
    if len(py) != len(chars):
        return None

    return py


with open(INPUT_PATH, "r", encoding="utf-8") as fin, \
     open(OUTPUT_PATH, "w", encoding="utf-8") as fout:

    for line in tqdm(fin):

        py_line = convert_line(line)

        if py_line is None:
            continue

        fout.write(" ".join(py_line) + "\n")

print("done")