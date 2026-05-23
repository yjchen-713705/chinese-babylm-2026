import jieba
from tqdm import tqdm

# TODO：修改为传入相应数据，这里使用raw占位
INPUT_PATH = "data/raw/babylm_zho_100M.txt"

total_tokens = 0
line_count = 0

for line in tqdm(open(INPUT_PATH, "r", encoding="utf-8")):

    line = line.strip()

    if not line:
        continue

    # char_clean 是空格分隔的字符
    text = line.replace(" ", "")

    tokens = list(jieba.cut(text))  # 必须默认模式

    total_tokens += len(tokens)
    line_count += 1

print("Total lines:", line_count)
print("Jieba tokens:", total_tokens)

assert total_tokens <= 102_000_000, "超出102M限制"