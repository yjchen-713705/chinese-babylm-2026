# download_hanzi_only.py
import pathlib
from prepare_chinese_data import prepare_hanzi_structure, prepare_hanzi_pinyin

def main():
    output_dir = pathlib.Path("evaluation_data")
    print("Downloading only Hanzi datasets...")
    prepare_hanzi_structure(output_dir)
    prepare_hanzi_pinyin(output_dir)
    print("\nDone! Hanzi datasets have been prepared.")

if __name__ == "__main__":
    main()