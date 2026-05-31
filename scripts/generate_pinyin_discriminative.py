import json
import random
from pathlib import Path
from collections import defaultdict

def main():
    random.seed(42)
    
    data_dir = Path('/home/yijing_chen/xulab/chinese-babylm-2026/data')
    char_info_path = data_dir / 'processed' / 'char_info.json'
    output_path = data_dir / 'processed' / 'pinyin_discriminative.txt'
    
    with open(char_info_path, 'r', encoding='utf-8') as f:
        char_info = json.load(f)['chars']
    
    chars_with_pinyin = []
    for char, info in char_info.items():
        initial = info.get('initial', '')
        final = info.get('final', '')
        tone = info.get('tone', '')
        if initial and final and tone:
            chars_with_pinyin.append((char, initial, final, tone))
    
    print(f"Loaded {len(chars_with_pinyin)} characters with pinyin info")
    
    pinyin_to_chars = defaultdict(list)
    for char, initial, final, tone in chars_with_pinyin:
        key = (initial, final, tone)
        pinyin_to_chars[key].append(char)
    
    final_tone_to_chars = defaultdict(list)
    for char, initial, final, tone in chars_with_pinyin:
        key = (final, tone)
        final_tone_to_chars[key].append((char, initial))
    
    initial_tone_to_chars = defaultdict(list)
    for char, initial, final, tone in chars_with_pinyin:
        key = (initial, tone)
        initial_tone_to_chars[key].append((char, final))
    
    initial_final_to_chars = defaultdict(list)
    for char, initial, final, tone in chars_with_pinyin:
        key = (initial, final)
        initial_final_to_chars[key].append((char, tone))
    
    all_chars = [char for char, _, _, _ in chars_with_pinyin]
    
    results = []
    seen = set()
    
    def add_sentence(sentence):
        if sentence not in seen:
            seen.add(sentence)
            results.append(sentence)
    
    target_counts = {
        'initial_diff': 10000,
        'final_diff': 10000,
        'tone_diff': 10000,
        'completely_diff': 30000,
    }
    
    current_counts = {k: 0 for k in target_counts}
    
    print("Generating initial-different samples...")
    for (final, tone), char_initial_list in final_tone_to_chars.items():
        if len(char_initial_list) < 2:
            continue
        
        initial_groups = defaultdict(list)
        for char, initial in char_initial_list:
            initial_groups[initial].append(char)
        
        initials = list(initial_groups.keys())
        if len(initials) < 2:
            continue
        
        while current_counts['initial_diff'] < target_counts['initial_diff']:
            i1, i2 = random.sample(initials, 2)
            chars1 = initial_groups[i1]
            chars2 = initial_groups[i2]
            if chars1 and chars2:
                char1 = random.choice(chars1)
                char2 = random.choice(chars2)
                if char1 != char2:
                    sentence = f"“{char1}”和“{char2}”的韵母和声调相同，但声母不同。"
                    add_sentence(sentence)
                    current_counts['initial_diff'] += 1
                    if current_counts['initial_diff'] >= target_counts['initial_diff']:
                        break
    
    print("Generating final-different samples...")
    for (initial, tone), char_final_list in initial_tone_to_chars.items():
        if len(char_final_list) < 2:
            continue
        
        final_groups = defaultdict(list)
        for char, final in char_final_list:
            final_groups[final].append(char)
        
        finals = list(final_groups.keys())
        if len(finals) < 2:
            continue
        
        while current_counts['final_diff'] < target_counts['final_diff']:
            f1, f2 = random.sample(finals, 2)
            chars1 = final_groups[f1]
            chars2 = final_groups[f2]
            if chars1 and chars2:
                char1 = random.choice(chars1)
                char2 = random.choice(chars2)
                if char1 != char2:
                    sentence = f"“{char1}”和“{char2}”的声母和声调相同，但韵母不同。"
                    add_sentence(sentence)
                    current_counts['final_diff'] += 1
                    if current_counts['final_diff'] >= target_counts['final_diff']:
                        break
    
    print("Generating tone-different samples...")
    for (initial, final), char_tone_list in initial_final_to_chars.items():
        if len(char_tone_list) < 2:
            continue
        
        tone_groups = defaultdict(list)
        for char, tone in char_tone_list:
            tone_groups[tone].append(char)
        
        tones = list(tone_groups.keys())
        if len(tones) < 2:
            continue
        
        while current_counts['tone_diff'] < target_counts['tone_diff']:
            t1, t2 = random.sample(tones, 2)
            chars1 = tone_groups[t1]
            chars2 = tone_groups[t2]
            if chars1 and chars2:
                char1 = random.choice(chars1)
                char2 = random.choice(chars2)
                if char1 != char2:
                    sentence = f"“{char1}”和“{char2}”的声母和韵母相同，但声调不同。"
                    add_sentence(sentence)
                    current_counts['tone_diff'] += 1
                    if current_counts['tone_diff'] >= target_counts['tone_diff']:
                        break
    
    print("Generating completely-different samples...")
    pinyin_keys = list(pinyin_to_chars.keys())
    
    while current_counts['completely_diff'] < target_counts['completely_diff']:
        key1, key2 = random.sample(pinyin_keys, 2)
        initial1, final1, tone1 = key1
        initial2, final2, tone2 = key2
        
        diff_count = 0
        if initial1 != initial2:
            diff_count += 1
        if final1 != final2:
            diff_count += 1
        if tone1 != tone2:
            diff_count += 1
        
        if diff_count >= 2:
            chars1 = pinyin_to_chars[key1]
            chars2 = pinyin_to_chars[key2]
            char1 = random.choice(chars1)
            char2 = random.choice(chars2)
            if char1 != char2:
                if random.random() < 0.5:
                    sentence = f"“{char1}”和“{char2}”的声母、韵母和声调不完全相同。"
                else:
                    sentence = f"“{char1}”和“{char2}”不是同音字。"
                add_sentence(sentence)
                current_counts['completely_diff'] += 1
    
    print("Generating non-homophone judgment sentences...")
    non_homophone_count = 0
    
    while non_homophone_count < 10000:
        key1, key2 = random.sample(pinyin_keys, 2)
        if key1 != key2:
            char1 = random.choice(pinyin_to_chars[key1])
            char2 = random.choice(pinyin_to_chars[key2])
            if char1 != char2:
                sentence = f"“{char1}”和“{char2}”不是同音字。"
                add_sentence(sentence)
                non_homophone_count += 1
    
    random.shuffle(results)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for sentence in results:
            f.write(sentence + '\n')
    
    print("\n" + "="*50)
    print(f"总样本数: {len(results)}")
    print(f"声母不同数: {current_counts['initial_diff']}")
    print(f"韵母不同数: {current_counts['final_diff']}")
    print(f"声调不同数: {current_counts['tone_diff']}")
    print(f"完全不同数: {current_counts['completely_diff']}")
    print(f"同音字判断句数: 0")
    print(f"非同音字判断句数: {non_homophone_count}")
    print("="*50)
    
    print("\n样例输出:")
    for i, sample in enumerate(results[:10], 1):
        print(f"{i}. {sample}")

if __name__ == '__main__':
    main()