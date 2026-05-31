#!/usr/bin/env python3
"""
验证实验：MLM是否学会了拼音信息
核心问题：TLM loss下降 ≠ MLM学会拼音
"""

import json
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForMaskedLM


def load_model(model_path):
    """加载HF格式的预训练模型"""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForMaskedLM.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    
    return model, tokenizer


def get_mlm_topk(model, tokenizer, sentence, k=20):
    """获取MLM预测的top-k结果"""
    # 编码句子
    inputs = tokenizer(sentence, return_tensors='pt')
    input_ids = inputs['input_ids']
    attention_mask = inputs.get('attention_mask')
    
    # 找到[MASK]的位置
    mask_idx = (input_ids == tokenizer.mask_token_id).nonzero()[:, 1][0].item()
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        mask_logits = logits[0, mask_idx]
        probs = F.softmax(mask_logits, dim=-1)
        topk_probs, topk_ids = torch.topk(probs, k=k)
    
    # 转换为字符和概率
    results = []
    for i in range(k):
        char_id = topk_ids[i].item()
        prob = topk_probs[i].item()
        char = tokenizer.decode([char_id])
        results.append((char, prob))
    
    return results, mask_idx


def get_homophones(char, char_info):
    """获取某个字符的同音字（声母、韵母相同，声调可以不同）"""
    if char not in char_info:
        return []
    
    target_initial = char_info[char]['initial']
    target_final = char_info[char]['final']
    
    homophones = []
    for c, info in char_info.items():
        if info['initial'] == target_initial and info['final'] == target_final:
            homophones.append(c)
    
    return sorted(homophones)


def main():
    # 配置
    model_path = "/home/yijing_chen/xulab/chinese-babylm-2026/outputs/hf_model/0530_discriminativePinyin_bs8_ep1"
    char_info_path = "/home/yijing_chen/xulab/chinese-babylm-2026/outputs/hf_model/0530_discriminativePinyin_bs8_ep1/char_info.json"
    
    print("=== 加载模型 ===")
    model, tokenizer = load_model(model_path)
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")
    
    # 加载字符信息
    with open(char_info_path, 'r', encoding='utf-8') as f:
        char_info = json.load(f)['chars']
    
    # 测试案例
    test_cases = [
        {
            'name': '帮的同音字',
            'sentence': '“帮”和“[MASK]”的声母、韵母和声调完全相同。',
            'target_char': '帮'
        },
        {
            'name': '清的同音字',
            'sentence': '“清”和“[MASK]”的声母、韵母和声调完全相同。',
            'target_char': '清'
        },
        {
            'name': '妈组同音字',
            'sentence': '“妈”和“[MASK]”的声母、韵母和声调完全相同。',
            'target_char': '妈'
        },
        {
            'name': '生组同音字',
            'sentence': '“生”和“[MASK]”的声母、韵母和声调完全相同。',
            'target_char': '生'
        },
    ]
    
    print("\n=== 验证MLM是否学会拼音 ===")
    print("测试策略：构造句子，让MLM预测[MASK]位置")
    print("预期：Top-20中应该包含同音字\n")
    
    for case in test_cases:
        print(f"【{case['name']}】")
        print(f"测试句子: {case['sentence']}")
        
        # 获取同音字列表
        homophones = get_homophones(case['target_char'], char_info)
        print(f"同音字列表: {homophones}")
        
        # 获取MLM预测
        results, mask_idx = get_mlm_topk(model, tokenizer, case['sentence'], k=20)
        
        print("MLM Top-20预测:")
        homophones_in_topk = []
        for i, (char, prob) in enumerate(results):
            is_homo = char in homophones
            if is_homo:
                homophones_in_topk.append(char)
            mark = '★' if is_homo else ' '
            print(f"  {i+1:2d}. {char} ({prob:.4f}) {mark}")
        
        # 统计
        print(f"\n同音字命中数: {len(homophones_in_topk)}/{len(homophones)}")
        print(f"Top-20中同音字比例: {len(homophones_in_topk)}/20 ({len(homophones_in_topk)/20*100:.1f}%)")
        
        if len(homophones_in_topk) == 0:
            print("❌ 警告：Top-20中没有同音字！")
            print("   这说明拼音信息可能没有进入MLM的预测空间。")
        elif len(homophones_in_topk) < 5:
            print("⚠️ 注意：Top-20中同音字较少。")
            print("   拼音信息可能部分进入了MLM空间。")
        else:
            print("✅ 良好：Top-20中有较多同音字。")
            print("   拼音信息成功进入了MLM空间。")
        
        print()


if __name__ == '__main__':
    main()