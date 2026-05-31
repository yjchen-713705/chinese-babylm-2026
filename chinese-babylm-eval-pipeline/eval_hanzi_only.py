#!/usr/bin/env python
import json
import torch
from pathlib import Path
from transformers import BertTokenizer, BertForMaskedLM
import torch.nn.functional as F

def calculate_perplexity(model, tokenizer, text, device):
    """计算句子的困惑度"""
    model.eval()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss
    
    return torch.exp(loss).item()

def evaluate_dataset(model, tokenizer, dataset_path, device, dataset_name):
    """评测数据集"""
    print(f"\n📊 Evaluating {dataset_name}...")
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]
    
    correct = 0
    total = len(data)
    
    for i, item in enumerate(data):
        sent_good = item['sentence_good']
        sent_bad = item['sentence_bad']
        
        try:
            ppl_good = calculate_perplexity(model, tokenizer, sent_good, device)
            ppl_bad = calculate_perplexity(model, tokenizer, sent_bad, device)
            
            if ppl_good < ppl_bad:
                correct += 1
            
            if (i + 1) % 100 == 0:
                print(f"  Progress: {i+1}/{total} ({(i+1)/total*100:.1f}%), Accuracy: {correct/(i+1)*100:.2f}%")
                
        except Exception as e:
            print(f"  Error on item {i}: {e}")
            continue
    
    accuracy = correct / total * 100
    return accuracy, correct, total

def main():
    # 路径配置
    model_path = "/home/yijing_chen/xulab/chinese-babylm-2026/outputs/hf_model/test/"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"🚀 Starting Hanzi Evaluation")
    print(f"📁 Model path: {model_path}")
    print(f"💻 Device: {device}")
    print("="*60)
    
    # 加载 tokenizer
    print("📝 Loading tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(model_path)
    
    # 加载模型
    print("🤖 Loading model...")
    model = BertForMaskedLM.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ Model loaded: {total_params:,} parameters")
    
    # 评测结果存储
    results = {}
    
    # 评测汉字结构
    structure_path = Path("evaluation_data/full_eval/hanzi_structure/hanzi_structure.jsonl")
    if structure_path.exists():
        acc, correct, total = evaluate_dataset(model, tokenizer, str(structure_path), device, "Hanzi Structure")
        results['hanzi_structure'] = {'accuracy': acc/100, 'correct': correct, 'total': total}
        print(f"✅ Hanzi Structure Accuracy: {acc:.2f}% ({correct}/{total})")
    else:
        print(f"❌ File not found: {structure_path}")
    
    # 评测汉字拼音
    pinyin_path = Path("evaluation_data/full_eval/hanzi_pinyin/hanzi_pinyin.jsonl")
    if pinyin_path.exists():
        acc, correct, total = evaluate_dataset(model, tokenizer, str(pinyin_path), device, "Hanzi Pinyin")
        results['hanzi_pinyin'] = {'accuracy': acc/100, 'correct': correct, 'total': total}
        print(f"✅ Hanzi Pinyin Accuracy: {acc:.2f}% ({correct}/{total})")
    else:
        print(f"❌ File not found: {pinyin_path}")
    
    # 保存结果
    output_file = "hanzi_eval_results.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 Results saved to: {output_file}")
    print("\n📊 Summary:")
    print("="*60)
    for task, metrics in results.items():
        print(f"{task:20s}: {metrics['accuracy']*100:6.2f}% ({metrics['correct']}/{metrics['total']})")
    
    # 显示提交格式
    print("\n📤 Leaderboard submission format:")
    submission = {task: {"accuracy": metrics['accuracy']} for task, metrics in results.items()}
    print(json.dumps(submission, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
