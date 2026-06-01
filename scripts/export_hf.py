#!/usr/bin/env python3
import json
import shutil
import argparse
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split

from babylm.models.config import BabyBERTHFConfig
from babylm.models.babybert_mlm import BabyBERTForMaskedLM
from babylm.models.components import AugmentedEmbedding, EncoderLayer
from babylm.constants import SPECIAL_TOKENS, PUNCT, STRUCT_TYPES


def build_lookup_tables(char_info: dict, token2id: dict) -> dict:
    all_initials = sorted(set(v['initial'] for v in char_info.values()))
    all_finals = sorted(set(v['final'] for v in char_info.values()))
    initial2id = {s: i for i, s in enumerate(all_initials)}
    final2id = {s: i for i, s in enumerate(all_finals)}
    tone2id = {'0': 0, '1': 1, '2': 2, '3': 3, '4': 4}

    comp_vocab = sorted(set(
        v.get('radical', '') for v in char_info.values()
    ) | set(
        v.get('phonetic', '') for v in char_info.values()
    ) - {''})
    comp2id = {c: i + 1 for i, c in enumerate(comp_vocab)}
    struct2id = {s: i for i, s in enumerate(STRUCT_TYPES)}

    V = len(token2id)
    lut_initial = [0] * V
    lut_final = [0] * V
    lut_tone = [0] * V
    lut_radical = [0] * V
    lut_phonetic = [0] * V
    lut_struct = [0] * V

    for char, info in char_info.items():
        tid = token2id.get(char)
        if tid is None:
            continue
        lut_initial[tid] = initial2id.get(info['initial'], 0)
        lut_final[tid] = final2id.get(info['final'], 0)
        lut_tone[tid] = tone2id.get(info['tone'], 0)
        lut_radical[tid] = comp2id.get(info.get('radical', ''), 0)
        lut_phonetic[tid] = comp2id.get(info.get('phonetic', ''), 0)
        lut_struct[tid] = struct2id.get(info.get('struct', '未知'), struct2id['未知'])

    return {
        'initial': lut_initial, 'final': lut_final, 'tone': lut_tone,
        'radical': lut_radical, 'phonetic': lut_phonetic, 'struct': lut_struct,
        'n_initial': len(all_initials), 'n_final': len(all_finals),
        'n_comp': len(comp_vocab) + 1, 'n_struct': len(STRUCT_TYPES),
    }


def build_hf_tokenizer(token2id: dict, output_dir: Path):
    tokenizer_obj = Tokenizer(WordLevel(vocab=token2id, unk_token='[UNK]'))
    tokenizer_obj.pre_tokenizer = Split(pattern='', behavior='isolated')
    tokenizer_obj.save(str(output_dir / 'tokenizer_base.json'))

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_obj,
        unk_token='[UNK]',
        pad_token='[PAD]',
        cls_token='[CLS]',
        sep_token='[SEP]',
        mask_token='[MASK]',
    )
    fast_tok.save_pretrained(str(output_dir))
    (output_dir / 'tokenizer_base.json').unlink(missing_ok=True)
    return fast_tok


def export_hf_model(checkpoint_dir: str, char_info_path: str, output_dir: str):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load char_info
    with open(char_info_path, encoding='utf-8') as f:
        data = json.load(f)
    char_info = data['chars']

    # Load checkpoint and config
    checkpoint_file = Path(checkpoint_dir) / 'best.pt'
    print(f"Loading checkpoint: {checkpoint_file}")
    ckpt = torch.load(checkpoint_file, map_location='cpu', weights_only=True)
    
    config_file = Path(checkpoint_dir) / 'config.json'
    print(f"Loading config: {config_file}")
    with open(config_file, encoding='utf-8') as f:
        train_cfg = json.load(f)

    # Build vocabulary
    hanzi_list = list(char_info.keys())
    all_tokens = SPECIAL_TOKENS + hanzi_list + PUNCT
    seen, unique = set(), []
    for t in all_tokens:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    token2id = {t: i for i, t in enumerate(unique)}

    # Build lookup tables
    luts = build_lookup_tables(char_info, token2id)

    # Create HF config
    hf_cfg = BabyBERTHFConfig(
        vocab_size=len(token2id),
        n_initial=luts['n_initial'],
        n_final=luts['n_final'],
        n_tone=5,
        n_comp=train_cfg.get('n_comp', luts['n_comp']),
        n_struct=luts['n_struct'],
        hidden_size=train_cfg.get('hidden_size', 256),
        num_layers=train_cfg.get('num_layers', 4),
        num_heads=train_cfg.get('num_heads', 4),
        ffn_size=train_cfg.get('ffn_size', 1024),
        max_len=train_cfg.get('max_len', 64),
        dropout=train_cfg.get('dropout', 0.0),
        pinyin_embed_dim=train_cfg.get('pinyin_embed_dim', 64),
        struct_embed_dim=train_cfg.get('struct_embed_dim', 32),
        pad_token_id=token2id['[PAD]'],
        unk_token_id=token2id['[UNK]'],
        char_initial_ids=luts['initial'],
        char_final_ids=luts['final'],
        char_tone_ids=luts['tone'],
        char_radical_ids=luts['radical'],
        char_phonetic_ids=luts['phonetic'],
        char_struct_ids=luts['struct'],
        architectures=['BabyBERTForMaskedLM'],
        auto_map={
            "AutoConfig": "configuration_babybertmlm.BabyBERTHFConfig",
            "AutoModelForMaskedLM": "modeling_babybertmlm.BabyBERTForMaskedLM"
        },
        model_type='babybertmlm'
    )
    hf_cfg.save_pretrained(str(out))
    print(f"Config saved to {out / 'config.json'}")

    # Create and load model
    model = BabyBERTForMaskedLM(hf_cfg)
    
    state_dict = ckpt.get('model', ckpt)
    if 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Missing keys ({len(missing)}): {missing[:5]}...")
    if unexpected:
        print(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")

    model.save_pretrained(str(out))
    print(f"Model weights saved to {out / 'pytorch_model.bin'}")

    # Build tokenizer
    build_hf_tokenizer(token2id, out)
    print(f"Tokenizer saved to {out}")

    # Copy model definition files
    import inspect
    modeling_source = inspect.getfile(BabyBERTForMaskedLM)
    config_source = inspect.getfile(BabyBERTHFConfig)
    components_source = inspect.getfile(AugmentedEmbedding)
    
    shutil.copy2(modeling_source, out / 'modeling_babybertmlm.py')
    shutil.copy2(config_source, out / 'configuration_babybertmlm.py')
    shutil.copy2(components_source, out / 'components.py')
    
    # Copy config.py which is referenced by modeling_babybertmlm.py via relative import
    from babylm.models import config as config_module
    config_module_source = inspect.getfile(config_module)
    shutil.copy2(config_module_source, out / 'config.py')
    
    # Copy constants.py which might be needed
    from babylm import constants as constants_module
    constants_module_source = inspect.getfile(constants_module)
    shutil.copy2(constants_module_source, out / 'constants.py')
    
    # Create __init__.py
    with open(out / '__init__.py', 'w', encoding='utf-8') as f:
        f.write("from .configuration_babybertmlm import BabyBERTHFConfig\n")
        f.write("from .modeling_babybertmlm import BabyBERTForMaskedLM\n")
    
    # Copy char_info.json for reference
    shutil.copy2(char_info_path, out / 'char_info.json')
    print(f"char_info.json copied")

    print(f"\n✅ Export completed! Model saved to: {out.resolve()}")
    print(f"\n📦 Test loading with:")
    print(f"   from transformers import AutoModelForMaskedLM")
    print(f"   model = AutoModelForMaskedLM.from_pretrained('{out.resolve()}', trust_remote_code=True)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export BabyBERT checkpoint to HuggingFace format')
    parser.add_argument('--checkpoint_dir', required=True, 
                        help='Path to checkpoint directory (containing config.json and best.pt)')
    parser.add_argument('--char_info', required=True, help='Path to char_info.json')
    parser.add_argument('--output_dir', default='./outputs/hf_model', help='Output directory')
    args = parser.parse_args()
    
    export_hf_model(args.checkpoint_dir, args.char_info, args.output_dir)
