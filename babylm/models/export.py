import json
import shutil
from pathlib import Path
from typing import Dict, Optional

import torch
from transformers import PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split

from .config import BabyBERTHFConfig
from .babybert_mlm import BabyBERTForMaskedLM
from babylm.constants import SPECIAL_TOKENS, PUNCT, STRUCT_TYPES


def build_lookup_tables(char_info: Dict, token2id: Dict) -> Dict:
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


def build_hf_tokenizer(token2id: Dict, output_dir: Path):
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


def export_hf_model(checkpoint_path: str, char_info_path: str, output_dir: str,
                    train_config_path: Optional[str] = None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(char_info_path, encoding='utf-8') as f:
        data = json.load(f)
    char_info = data['chars']

    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    train_cfg = ckpt['config']

    hanzi_list = list(char_info.keys())
    all_tokens = SPECIAL_TOKENS + hanzi_list + PUNCT
    seen, unique = set(), []
    for t in all_tokens:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    token2id = {t: i for i, t in enumerate(unique)}

    luts = build_lookup_tables(char_info, token2id)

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
        dropout=0.0,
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
        auto_map={'AutoModelForMaskedLM': 'modeling_babybertmlm.BabyBERTForMaskedLM'},
    )
    hf_cfg.save_pretrained(str(out))

    model = BabyBERTForMaskedLM(hf_cfg)
    state_dict = ckpt['model']
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Missing keys ({len(missing)}): {missing[:5]}...")
    if unexpected:
        print(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")

    model.save_pretrained(str(out))
    build_hf_tokenizer(token2id, out)

    this_file = Path(__file__).resolve()
    shutil.copy(this_file, out / 'modeling_babybertmlm.py')

    print(f"HF model exported to: {out.resolve()}")
    return str(out.resolve())
