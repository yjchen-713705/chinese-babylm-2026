"""
HuggingFace 适配层
==================
把训练好的 BabyBERT checkpoint 包装成 AutoModelForMaskedLM 可加载的格式。

运行后生成一个 hf_model/ 目录，包含：
  config.json          ← HuggingFace PretrainedConfig
  tokenizer.json       ← HuggingFace PretrainedTokenizer（快速版）
  tokenizer_config.json
  special_tokens_map.json
  modeling_babybertmlm.py ← 自定义模型代码（trust_remote_code=True）
  pytorch_model.bin    ← 权重

用法：
    python export_hf.py \
        --checkpoint checkpoints/best.pt \
        --char_info char_info.json \
        --output_dir ./hf_model

评测：
    bash eval_zero_shot.sh ./hf_model mlm
"""

import os
import json
import math
import shutil
import argparse
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import PretrainedConfig, PreTrainedModel
from transformers import PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from tokenizers import AddedToken


# ══════════════════════════════════════════════
# 1. Config
# ══════════════════════════════════════════════

class BabyBERTHFConfig(PretrainedConfig):
    model_type = "babybertmlm"

    def __init__(
        self,
        vocab_size=11200,
        n_initial=24,
        n_final=36,
        n_tone=5,
        n_comp=2006,
        n_struct=14,
        hidden_size=256,
        num_layers=4,
        num_heads=4,
        ffn_size=1024,
        max_len=64,
        dropout=0.1,
        pinyin_embed_dim=64,
        struct_embed_dim=32,
        pad_token_id=0,
        # 查找表（char -> pinyin/struct ids），序列化为列表
        char_initial_ids=None,   # List[int], 长度=vocab_size
        char_final_ids=None,
        char_tone_ids=None,
        char_radical_ids=None,
        char_phonetic_ids=None,
        char_struct_ids=None,
        **kwargs,
    ):
        super().__init__(pad_token_id=pad_token_id, **kwargs)
        self.vocab_size = vocab_size
        self.n_initial = n_initial
        self.n_final = n_final
        self.n_tone = n_tone
        self.n_comp = n_comp
        self.n_struct = n_struct
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ffn_size = ffn_size
        self.max_len = max_len
        self.dropout = dropout
        self.pinyin_embed_dim = pinyin_embed_dim
        self.struct_embed_dim = struct_embed_dim
        # 查找表
        self.char_initial_ids  = char_initial_ids  or []
        self.char_final_ids    = char_final_ids    or []
        self.char_tone_ids     = char_tone_ids     or []
        self.char_radical_ids  = char_radical_ids  or []
        self.char_phonetic_ids = char_phonetic_ids or []
        self.char_struct_ids   = char_struct_ids   or []


# ══════════════════════════════════════════════
# 2. 模型（含内部查表）
# ══════════════════════════════════════════════

STRUCT_TYPES = ['原子','左右','上下','左中右','上中下','包围',
                '上三包围','下三包围','左三包围','左上包围',
                '右上包围','左下包围','交叉','未知']


class AugmentedEmbedding(nn.Module):
    def __init__(self, cfg: BabyBERTHFConfig):
        super().__init__()
        self.char_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.pos_emb  = nn.Embedding(cfg.max_len, cfg.hidden_size)

        d = cfg.pinyin_embed_dim
        self.initial_emb = nn.Embedding(cfg.n_initial, d)
        self.final_emb   = nn.Embedding(cfg.n_final,   d)
        self.tone_emb    = nn.Embedding(cfg.n_tone,    d)
        self.pinyin_proj = nn.Linear(d * 3, cfg.hidden_size, bias=False)

        s = cfg.struct_embed_dim
        self.radical_emb  = nn.Embedding(cfg.n_comp,  s)
        self.phonetic_emb = nn.Embedding(cfg.n_comp,  s)
        self.struct_emb   = nn.Embedding(cfg.n_struct, s)
        self.struct_proj  = nn.Linear(s * 3, cfg.hidden_size, bias=False)

        self.norm    = nn.LayerNorm(cfg.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, input_ids, initial_ids, final_ids, tone_ids,
                radical_ids, phonetic_ids, struct_ids):
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
        x = self.char_emb(input_ids) + self.pos_emb(pos)
        py = torch.cat([self.initial_emb(initial_ids),
                        self.final_emb(final_ids),
                        self.tone_emb(tone_ids)], dim=-1)
        x = x + self.pinyin_proj(py)
        st = torch.cat([self.radical_emb(radical_ids),
                        self.phonetic_emb(phonetic_ids),
                        self.struct_emb(struct_ids)], dim=-1)
        x = x + self.struct_proj(st)
        return self.dropout(self.norm(x))


class EncoderLayer(nn.Module):
    def __init__(self, cfg: BabyBERTHFConfig):
        super().__init__()
        H, nh = cfg.hidden_size, cfg.num_heads
        self.q = nn.Linear(H, H); self.k = nn.Linear(H, H); self.v = nn.Linear(H, H)
        self.out = nn.Linear(H, H)
        self.ff1 = nn.Linear(H, cfg.ffn_size)
        self.ff2 = nn.Linear(cfg.ffn_size, H)
        self.norm1 = nn.LayerNorm(H, eps=1e-12)
        self.norm2 = nn.LayerNorm(H, eps=1e-12)
        self.drop  = nn.Dropout(cfg.dropout)
        self.nh = nh; self.hd = H // nh
        self.scale = math.sqrt(self.hd)

    def forward(self, x, mask=None):
        B, L, H = x.shape
        def split(t):
            return t.view(B, L, self.nh, self.hd).transpose(1, 2)
        Q, K, V = split(self.q(x)), split(self.k(x)), split(self.v(x))
        scores = torch.matmul(Q, K.transpose(-2,-1)) / self.scale
        if mask is not None:
            scores = scores + mask
        attn = self.drop(F.softmax(scores, dim=-1))
        out = (attn @ V).transpose(1,2).contiguous().view(B, L, H)
        x = self.norm1(x + self.drop(self.out(out)))
        x = self.norm2(x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(x))))))
        return x


class BabyBERTForMaskedLM(PreTrainedModel):
    """
    HuggingFace 兼容的 BabyBERT MLM 模型。

    关键特性：
    - forward() 只需要 input_ids + attention_mask（标准 HF 接口）
    - 拼音/部件 ids 从内部查找表（register_buffer）自动获取
    - 返回带 logits key 的 ModelOutput
    """
    config_class = BabyBERTHFConfig

    def __init__(self, config: BabyBERTHFConfig):
        super().__init__(config)

        self.embeddings = AugmentedEmbedding(config)
        self.layers = nn.ModuleList([EncoderLayer(config) for _ in range(config.num_layers)])

        self.mlm_dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.mlm_norm  = nn.LayerNorm(config.hidden_size, eps=1e-12)
        self.mlm_out   = nn.Linear(config.hidden_size, config.vocab_size)

        # 查找表：shape (vocab_size,)，每个 token id 对应的拼音/部件 id
        # 用 register_buffer 保证随模型保存/加载，且不参与梯度
        V = config.vocab_size
        self.register_buffer('lut_initial',  torch.zeros(V, dtype=torch.long))
        self.register_buffer('lut_final',    torch.zeros(V, dtype=torch.long))
        self.register_buffer('lut_tone',     torch.zeros(V, dtype=torch.long))
        self.register_buffer('lut_radical',  torch.zeros(V, dtype=torch.long))
        self.register_buffer('lut_phonetic', torch.zeros(V, dtype=torch.long))
        self.register_buffer('lut_struct',   torch.zeros(V, dtype=torch.long))

        # 从 config 加载查找表
        if config.char_initial_ids:
            self.lut_initial[:len(config.char_initial_ids)] = torch.tensor(
                config.char_initial_ids, dtype=torch.long)
        if config.char_final_ids:
            self.lut_final[:len(config.char_final_ids)] = torch.tensor(
                config.char_final_ids, dtype=torch.long)
        if config.char_tone_ids:
            self.lut_tone[:len(config.char_tone_ids)] = torch.tensor(
                config.char_tone_ids, dtype=torch.long)
        if config.char_radical_ids:
            self.lut_radical[:len(config.char_radical_ids)] = torch.tensor(
                config.char_radical_ids, dtype=torch.long)
        if config.char_phonetic_ids:
            self.lut_phonetic[:len(config.char_phonetic_ids)] = torch.tensor(
                config.char_phonetic_ids, dtype=torch.long)
        if config.char_struct_ids:
            self.lut_struct[:len(config.char_struct_ids)] = torch.tensor(
                config.char_struct_ids, dtype=torch.long)

        self.post_init()

    def _lookup(self, input_ids: torch.Tensor):
        """根据 input_ids 自动查表，返回所有辅助 id"""
        return (
            self.lut_initial[input_ids],
            self.lut_final[input_ids],
            self.lut_tone[input_ids],
            self.lut_radical[input_ids],
            self.lut_phonetic[input_ids],
            self.lut_struct[input_ids],
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        # 自动查表
        initial_ids, final_ids, tone_ids, radical_ids, phonetic_ids, struct_ids = \
            self._lookup(input_ids)

        # attention mask → additive bias
        attn_bias = None
        if attention_mask is not None:
            # (B, L) → (B, 1, 1, L)，pad 位置设为 -10000
            attn_bias = (1.0 - attention_mask.float()).unsqueeze(1).unsqueeze(2) * -10000.0

        # Embedding
        x = self.embeddings(input_ids, initial_ids, final_ids, tone_ids,
                            radical_ids, phonetic_ids, struct_ids)

        # Encoder
        for layer in self.layers:
            x = layer(x, attn_bias)

        # MLM head
        h = self.mlm_norm(F.gelu(self.mlm_dense(x)))
        logits = self.mlm_out(h)

        # Loss（评测时不需要，但训练接口要支持）
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                labels.view(-1), ignore_index=-100)

        # 返回标准 HF 格式（dict-like，有 logits key）
        from transformers.modeling_outputs import MaskedLMOutput
        return MaskedLMOutput(loss=loss, logits=logits)


# ══════════════════════════════════════════════
# 3. 导出函数
# ══════════════════════════════════════════════

SPECIAL_TOKENS = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']
PUNCT = list('，。！？、；：""''（）【】《》…—～·')
STRUCT_TYPES_LIST = ['原子','左右','上下','左中右','上中下','包围',
                     '上三包围','下三包围','左三包围','左上包围',
                     '右上包围','左下包围','交叉','未知']


def build_lookup_tables(char_info: Dict, token2id: Dict) -> Dict:
    """为每个 token id 建立拼音/部件 id 的查找表"""

    all_initials = sorted(set(v['initial'] for v in char_info.values()))
    all_finals   = sorted(set(v['final']   for v in char_info.values()))
    initial2id   = {s: i for i, s in enumerate(all_initials)}
    final2id     = {s: i for i, s in enumerate(all_finals)}
    tone2id      = {'0':0,'1':1,'2':2,'3':3,'4':4}

    comp_vocab = sorted(set(
        v.get('radical','') for v in char_info.values()
    ) | set(
        v.get('phonetic','') for v in char_info.values()
    ) - {''})
    comp2id  = {c: i+1 for i, c in enumerate(comp_vocab)}  # 0=UNK
    struct2id = {s: i for i, s in enumerate(STRUCT_TYPES_LIST)}

    V = len(token2id)
    lut_initial  = [0] * V
    lut_final    = [0] * V
    lut_tone     = [0] * V
    lut_radical  = [0] * V
    lut_phonetic = [0] * V
    lut_struct   = [0] * V

    for char, info in char_info.items():
        tid = token2id.get(char)
        if tid is None:
            continue
        lut_initial[tid]  = initial2id.get(info['initial'], 0)
        lut_final[tid]    = final2id.get(info['final'], 0)
        lut_tone[tid]     = tone2id.get(info['tone'], 0)
        lut_radical[tid]  = comp2id.get(info.get('radical',''), 0)
        lut_phonetic[tid] = comp2id.get(info.get('phonetic',''), 0)
        lut_struct[tid]   = struct2id.get(info.get('struct','未知'), struct2id['未知'])

    return {
        'initial': lut_initial, 'final': lut_final, 'tone': lut_tone,
        'radical': lut_radical, 'phonetic': lut_phonetic, 'struct': lut_struct,
        'n_initial': len(all_initials), 'n_final': len(all_finals),
        'n_comp': len(comp_vocab) + 1, 'n_struct': len(STRUCT_TYPES_LIST),
    }


def build_hf_tokenizer(token2id: Dict, output_dir: Path):
    """构建 HuggingFace PreTrainedTokenizerFast"""

    # 用 WordLevel 模型（每个字符一个 token）
    tokenizer_obj = Tokenizer(WordLevel(vocab=token2id, unk_token='[UNK]'))
    # 按字符切分（不做任何预处理）
    tokenizer_obj.pre_tokenizer = Split(pattern='', behavior='isolated')

    # 保存底层 tokenizer
    tokenizer_obj.save(str(output_dir / 'tokenizer_base.json'))

    # 包装成 PreTrainedTokenizerFast
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_obj,
        unk_token='[UNK]',
        pad_token='[PAD]',
        cls_token='[CLS]',
        sep_token='[SEP]',
        mask_token='[MASK]',
    )
    fast_tok.save_pretrained(str(output_dir))
    # 清理临时文件
    (output_dir / 'tokenizer_base.json').unlink(missing_ok=True)

    return fast_tok


def export(checkpoint_path: str, char_info_path: str, output_dir: str,
           train_config_path: Optional[str] = None):

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 加载 char_info
    print("加载 char_info.json...")
    with open(char_info_path, encoding='utf-8') as f:
        data = json.load(f)
    char_info = data['chars']

    # 加载 checkpoint
    print(f"加载 checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    train_cfg = ckpt['config']

    # 重建 token2id（和训练时完全一致）
    hanzi_list = list(char_info.keys())
    all_tokens = SPECIAL_TOKENS + hanzi_list + PUNCT
    seen, unique = set(), []
    for t in all_tokens:
        if t not in seen:
            seen.add(t); unique.append(t)
    token2id = {t: i for i, t in enumerate(unique)}
    print(f"词表大小: {len(token2id)}")

    # 建查找表
    print("建立拼音/部件查找表...")
    luts = build_lookup_tables(char_info, token2id)

    # 构建 HF config
    hf_cfg = BabyBERTHFConfig(
        vocab_size        = len(token2id),
        n_initial         = luts['n_initial'],
        n_final           = luts['n_final'],
        n_tone            = 5,
        n_comp            = train_cfg.get('n_comp', luts['n_comp']),
        n_struct          = luts['n_struct'],
        hidden_size       = train_cfg.get('hidden_size', 256),
        num_layers        = train_cfg.get('num_layers', 4),
        num_heads         = train_cfg.get('num_heads', 4),
        ffn_size          = train_cfg.get('ffn_size', 1024),
        max_len           = train_cfg.get('max_len', 64),
        dropout           = 0.0,  # 评测时关 dropout
        pinyin_embed_dim  = train_cfg.get('pinyin_embed_dim', 64),
        struct_embed_dim  = train_cfg.get('struct_embed_dim', 32),
        pad_token_id      = token2id['[PAD]'],
        char_initial_ids  = luts['initial'],
        char_final_ids    = luts['final'],
        char_tone_ids     = luts['tone'],
        char_radical_ids  = luts['radical'],
        char_phonetic_ids = luts['phonetic'],
        char_struct_ids   = luts['struct'],
        # HF 必要字段
        architectures     = ['BabyBERTForMaskedLM'],
        auto_map          = {'AutoModelForMaskedLM': 'modeling_babybertmlm.BabyBERTForMaskedLM'},
    )
    hf_cfg.save_pretrained(str(out))

    # 构建模型并加载权重
    print("构建模型并加载权重...")
    model = BabyBERTForMaskedLM(hf_cfg)

    # 加载训练时的权重（key 名称可能不完全一致，做一次映射）
    state_dict = ckpt['model']
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  缺少的 key（{len(missing)}）: {missing[:5]}...")
    if unexpected:
        print(f"  多余的 key（{len(unexpected)}）: {unexpected[:5]}...")

    # 保存权重
    model.save_pretrained(str(out))
    print(f"模型权重已保存")

    # 保存 HF tokenizer
    print("保存 tokenizer...")
    build_hf_tokenizer(token2id, out)

    # 复制本文件到输出目录（trust_remote_code 需要）
    shutil.copy(__file__, out / 'modeling_babybertmlm.py')

    print(f"\n导出完成！输出目录: {out.resolve()}")
    print(f"评测命令：")
    print(f"  bash eval_zero_shot.sh {out.resolve()} mlm")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',  required=True, help='checkpoints/best.pt')
    parser.add_argument('--char_info',   required=True, help='char_info.json')
    parser.add_argument('--output_dir',  default='./hf_model')
    args = parser.parse_args()
    export(args.checkpoint, args.char_info, args.output_dir)


if __name__ == '__main__':
    main()
