import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AugmentedEmbedding(nn.Module):
    def __init__(self, hidden_size, vocab_size, max_len, dropout,
                 n_initial, n_final, n_tone, n_comp, n_struct,
                 pinyin_embed_dim=64, struct_embed_dim=32, pad_id=0):
        super().__init__()
        self.char_emb = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, hidden_size)

        d = pinyin_embed_dim
        self.initial_emb = nn.Embedding(n_initial, d)
        self.final_emb = nn.Embedding(n_final, d)
        self.tone_emb = nn.Embedding(n_tone, d)
        self.pinyin_proj = nn.Linear(d * 3, hidden_size, bias=False)

        s = struct_embed_dim
        self.radical_emb = nn.Embedding(n_comp, s)
        self.phonetic_emb = nn.Embedding(n_comp, s)
        self.struct_emb = nn.Embedding(n_struct, s)
        self.struct_proj = nn.Linear(s * 3, hidden_size, bias=False)

        self.norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

        for emb in [self.char_emb, self.pos_emb, self.initial_emb,
                    self.final_emb, self.tone_emb, self.radical_emb,
                    self.phonetic_emb, self.struct_emb]:
            nn.init.normal_(emb.weight, std=0.02)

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
    def __init__(self, hidden_size, num_heads, ffn_size, dropout):
        super().__init__()
        H, nh = hidden_size, num_heads
        self.q = nn.Linear(H, H)
        self.k = nn.Linear(H, H)
        self.v = nn.Linear(H, H)
        self.out = nn.Linear(H, H)
        self.ff1 = nn.Linear(H, ffn_size)
        self.ff2 = nn.Linear(ffn_size, H)
        self.norm1 = nn.LayerNorm(H, eps=1e-12)
        self.norm2 = nn.LayerNorm(H, eps=1e-12)
        self.drop = nn.Dropout(dropout)
        self.nh = nh
        self.hd = H // nh
        self.scale = math.sqrt(self.hd)

    def forward(self, x, mask=None):
        B, L, H = x.shape
        def split(t):
            return t.view(B, L, self.nh, self.hd).transpose(1, 2)
        Q, K, V = split(self.q(x)), split(self.k(x)), split(self.v(x))
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        if mask is not None:
            if mask.dim() == 2:
                scores = scores + mask[:, None, None, :]
            else:
                scores = scores + mask
        attn = self.drop(F.softmax(scores, dim=-1))
        out = (attn @ V).transpose(1, 2).contiguous().view(B, L, H)
        x = self.norm1(x + self.drop(self.out(out)))
        x = self.norm2(x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(x))))))
        return x
