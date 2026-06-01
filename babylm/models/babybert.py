import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import AugmentedEmbedding, EncoderLayer


class BabyBERT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embeddings = AugmentedEmbedding(
            hidden_size=cfg.hidden_size,
            vocab_size=cfg.vocab_size,
            max_len=cfg.max_len,
            dropout=cfg.dropout,
            n_initial=cfg.n_initial,
            n_final=cfg.n_final,
            n_tone=cfg.n_tone,
            n_comp=cfg.n_comp,
            n_struct=cfg.n_struct,
            pinyin_embed_dim=cfg.pinyin_embed_dim,
            struct_embed_dim=cfg.struct_embed_dim,
            pad_id=cfg.pad_id,
        )
        self.layers = nn.ModuleList([
            EncoderLayer(cfg.hidden_size, cfg.num_heads, cfg.ffn_size, cfg.dropout)
            for _ in range(cfg.num_layers)
        ])

        self.mlm_dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.mlm_norm = nn.LayerNorm(cfg.hidden_size, eps=1e-12)
        self.mlm_out = nn.Linear(cfg.hidden_size, cfg.vocab_size)

        self.tlm_initial = nn.Linear(cfg.hidden_size, cfg.n_initial)
        self.tlm_final = nn.Linear(cfg.hidden_size, cfg.n_final)
        self.tlm_tone = nn.Linear(cfg.hidden_size, cfg.n_tone)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def get_mask(self, input_ids):
        return (input_ids == self.cfg.pad_id).float() * -10000.0

    def forward(self, input_ids, initial_ids, final_ids, tone_ids,
                radical_ids, phonetic_ids, struct_ids,
                mlm_labels=None,
                tlm_initial_labels=None, tlm_final_labels=None,
                tlm_tone_labels=None, lambda_tlm=0.3):
        x = self.embeddings(input_ids, initial_ids, final_ids, tone_ids,
                            radical_ids, phonetic_ids, struct_ids)
        mask = self.get_mask(input_ids)
        for layer in self.layers:
            x = layer(x, mask)

        h = self.mlm_norm(F.gelu(self.mlm_dense(x)))
        mlm_logits = self.mlm_out(h)

        mlm_loss = tlm_loss = torch.tensor(0.0, device=input_ids.device)

        if mlm_labels is not None:
            mlm_labels = mlm_labels.clone()
            mlm_labels[mlm_labels == self.cfg.unk_id] = -100
            mlm_loss = F.cross_entropy(
                mlm_logits.view(-1, self.cfg.vocab_size),
                mlm_labels.view(-1), ignore_index=-100)

        if tlm_initial_labels is not None:
            l1 = F.cross_entropy(self.tlm_initial(x).view(-1, self.cfg.n_initial),
                                 tlm_initial_labels.view(-1), ignore_index=-100)
            l2 = F.cross_entropy(self.tlm_final(x).view(-1, self.cfg.n_final),
                                 tlm_final_labels.view(-1), ignore_index=-100)
            l3 = F.cross_entropy(self.tlm_tone(x).view(-1, self.cfg.n_tone),
                                 tlm_tone_labels.view(-1), ignore_index=-100)
            tlm_loss = (l1 + l2 + l3) / 3

        loss = mlm_loss + lambda_tlm * tlm_loss
        return {'loss': loss, 'mlm_loss': mlm_loss, 'tlm_loss': tlm_loss,
                'logits': mlm_logits}

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
