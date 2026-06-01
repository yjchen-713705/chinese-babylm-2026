import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import MaskedLMOutput

from .components import AugmentedEmbedding, EncoderLayer
from .config import BabyBERTHFConfig


class BabyBERTForMaskedLM(PreTrainedModel):
    config_class = BabyBERTHFConfig
    _tied_weights_keys = {"mlm_out.weight": "embeddings.char_emb.weight"}

    def __init__(self, config: BabyBERTHFConfig):
        super().__init__(config)

        self.embeddings = AugmentedEmbedding(
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            max_len=config.max_len,
            dropout=config.dropout,
            n_initial=config.n_initial,
            n_final=config.n_final,
            n_tone=config.n_tone,
            n_comp=config.n_comp,
            n_struct=config.n_struct,
            pinyin_embed_dim=config.pinyin_embed_dim,
            struct_embed_dim=config.struct_embed_dim,
            pad_id=config.pad_token_id,
        )
        self.layers = nn.ModuleList([
            EncoderLayer(config.hidden_size, config.num_heads, config.ffn_size, config.dropout)
            for _ in range(config.num_layers)
        ])

        self.mlm_dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.mlm_norm = nn.LayerNorm(config.hidden_size, eps=1e-12)
        self.mlm_out = nn.Linear(config.hidden_size, config.vocab_size)

        V = config.vocab_size
        self.register_buffer('lut_initial',  torch.zeros(V, dtype=torch.long))
        self.register_buffer('lut_final',    torch.zeros(V, dtype=torch.long))
        self.register_buffer('lut_tone',     torch.zeros(V, dtype=torch.long))
        self.register_buffer('lut_radical',  torch.zeros(V, dtype=torch.long))
        self.register_buffer('lut_phonetic', torch.zeros(V, dtype=torch.long))
        self.register_buffer('lut_struct',   torch.zeros(V, dtype=torch.long))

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
        self.tie_weights()

    def get_input_embeddings(self):
        return self.embeddings.char_emb

    def set_input_embeddings(self, value):
        self.embeddings.char_emb = value

    def get_output_embeddings(self):
        return self.mlm_out

    def set_output_embeddings(self, new_embeddings):
        self.mlm_out = new_embeddings

    def tie_weights(self, *args, **kwargs):
        self.mlm_out.weight = self.embeddings.char_emb.weight

    def _lookup(self, input_ids: torch.Tensor):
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
        attention_mask=None,
        labels=None,
        **kwargs,
    ):
        initial_ids, final_ids, tone_ids, radical_ids, phonetic_ids, struct_ids = \
            self._lookup(input_ids)

        attn_bias = None
        if attention_mask is not None:
            attn_bias = (1.0 - attention_mask.float()).unsqueeze(1).unsqueeze(2) * -10000.0

        x = self.embeddings(input_ids, initial_ids, final_ids, tone_ids,
                            radical_ids, phonetic_ids, struct_ids)

        for layer in self.layers:
            x = layer(x, attn_bias)

        h = self.mlm_norm(F.gelu(self.mlm_dense(x)))
        logits = self.mlm_out(h)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                labels.view(-1), ignore_index=-100)

        return MaskedLMOutput(loss=loss, logits=logits)
