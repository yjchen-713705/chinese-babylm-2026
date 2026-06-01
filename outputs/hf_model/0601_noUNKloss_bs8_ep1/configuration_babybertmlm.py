import json
from transformers import PretrainedConfig


class BabyBERTConfig:
    def __init__(self, **kwargs):
        self.vocab_size = kwargs.get('vocab_size', 11200)
        self.n_initial = kwargs.get('n_initial', 25)
        self.n_final = kwargs.get('n_final', 38)
        self.n_tone = kwargs.get('n_tone', 5)
        self.n_comp = kwargs.get('n_comp', 2006)
        self.n_struct = kwargs.get('n_struct', 14)
        self.hidden_size = kwargs.get('hidden_size', 256)
        self.num_layers = kwargs.get('num_layers', 4)
        self.num_heads = kwargs.get('num_heads', 4)
        self.ffn_size = kwargs.get('ffn_size', 1024)
        self.max_len = kwargs.get('max_len', 64)
        self.dropout = kwargs.get('dropout', 0.1)
        self.pinyin_embed_dim = kwargs.get('pinyin_embed_dim', 64)
        self.struct_embed_dim = kwargs.get('struct_embed_dim', 32)
        self.pad_id = kwargs.get('pad_id', 0)
        self.unk_id = kwargs.get('unk_id', 1)

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))

    @classmethod
    def from_json(cls, path):
        return cls.load(path)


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
        char_initial_ids=None,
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
        self.char_initial_ids = char_initial_ids or []
        self.char_final_ids = char_final_ids or []
        self.char_tone_ids = char_tone_ids or []
        self.char_radical_ids = char_radical_ids or []
        self.char_phonetic_ids = char_phonetic_ids or []
        self.char_struct_ids = char_struct_ids or []
