import pytest
import torch
from babylm.models.config import BabyBERTConfig
from babylm.models.components import AugmentedEmbedding, EncoderLayer


class TestModelComponents:
    def test_augmented_embedding_shape(self):
        cfg = BabyBERTConfig(vocab_size=100, max_len=32, hidden_size=128)
        emb = AugmentedEmbedding(
            hidden_size=cfg.hidden_size, vocab_size=cfg.vocab_size,
            max_len=cfg.max_len, dropout=0.0,
            n_initial=10, n_final=10, n_tone=5,
            n_comp=50, n_struct=14, pad_id=0)

        B, L = 2, 20
        input_ids = torch.randint(0, 100, (B, L))
        zeros = torch.zeros(B, L, dtype=torch.long)

        out = emb(input_ids, zeros, zeros, zeros, zeros, zeros, zeros)
        assert out.shape == (B, L, cfg.hidden_size)

    def test_encoder_layer_shape(self):
        layer = EncoderLayer(hidden_size=128, num_heads=4, ffn_size=256, dropout=0.0)
        x = torch.randn(2, 20, 128)
        out = layer(x)
        assert out.shape == x.shape


class TestBabyBERTConfig:
    def test_config_roundtrip(self, tmp_path):
        cfg = BabyBERTConfig(hidden_size=128, num_layers=2)
        path = tmp_path / 'config.json'
        cfg.save(str(path))
        loaded = BabyBERTConfig.load(str(path))
        assert loaded.hidden_size == 128
        assert loaded.num_layers == 2


class TestBabyBERT:
    def test_training_forward(self):
        cfg = BabyBERTConfig(
            vocab_size=100, n_initial=10, n_final=10, n_tone=5,
            n_comp=50, n_struct=14, hidden_size=128, num_layers=2,
            num_heads=4, ffn_size=256, max_len=32, pad_id=0)
        from babylm.models.babybert import BabyBERT
        model = BabyBERT(cfg)

        B, L = 2, 16
        input_ids = torch.randint(0, 100, (B, L))
        zeros = torch.zeros(B, L, dtype=torch.long)
        mlm_labels = torch.full((B, L), -100, dtype=torch.long)
        mlm_labels[:, 3] = 42  # one masked position

        out = model(
            input_ids=input_ids,
            initial_ids=zeros, final_ids=zeros, tone_ids=zeros,
            radical_ids=zeros, phonetic_ids=zeros, struct_ids=zeros,
            mlm_labels=mlm_labels,
        )
        assert 'loss' in out
        assert 'logits' in out
        assert out['logits'].shape == (B, L, 100)
