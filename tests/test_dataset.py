import json
import pytest
import torch
import tempfile
from babylm.data.dataset import MLMDataset
from babylm.data.tokenizer import CharTokenizer


class TestMLMDataset:
    @pytest.fixture
    def sample_corpus_and_tokenizer(self, tmp_path):
        char_info = {
            'chars': {
                '清': {'initial': 'q', 'final': 'ing', 'tone': '1',
                       'radical': '氵', 'phonetic': '青', 'struct': '左右'},
                '的': {'initial': 'd', 'final': 'e', 'tone': '0',
                       'radical': '白', 'phonetic': '勺', 'struct': '左右'},
            },
            'comp_vocab': ['氵', '青', '白', '勺']
        }
        info_path = tmp_path / 'char_info.json'
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(char_info, f, ensure_ascii=False)

        corpus_path = tmp_path / 'corpus.txt'
        corpus_path.write_text('清楚\n', encoding='utf-8')

        tok = CharTokenizer(str(info_path))
        return str(corpus_path), tok

    def test_basic(self, sample_corpus_and_tokenizer):
        corpus_path, tok = sample_corpus_and_tokenizer
        ds = MLMDataset(corpus_path, tok)
        assert len(ds) == 1
        item = ds[0]
        assert 'input_ids' in item
        assert 'mlm_labels' in item
        assert item['input_ids'].shape[0] == 64  # max_len=64
