import json
import pytest
import tempfile
from pathlib import Path
from babylm.data.tokenizer import CharTokenizer


class TestCharTokenizer:
    @pytest.fixture
    def sample_char_info(self, tmp_path):
        data = {
            'chars': {
                '清': {'initial': 'q', 'final': 'ing', 'tone': '1',
                       'radical': '氵', 'phonetic': '青', 'struct': '左右'},
                '情': {'initial': 'q', 'final': 'ing', 'tone': '2',
                       'radical': '忄', 'phonetic': '青', 'struct': '左右'},
                '的': {'initial': 'd', 'final': 'e', 'tone': '0',
                       'radical': '白', 'phonetic': '勺', 'struct': '左右'},
            },
            'comp_vocab': ['氵', '青', '忄', '白', '勺']
        }
        path = tmp_path / 'char_info.json'
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)
        return str(path)

    def test_init(self, sample_char_info):
        tok = CharTokenizer(sample_char_info)
        assert tok.vocab_size > 0
        assert tok.n_initial > 0
        assert tok.n_final > 0
        assert tok.n_tone == 5

    def test_encode_decode(self, sample_char_info):
        tok = CharTokenizer(sample_char_info)
        ids = tok.encode('清楚')
        assert len(ids) == 2
        assert tok.token2id['清'] in ids

    def test_pinyin_ids(self, sample_char_info):
        tok = CharTokenizer(sample_char_info)
        i, f, t = tok.get_pinyin_ids('清')
        assert t == 1

    def test_struct_ids(self, sample_char_info):
        tok = CharTokenizer(sample_char_info)
        r, p, s = tok.get_struct_ids('清')
        assert s >= 0
