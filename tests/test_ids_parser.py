import tempfile
from pathlib import Path
from babylm.data.ids_parser import IDSParser


class TestIDSParser:
    def test_init_empty(self, tmp_path):
        ids_file = tmp_path / 'ids.txt'
        ids_file.write_text('# comment\n', encoding='utf-8')
        parser = IDSParser(str(ids_file))
        assert len(parser.char2ids) == 0 and len(parser.char2info) == 0

    def test_parse_simple(self, tmp_path):
        ids_file = tmp_path / 'ids.txt'
        ids_file.write_text(
            'U+6E05\t清\t⿰氵青\t\n',
            encoding='utf-8')
        parser = IDSParser(str(ids_file))
        assert '清' in parser.char2info
        info = parser.get('清')
        assert info is not None
        assert info['struct'] in ('左右',)
        assert '氵' in info['comps']
        assert '青' in info['comps']

    def test_radical_phonetic(self, tmp_path):
        ids_file = tmp_path / 'ids.txt'
        ids_file.write_text('U+6E05\t清\t⿰氵青\t\n', encoding='utf-8')
        parser = IDSParser(str(ids_file))
        assert len(parser.get_radical('清')) > 0
        assert len(parser.get_phonetic('清')) > 0
