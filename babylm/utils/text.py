def is_cjk(ch: str) -> bool:
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0xF900 <= cp <= 0xFAFF)


def is_valid_comp(c: str) -> bool:
    if not c or len(c) != 1:
        return False
    cp = ord(c)
    return (0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0x2E80 <= cp <= 0x2FFF
            or 0x31C0 <= cp <= 0x31EF)
