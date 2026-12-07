import ctypes
import struct
from runtime.compiler import compile_program


def test_option_a_standalone_elf_contract(tmp_path):
    out_dir = tmp_path / "opt_a"
    compile_program("(x * 3 + y) ^ z", ("x", "y", "z"), str(out_dir), "scalar", "verified")
    so_path = out_dir / "program.so"
    raw = so_path.read_bytes()

    assert raw[:7] == b"\x7fELF\x02\x01\x01"
    e_type, e_machine, e_version, _, e_phoff, e_shoff, _, _, e_phentsize, e_phnum, e_shentsize, e_shnum, _ = struct.unpack_from("<HHIQQQIHHHHHH", raw, 16)
    assert (e_type, e_machine, e_version, e_phentsize, e_shentsize) == (3, 62, 1, 56, 64)

    sections = [struct.unpack_from("<IIQQQQIIQQ", raw, e_shoff + i * 64) for i in range(e_shnum)]
    # Zero SHT_REL (4) or SHT_RELA (9) relocations permitted under Option A
    for sec in sections:
        if sec[1] in (4, 9):
            assert sec[5] == 0

    # Strict .dynamic tag allowlist: only DT_NULL, DT_HASH, DT_STRTAB, DT_SYMTAB, DT_STRSZ, DT_SYMENT, DT_GNU_HASH
    allowed_tags = {0, 4, 5, 6, 10, 11, 0x6FFFFEF5}
    for sec in sections:
        if sec[1] == 6:
            for k in range(0, sec[5], 16):
                tag, _ = struct.unpack_from("<qQ", raw, sec[4] + k)
                assert tag in allowed_tags

    lib = ctypes.CDLL(str(so_path))
    lib.superopt.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_long]
    lib.superopt.restype = ctypes.c_long
    assert lib.superopt(10, 20, 7) == 53
