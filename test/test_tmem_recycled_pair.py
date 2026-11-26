"""Paired four-chunk lifetime in a CUDA 13.3 SM100a TMEM-A shift kernel."""
from pathlib import Path

import pytest

from parse.parser import SaSSParser
from sir.module import Module
from transform.tmem_pair import recover_tmem_pair


@pytest.mark.parametrize("old,new", [
    ("", ""),
    ("8.94069671630859375e-07", "5.9604644775390625e-08"),  # wrong even CTA run mask
    ("/*0520*/ IMAD.MOV.U32 R7, RZ, RZ, 0xf", "/*0520*/ IMAD.MOV.U32 R7, RZ, RZ, 0x3"),
    ("/*03f0*/ STS [UR9+0x208]", "/*03f0*/ STS [UR9+0x204]"),  # wrong local slot
    ("/*0410*/ STAS [R8.64], R7", "/*0410*/ STAS [R8.64], R9"),  # wrong peer value
    ("/*2320*/ IMAD.MOV.U32 R5, RZ, RZ, 0xf", "/*2320*/ IMAD.MOV.U32 R5, RZ, RZ, 0x7"),
    ("/*22f0*/ @P1 EXIT", "/*22f0*/ @P1 BRA 0x24b0"),  # jumps inside free
])
def test_recycled_pair_protocol(old, new):
    path = Path(__file__).parent / "sm100_optest/column_pair_recycled_13.sass"
    source = path.read_text()
    if old:
        assert source.count(old) == 1
        source = source.replace(old, new)
    func, = Module("pair", SaSSParser(source, None)).functions
    recover_tmem_pair(func)
    allocation = [i for i in func.instructions if i.opcodes[0] == "TMEMALLOC2"]
    release = [i for i in func.instructions if i.opcodes[0] == "TMEMFREE2"]
    if old:
        assert not allocation and not release
        assert sum(i.opcodes[0] == "UTCATOMSWS" for i in func.instructions) == 3
    else:
        assert len(allocation) == len(release) == 1
        assert [o.immediate_value for o in allocation[0].operands] == [0x608, 128]
        assert release[0].opcodes == ["TMEMFREE2", "DEALLOC"]
        assert release[0].operands[1].immediate_value == 128
