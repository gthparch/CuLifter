"""Three live slots (32, 32, 64) excerpted from the 12.9 and 13.3 split MX cubins.

The fixtures retain the allocation and release code and the shared trap routines.
"""
from pathlib import Path

import pytest

from parse.parser import SaSSParser
from sir.module import Module
from transform.tmem_column import recover_single_aligned


def recover(version, changes=(), size=0xc14, permit=True):
    source = (Path(__file__).parent / "sm100_optest" / f"column_lifetimes_{version}.sass").read_text()
    for old, new in changes:
        assert source.count(old) == 1
        source = source.replace(old, new)
    func, = Module("slots", SaSSParser(source, None)).functions
    guarded = recover_single_aligned(func, size if permit and version == 12 else 0, size)
    return func.instructions, bool(guarded)


@pytest.mark.parametrize("version", [12, 13])
@pytest.mark.parametrize("reverse", [False, True])
def test_independent_slots_and_release_order(version, reverse):
    base = "UR17" if version == 12 else "UR13"
    later = "UR4" if version == 12 else "UR13"
    changes = []
    if reverse:
        changes = [(f"LDS R0, [{base}+0x808]", f"LDS R0, [{base}+0x8ff]"),
                   (f"LDS R0, [{later}+0x80c]", f"LDS R0, [{later}+0x808]"),
                   (f"LDS R0, [{base}+0x8ff]", f"LDS R0, [{base}+0x80c]")]
    insts, guarded = recover(version, changes)
    allocs = [i for i in insts if i.opcodes == ["TMEMALLOC1"]]
    assert [[o.immediate_value for o in i.operands] for i in allocs] == [[0xc08, 32], [0xc0c, 32], [0xc10, 64]]
    assert guarded == (version == 12)
    assert len({int(i.id, 16) for i in insts}) == len(insts)
    finds = [i for i in insts if i.opcodes[-1] == "ALLOCATED"]
    assert [i.operands[2].immediate_value for i in finds] == [0xc08, 0xc08, 0xc0c, 0xc0c, 0xc10, 0xc10]
    assert [i.operands[-1].immediate_value for i in insts if i.opcodes[-1] == "ALIGNED_RELEASE"] == [32, 32, 64]


@pytest.mark.parametrize("version,old,new", [
    (12, "/*0630*/ MOV R4, 0x660", "/*0630*/ MOV R4, 0x670"),
    (12, "/*0700*/ MOV R0, 0x40", "/*0700*/ MOV R0, 0x44"),
    (12, "/*0750*/ @P0 BRA 0x950", "/*0750*/ @!P0 BRA 0x950"),
    (12, "/*08a0*/ VIADD R5, R3.reuse, 0x10", "/*08a0*/ VIADD R5, R3, 0xf"),
    (12, "/*0970*/ STS [R7+0x80c]", "/*0970*/ STS [R7+0x808]"),
    (12, "/*0660*/ WARPSYNC.ALL", "/*0660*/ @P0 BRA 0x810"),
    (12, "/*2530*/ ULEA UR4, UR5, UR4, 0x18", "/*2530*/ ULEA UR4, -UR5, UR4, 0x18"),
    (12, "/*2540*/ LDS R0, [UR4+0x80c]", "/*2540*/ LDS R0, [UR4+0x808]"),
    (12, "/*2520*/ IMAD.MOV.U32 R3, RZ, RZ, 0x1", "/*2520*/ IMAD.MOV.U32 R3, RZ, RZ, 0x3"),
    (13, "/*1d60*/ NOP", "/*1d60*/ BRX R4, 0x0"),
    (13, "/*04e0*/ STS [UR13+0x808], R0", "/*04e0*/ STS [UR13+0x808]"),
    (13, "/*0060*/ ULEA UR13, UR4, UR14", "/*0060*/ ULEA UR13, -UR4, UR14"),
    (13, "/*04c0*/ ATOMS.OR RZ, [UR6+0x14]", "/*04c0*/ ATOMS.OR RZ, [UR6+0x18]"),
    (13, "/*04d0*/ ATOMS.OR RZ, [UR6+0x18]", "/*04d0*/ ATOMS.OR RZ, [UR6+0x14]"),
    (13, "/*0680*/ STS [UR13+0x80c]", "/*0680*/ STS [UR13+0x808]"),
    (13, "/*0690*/ WARPSYNC.ALL", "/*0690*/ @P0 BRA 0x610"),
    (13, "/*1d60*/ NOP", "/*1d60*/ @P0 UMOV UR13, 0x400"),
    (13, "/*1d60*/ NOP", "/*1d60*/ @P0 BRA 0x1dd0"),
    (13, "/*1d70*/ LDS R0, [UR13+0x80c]", "/*1d70*/ LDS R0, [UR13+0x808]"),
    (13, "/*1d90*/ IMAD.MOV.U32 R5, RZ, RZ, 0x1", "/*1d90*/ IMAD.MOV.U32 R5, RZ, RZ, 0x3"),
])
def test_ambiguous_or_incomplete_set_stays_unmodified(version, old, new):
    insts, guarded = recover(version, [(old, new)])
    assert not guarded
    assert not any(i.opcodes[-1] in ("TMEMALLOC1", "ALLOCATED", "ALIGNED_RELEASE") for i in insts)


@pytest.mark.parametrize("version,static_size,permit", [(12, 0xc0c, True), (13, 0xc0c, True), (12, 0xc14, False)])
def test_reserved_field_and_all_slot_bounds(version, static_size, permit):
    insts, _ = recover(version, size=static_size, permit=permit)
    assert not any(i.opcodes == ["TMEMALLOC1"] for i in insts)

def test_release_cannot_use_a_handle_loaded_before_allocation():
    insts, _ = recover(13, [
        ("/*0390*/ WARPSYNC.ALL", "/*0070*/ LDS R18, [UR13+0x808] ; /* 0x0 */\n/*0390*/ WARPSYNC.ALL"),
        ("/*1b30*/ LDS R0, [UR13+0x808]", "/*1b30*/ MOV R0, R18"),
    ])
    assert not any(i.opcodes == ["TMEMALLOC1"] for i in insts)


@pytest.mark.parametrize("version", [12, 13])
def test_release_of_unique_slots_with_swapped_sizes_is_rejected(version):
    reg = "UR4" if version == 12 else "UR13"
    insts, _ = recover(version, [
        (f"LDS R0, [{reg}+0x80c]", f"LDS R0, [{reg}+0x8ff]"),
        (f"LDS R0, [{reg}+0x810]", f"LDS R0, [{reg}+0x80c]"),
        (f"LDS R0, [{reg}+0x8ff]", f"LDS R0, [{reg}+0x810]"),
    ])
    assert not any(i.opcodes[-1] in ("TMEMALLOC1", "ALLOCATED", "ALIGNED_RELEASE") for i in insts)


@pytest.mark.parametrize("version,old,new", [
    (12, "", ""),
    (12, "/*21b0*/ IMAD.MOV.U32 R4, RZ, RZ, R2", "/*21b0*/ IMAD.MOV.U32 R4, RZ, RZ, R6"),
    (12, "/*21c0*/ IMAD.MOV.U32 R5, RZ, RZ, 0x0", "/*21c0*/ IMAD.MOV.U32 R7, RZ, RZ, 0x0"),
    (12, "/*1f20*/ LOP3.LUT R0, R3, 0xffff", "/*1f20*/ LOP3.LUT R0, R0, 0xffff"),
    (13, "", ""),
    (13, "/*12f0*/ DEPBAR.LE SB1", "/*12f0*/ DEPBAR.LE SB2"),
    (13, "0x000e240008000800", "0x000ea40008000800"),
    (13, "     /* 0x000e640008000800 */", ""),
])
@pytest.mark.parametrize("nvdisasm", [False, True])
def test_single_placement_lifetime(version, old, new, nvdisasm):
    # Preserve hardware barrier assignments from both disassemblers' -hex
    # listings. The 13.3 retry uses a different scoreboard than the first FIND.
    source = (Path(__file__).parent / "sm100_optest" / f"column_placement_{version}.sass").read_text()
    if old:
        assert source.count(old) == 1
        source = source.replace(old, new)
    if nvdisasm:
        header = ".target sm_100a\n.section .nv.info\n.section .text.scale_placement\n"
        source = header + ".type scale_placement,@function\nscale_placement:\n" + source.split("\n", 2)[2]
    func, = Module("placement", SaSSParser(source, None)).functions
    guarded = recover_single_aligned(func, 0x1a0c if version == 12 else 0, 0x1a0c)
    allocs = [i for i in func.instructions if i.opcodes == ["TMEMALLOC1"]]
    assert [[o.immediate_value for o in i.operands] for i in allocs] == ([] if old else [[0x1a08, 32]])
    assert bool(guarded) == (not old and version == 12)
    assert sum(i.opcodes[-1] == "ALIGNED_RELEASE" for i in func.instructions) == len(allocs)


@pytest.mark.parametrize("change", [
    None,
    ("/*0210*/ NOP", "/*0210*/ @P3 BRA 0x400"),  # reach second allocation with the first run live
    ("/*05e0*/ LDS R0, [UR4]", "/*05e0*/ LDS R0, [UR4+0x4]"),  # second free reads another slot
    ("/*0020*/ BAR.SYNC.DEFER_BLOCKING 0x1, 0x20", "/*0020*/ BAR.SYNC.DEFER_BLOCKING 0x1, 0x10"),
])
def test_shared_slot_reused_after_release(change):
    # CUDA 13.3: a warp allocates 32 columns, frees them, then allocates
    # 64 columns into the same slot and frees those. The file is real SASS.
    source = (Path(__file__).parent / "sm100_optest" / "column_reused_slot_13.sass").read_text()
    if change:
        before, after = change
        assert source.count(before) == 1
        source = source.replace(before, after)
    func, = Module("reuse", SaSSParser(source, None)).functions
    recover_single_aligned(func, static_bytes=0x404)
    allocations = [i for i in func.instructions if i.opcodes == ["TMEMALLOC1"]]
    frees = [i for i in func.instructions if i.opcodes[-1] == "ALIGNED_RELEASE"]
    assert [i.operands[1].immediate_value for i in allocations] == ([] if change else [32, 64])
    assert [i.operands[-1].immediate_value for i in frees] == ([] if change else [32, 64])


@pytest.mark.parametrize("change", [
    None,
    ("LDC R9, c[0x0][0x388]", "LDC R9, c[0x0][0x38c]"),  # release size differs
    ("SHF.R.S32.HI R0, RZ, 0x5, R0", "SHF.R.S32.HI R0, RZ, 0x6, R0"),
    ("LDS R0, [UR4]", "LDS R0, [UR4+0x4]"),
    ("@P0 BRA 0x530", "@!P0 BRA 0x530"),
])
def test_dynamic_size_matches_parameter_and_ownership_masks(change):
    source = (Path(__file__).parent / "sm100_optest" / "column_param_size_13.sass").read_text()
    if change:
        before, after = change
        assert source.count(before) == 1
        source = source.replace(before, after)
    func, = Module("runtime_size", SaSSParser(source, None)).functions
    recover_single_aligned(func, static_bytes=0x404)
    ops = [inst for inst in func.instructions if inst.opcodes[-1] in ("TMEMALLOC1", "ALIGNED_RELEASE")]
    assert [inst.opcodes[-1] for inst in ops] == ([] if change else ["TMEMALLOC1", "ALIGNED_RELEASE"])
    assert all(inst.operands[-1].is_const_mem and inst.operands[-1].offset == 0x388 for inst in ops)


@pytest.mark.parametrize("version,original,replacement,recognized", [
    (13, "IMAD.MOV.U32 R5, RZ, RZ, 0x3", "HFMA2 R5, -RZ, RZ, 0, 1.78813934326171875e-07", True),
    (13, "IMAD.MOV.U32 R5, RZ, RZ, 0x3", "HFMA2 R5, -RZ, RZ, 0, 5.9604644775390625e-08", False),
    (12, "VIADD R4, R0.reuse, 0x10", "IADD3 R4, PT, PT, R0, 0x10, RZ", True),
    (12, "VIADD R4, R0.reuse, 0x10", "IADD3 R4, PT, PT, R0, 0x8, RZ", False),
])
def test_ownership_mask_materializations(version, original, replacement, recognized):
    insts, _ = recover(version, [(original, replacement)])
    assert any(i.opcodes == ["TMEMALLOC1"] for i in insts) == recognized


@pytest.mark.parametrize("change", [
    None,
    ("/*04d0*/ STS [UR8+0x208]", "/*04d0*/ STS [UR8+0x20c]"),
    ("MOV R4, 0x7d0", "MOV R4, 0x7c0"),
    ("IMAD.MOV.U32 R9, RZ, RZ, 0xf", "IMAD.MOV.U32 R9, RZ, RZ, 0x7"),
    ("STAS [R8.64], R6", "STAS [R10.64], R6"),
])
def test_paired_recycled_publication_registers(change):
    from transform.tmem_pair import recover_tmem_pair

    source = (Path(__file__).parent / "sm100_optest" / "column_pair_recycle_12.sass").read_text()
    if change:
        before, after = change
        assert source.count(before) == 1
        source = source.replace(before, after)
    func, = Module("pair", SaSSParser(source, None)).functions
    recovered = recover_tmem_pair(func, guarded_static_bytes=0x60c)
    assert bool(recovered) == (change is None)
    ops = [inst for inst in func.instructions if inst.opcodes[0] in ("TMEMALLOC2", "TMEMFREE2")]
    assert [i.operands[-1].immediate_value for i in ops] == ([] if change else [128, 128])
