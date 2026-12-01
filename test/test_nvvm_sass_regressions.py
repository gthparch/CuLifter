import ctypes
import io
import re
from pathlib import Path

import pytest
from llvmlite import binding as llvm

from lift.lifter_nvvm import NVVMLifter
from parse.parser import SaSSParser
from sir.instruction import Instruction
from sir.module import Module
from transform.build_cfg import BuildCFG
from transform.desc_const_map import RecordDescriptorConsts
from utils.elf import Elf


FIXTURES = Path(__file__).parent / "sm100_optest"


@pytest.mark.parametrize("directory,shape,dtypes", [
    ("warp_sparse_tf32", "m16n8k16", ("tf32",)),
    ("warp_sparse_fp16_bf16", "m16n8k32", ("f16", "bf16")),
])
def test_lift_sparse_warp_hmma_from_sm80_cubin(directory, shape, dtypes):
    fixture = Path(__file__).parent / directory
    elf = Elf(fixture / "kernel.cubin")
    module = Module("sparse_warp_hmma", SaSSParser((fixture / "kernel.sass").read_text(), elf))
    output = io.StringIO()
    lifter = NVVMLifter(elf)
    lifter.lift_module(module, output)
    assert not lifter.placeholder_log
    compiled = llvm.parse_assembly(output.getvalue())
    compiled.verify()
    for dtype in dtypes:
        selectors = re.findall(
            rf'asm sideeffect "mma\.sp\.sync\.aligned\.{shape}\.row\.col\.f32\.{dtype}\.{dtype}\.f32 '
            r'[^\n]+\$16, ([01]);", "=f,=f,=f,=f,r,r,r,r,r,r,r,r,f,f,f,f,r"', str(compiled))
        assert selectors == ["0", "1"]


def parse_kernel(lines, sm, name, elf):
    sass = [f"code for sm_{sm}", f"Function : {name}"]
    for pc, line in enumerate([*lines, "EXIT"]):
        sass.append(f"/*{16 * pc:04x}*/ {line} ; /* 0x0000000000000000 */")
    return Module("test", SaSSParser("\n".join(sass), elf))


def lift_kernel(lines, sm, name="test_call", elf_file=None):
    """Use the checked-in three-argument kernel ABI and the full NVVM pass pipeline."""
    elf = Elf(elf_file or FIXTURES / f"test_call_sm{sm}.elf")
    if name != "test_call":
        elf.arg_map[name] = elf.arg_map["test_call"]
    module = parse_kernel(lines, sm, name, elf)
    out = io.StringIO()
    lifter = NVVMLifter(elf)
    lifter.lift_module(module, out)
    assert not lifter.placeholder_log
    compiled = llvm.parse_assembly(out.getvalue())
    compiled.verify()
    return compiled


def lift_ptx(lines, sm, **kwargs):
    compiled = lift_kernel(lines, sm, **kwargs)
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    target = llvm.Target.from_triple(compiled.triple)
    return target.create_target_machine(cpu=f"sm_{sm}", features="+ptx87").emit_assembly(compiled)


@pytest.mark.parametrize("modifier,cache,size", [
    ("", "ca", 4), (".32", "ca", 4), (".64", "ca", 8), (".128", "cg", 16),
])
def test_ldgsts_cache_hint_and_access_width(modifier, cache, size):
    ptx = lift_ptx([
        "LDC.64 R2, c[0x0][0x210]",
        "LDC R4, c[0x0][0x220]",
        f"LDGSTS.E.BYPASS.LTC128B{modifier} [R4+{size:#x}], [R2.64]",
    ], 90)
    assert re.search(rf"cp\.async\.{cache}\.shared\.global \[[^]]+\], \[[^]]+\], {size};", ptx)


def test_ldgsts_and_syncs_fold_the_uniform_index_into_the_address():
    def shared_offsets(data, barrier, index):
        ptx = lift_ptx([
            f"MOV R6, {data:#x}", f"MOV R7, {barrier:#x}", "UMOV UR4, 0x24",
            "LDC.64 R2, c[0x0][0x210]", f"LDGSTS.E [R6{index}], [R2.64]",
            f"SYNCS.ARRIVE.TRANS64.RED.A1T0 RZ, [R7{index}], RZ",
        ], 90)
        pointers = [re.search(r"cp\.async\.ca\.shared\.global \[(%rd\d+)\]", ptx)[1],
                    re.search(r"mbarrier\.arrive\.shared::cta\.b64 s, \[(%rd\d+)\]", ptx)[1]]
        return [int(re.search(rf"add\.s64\s+{reg}, %rd\d+, (-?\d+);", ptx)[1]) for reg in pointers]

    direct = shared_offsets(0x224, 0x364, "")
    assert direct[1] - direct[0] == 0x140
    assert shared_offsets(0x200, 0x340, "+UR4") == direct


def test_ldcu_descriptor_tracks_each_reaching_constant_bank_load():
    module = parse_kernel([
        "LDCU.64 UR4, c[0x2][0x40]", "LDG.E R6, desc[UR4][R2.64]",
        "LDCU.64 UR4, c[0x0][0x358]", "LDG.E R7, desc[UR4][R2.64]",
    ], 100, "test_call", None)
    BuildCFG().apply(module)
    RecordDescriptorConsts().apply(module)
    func, = module.functions
    addresses = [inst.get_uses()[0] for block in func.blocks for inst in block.instructions
                 if inst.opcodes[0] == "LDG"]
    assert [address.desc_const for address in addresses] == [(2, 0x40), (0, 0x358)]
    assert "UR4" not in func.desc_const_map


def test_cluster_barriers_survive_around_stas():
    ptx = lift_ptx([
        "MOV R6, 0x02000100", "MOV R7, 0x05000200", "MOV R8, 0x438",
        "UCGABAR_ARV", "STAS [R6.64+0x10], R8", "UCGABAR_WAIT",
    ], 90)
    arrive = ptx.index("barrier.cluster.arrive.aligned;")
    wait = ptx.index("barrier.cluster.wait.aligned;")
    body = ptx[arrive:wait]
    dest, barrier = re.findall(r"mapa\.shared::cluster\.u32 [db], (%\w+), (%\w+);", body)
    for (address, rank), offset, cta in [(dest, 0x110, 2), (barrier, 0x200, 5)]:
        assert re.search(rf"add\.s32\s+{address}, %\w+, {offset};", body)
        assert re.search(rf"mov\.b32\s+{rank}, {cta};", body)
    value = re.search(r"st\.async\.weak\.shared::cluster\.mbarrier::complete_tx::bytes\.b32 \[d\], (%\w+), \[b\];", body)[1]
    assert re.search(rf"mov\.b32\s+{value}, 1080;", body)


def test_warpgroup_wait_orders_shared_stores_before_the_consumer():
    ptx = lift_ptx([
        "LDC.64 R2, c[0x0][0x210]", "LDC R4, c[0x0][0x220]",
        "STS [R4], R4", "WARPGROUP.ARRIVE", "WARPGROUP.WAIT",
        "LDS R5, [R4]", "STG.E [R2.64], R5",
    ], 90)
    wait = re.search(r"barrier\.cta\.sync (%r\d+), 128;", ptx)
    assert wait
    assert ptx.index("st.volatile.shared") < ptx.index("wgmma.fence") < wait.start()
    assert wait.end() < ptx.index("ld.volatile.shared")
    for reg in ("%tid.x", "%tid.y", "%tid.z", "%ntid.x", "%ntid.y"):
        assert reg in ptx


def test_wgmma_scoreboard_commit_boundaries_and_partial_waits():
    compiled = lift_kernel([
        "UMOV UR4, 0x0", "UMOV UR5, 0x10", "UMOV UR6, 0x20", "UMOV UR7, 0x10",
        "WARPGROUP.ARRIVE",
        "HGMMA.64x8x16.F32 R24, gdesc[UR4], RZ, !UPT",
        "HGMMA.64x8x16.F32 R28, gdesc[UR4], RZ, !UPT, gsb2",
        "HGMMA.64x8x16.F16 RZ, gdesc[URZ], RZ, !UPT, gsb0",
        "WARPGROUP.DEPBAR.LE gsb2, 0x1",
        "WARPGROUP.DEPBAR.LE gsb0, 0x0",
        "WARPGROUP.DEPBAR.LE gsb2, 0x0",
    ], 90)
    lines = str(compiled).splitlines()
    metadata = {}
    for line in lines:
        if match := re.fullmatch(r"!(\d+) = !\{i32 ([0-7])(?:, i32 ([0-7]))?\}", line):
            metadata[match[1]] = tuple(int(value) for value in match.groups()[1:] if value is not None)
    wgmma = []
    for line in lines:
        if op := re.search(r'asm sideeffect "wgmma\.([a-z_]+)\.', line):
            node = re.search(r"!cupbop\.wgmma\.gsb !(\d+)", line)
            wgmma.append((op[1], metadata[node[1]] if node else ()))
    assert wgmma == [
        ("fence", ()),
        ("mma_async", ()),
        ("mma_async", (2,)),
        ("commit_group", (2,)),
        ("commit_group", (0,)),
        ("wait_group", (2, 1)),
        ("wait_group", (0, 0)),
        ("wait_group", (2, 0)),
    ]
    assert "wgmma.wait_group.sync.aligned 1;" not in str(compiled)


@pytest.mark.parametrize("open_group, partial", [(False, 1), (True, 0)])
def test_wgmma_single_board_ptx_wait(open_group, partial):
    lines = [
        "UMOV UR4, 0x0", "UMOV UR5, 0x10", "UMOV UR6, 0x20", "UMOV UR7, 0x10",
        "WARPGROUP.ARRIVE",
        "HGMMA.64x8x16.F32 R24, gdesc[UR4], RZ, !UPT",
        "HGMMA.64x8x16.F32 R24, gdesc[UR4], R24, gsb0",
        "HGMMA.64x8x16.F32 R28, gdesc[UR4], RZ, !UPT, gsb0",
        "WARPGROUP.DEPBAR.LE gsb0, 0x1",
        "WARPGROUP.DEPBAR.LE gsb0, 0x0",
    ]
    if open_group:
        lines.append("HGMMA.64x8x16.F32 R32, gdesc[UR4], RZ, !UPT")
    ir = str(lift_kernel(lines, 90))
    waits = re.findall(r'"wgmma\.wait_group\.sync\.aligned (\d+);".*? !cupbop\.wgmma\.gsb !(\d+)', ir)
    assert [int(count) for count, _ in waits] == [partial, 0]
    assert f"!{waits[0][1]} = !{{i32 0, i32 1}}" in ir


@pytest.mark.parametrize("n, bf16, register_a, selector", [
    (8, False, False, 0), (24, True, False, 1),
    (8, True, True, 1), (24, False, True, 0),
])
def test_lift_sparse_wgmma_preserves_operand_encoding(n, bf16, register_a, selector, monkeypatch):
    monkeypatch.setattr(Instruction, "SYNTH_DESC_B_HI", True)
    opcode = f"HGMMA.SP.64x{n}x32.F32" + (".BF16" if bf16 else "")
    a_reset = "-R48, gdesc[UR4]" if register_a else "gdesc[UR4].negA"
    a_add = "R48, gdesc[UR4].negB" if register_a else "gdesc[UR4].negB"
    compiled = lift_kernel([
        "UMOV UR4, 0x0", "UMOV UR5, 0x10", "UMOV UR6, 0x20", "UMOV UR7, 0x20",
        "MOV R56, 0x984e4e98",
        "MOV R48, 0x40003c00", "MOV R49, 0x4200bc00", "MOV R50, 0xbc004000", "MOV R51, 0x42003c00",
        "WARPGROUP.ARRIVE",
        f"{opcode} R24, {a_reset}, RZ, !UPT, R56, {selector:#x}, gsb0",
        "WARPGROUP.DEPBAR.LE gsb0, 0x0",
        f"{opcode} R24, {a_add}, R24, R56, {selector:#x}, gsb0",
        "WARPGROUP.DEPBAR.LE gsb0, 0x0",
    ], 90)
    ir = str(compiled)
    dtype = "bf16" if bf16 else "f16"
    pattern = rf'asm sideeffect "wgmma\.mma_async\.sp\.sync\.aligned\.m64n{n}k32\.f32\.{dtype}\.{dtype} ([^"]+)"'
    reset, add = re.findall(pattern, ir)
    transpose = "0;" if register_a else "0, 0;"
    assert reset.endswith(f", {selector}, 0, -1, 1, {transpose}")
    assert add.endswith(f", {selector}, 1, 1, -1, {transpose}")
    assert len(reset.split("}, ", 1)[0][1:].split(",")) == n // 2
    assert ir.count("!cupbop.wgmma.gsb") == 6  # two tagged issues, commits and waits


@pytest.mark.parametrize("opcode, ptx_type, selector, accumulator", [
    ("HGMMA.SP.64x8x16.F32.TF32", "k16.f32.tf32.tf32", ", 0x1", "float"),
    ("HGMMA.SP.64x8x32.F16", "k32.f16.f16.f16", ", 0x0", "i32"),
    ("QGMMA.SP.64x8x64.F32.E4M3.E5M2", "k64.f32.e4m3.e5m2", "", "float"),
    ("QGMMA.SP.64x8x64.F16.E5M2.E4M3", "k64.f16.e5m2.e4m3", "", "i32"),
    ("IGMMA.SP.64x8x64.S8.S8.SAT", "k64.satfinite.s32.s8.s8", "", "i32"),
    ("IGMMA.SP.64x8x64.S8.U8", "k64.s32.s8.u8", "", "i32"),
    ("IGMMA.SP.64x8x64.U8.S8", "k64.s32.u8.s8", "", "i32"),
    ("IGMMA.SP.64x8x64.U8.U8", "k64.s32.u8.u8", "", "i32"),
])
def test_lift_sparse_wgmma_types(opcode, ptx_type, selector, accumulator, monkeypatch):
    monkeypatch.setattr(Instruction, "SYNTH_DESC_B_HI", True)
    compiled = lift_kernel([
        "UMOV UR4, 0x0", "UMOV UR5, 0x10", "UMOV UR6, 0x20", "UMOV UR7, 0x20",
        "MOV R56, 0x984e4e98",
        "WARPGROUP.ARRIVE",
        f"{opcode} R24, gdesc[UR4], RZ, !UPT, R56{selector}, gsb0",
        "WARPGROUP.DEPBAR.LE gsb0, 0x0",
        f"{opcode} R24, gdesc[UR4], R24, R56{selector}, gsb0",
        "WARPGROUP.DEPBAR.LE gsb0, 0x0",
    ], 90)
    ir = str(compiled)
    asm = re.escape(f"wgmma.mma_async.sp.sync.aligned.m64n8{ptx_type}")
    count = 2 if ".f16." in ptx_type and not ".f32." in ptx_type else 4
    types = "{ " + ", ".join([accumulator] * count) + " }"
    assert len(re.findall(rf'call {re.escape(types)} asm sideeffect "{asm} ', ir)) == 2
    args = [selector[-1:] or "0", "1"]
    if not opcode.startswith("IGMMA"):
        args += ["1", "1"]
    if ptx_type == "k32.f16.f16.f16":
        args += ["0", "0"]
    assert f", {', '.join(args)};" in ir


@pytest.mark.parametrize("source_id,base", [(0, 8), (15, 7)])
def test_warpgroup_barrier_ids_avoid_existing_named_barriers(source_id, base):
    ptx = lift_ptx([f"BAR.SYNC {source_id:#x}, 0x80", "WARPGROUP.WAIT"], 90)
    group = re.search(r"shr\.u32\s+(%r\d+), %r\d+, 7;", ptx)[1]
    barrier = re.search(r"barrier\.cta\.sync (%r\d+), 128;", ptx)[1]
    assert re.search(rf"add\.s32\s+{barrier}, {group}, {base};", ptx)


@pytest.mark.parametrize("barrier_id", ["R4", "0x8"])
def test_warpgroup_wait_with_overlapping_named_barriers(barrier_id):
    ptx = lift_ptx([
        "LDC R4, c[0x0][0x220]", f"BAR.SYNC {barrier_id}, 0x80",
        "WARPGROUP.WAIT", "WARPGROUP.WAIT",
    ], 90)
    assert "warpgroup_mbarriers[1024]" in ptx
    assert ptx.index("mbarrier.init") < ptx.index("bar.sync")
    assert ptx.count("mbarrier.arrive.release") == 2
    assert ptx.count("mbarrier.try_wait.acquire") == 2
    labels = re.findall(r"(wait_\d+):", ptx)
    assert len(set(labels)) == 2


@pytest.mark.parametrize("sm,elf_file", [
    (100, "test_call.cubin"), (100, "test_call_sm100.elf"), (120, "test_call_sm120.elf"),
])
def test_blackwell_driver_slots(sm, elf_file):
    ptx = lift_ptx([
        "LDC.64 R2, c[0x0][0x380]", "LDCU.64 UR4, c[0x0][0x348]",
        "LDC R6, c[0x0][0x36c]",
        "STG.E [R2.64], UR4", "STG.E [R2.64+0x4], UR5", "STG.E [R2.64+0x8], R6",
    ], sm, elf_file=FIXTURES / elf_file)
    assert "cvta.param.u64" in ptx and "test_call_param_0" in ptx
    assert "%is_explicit_cluster" in ptx


@pytest.mark.parametrize("sm,arg_base,driver_slot", [(90, 0x210, 0xc0), (120, 0x380, 0x110)])
@pytest.mark.parametrize("nvjet", [True, False])
def test_nvjet_parameter_base(sm, arg_base, driver_slot, nvjet):
    name = f"nvjet_sm{sm}_probe" if nvjet else "test_call"
    ptx = lift_ptx([
        f"LDC.64 R2, c[0x0][{arg_base:#x}]", f"LDC.64 R4, c[0x0][{driver_slot:#x}]",
        "STG.E.64 [R2.64], R4",
    ], sm, name=name)
    if nvjet:
        assert f"{name}_param_0" in ptx and "cvta.param.u64" in ptx
        assert re.search(rf"add\.s64\s+[^;]+, -{arg_base};", ptx)
    else:
        assert "cvta.param.u64" not in ptx


@pytest.mark.parametrize("name,expected", [
    ("nvjet_sm100_rqhsq_64x64_128x13_1x1_h_bz_NTT", True),
    ("nvjet_sm100_qqsss_64x64_128x13_1x1_h_bz_NTT", True),
    ("nvjet_sm100_unverified_1x2", False),
    ("nvjet_sm120_rqhsq_64x64_128x13_1x1_h_bz_NTT", False),
])
def test_sm100_nvjet_absolute_output_tensor_map(name, expected):
    ptx = lift_ptx([
        "LDC.64 R2, c[0x0][0x380]", "LDCU.64 UR26, c[0x0][0x110]",
        "UIADD3.64 UR26, UPT, UPT, UR26, 0x6c0, URZ", "STG.E.64 [R2.64], UR26",
    ], 100, name=name)
    if expected:
        assert "cvta.param.u64" in ptx
        # Folded offset from the sole kernel argument to the store map.
        assert re.search(r"(?:add\.s64|add\.u64)\s+[^;]+, (?:832|-896);", ptx)
    else:
        assert "cvta.param.u64" not in ptx


@pytest.mark.parametrize("opcode,ptx_op", [
    ("QMMA.16832.F32.E4M3.E5M2", "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32"),
    ("HMMA.16816.F32.BF16", "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"),
])
def test_mma_register_fragments(opcode, ptx_op):
    ptx = lift_ptx([
        "LDC.64 R2, c[0x0][0x380]",
        "LDG.E.128 R8, [R2.64]", "LDG.E.64 R12, [R2.64+0x10]",
        "LDG.E.128 R16, [R2.64+0x20]",
        f"{opcode} R16, R8, R12, R16", "STG.E.128 [R2.64+0x30], R16",
    ], 120)
    match = re.search(re.escape(ptx_op) + r"\s+([^;]+);", ptx)
    assert match
    dest, a, b, accum = [re.findall(r"%\w+", group)
                         for group in re.findall(r"\{([^}]+)\}", match[1])]
    assert len(set(dest)) == 4
    for regs, width, offset in [(a, 4, ""), (b, 2, "+16"), (accum, 4, "+32")]:
        load = re.search(rf"ld\.global\.v{width}\.b32\s+\{{([^}}]+)\}}, \[%rd\d+{re.escape(offset)}\];", ptx)
        assert load and re.findall(r"%\w+", load[1]) == regs
    assert "st.global" in ptx


def test_qmma_predicate_controls_all_four_accumulators():
    ptx = lift_ptx([
        "LDC.64 R2, c[0x0][0x380]", "LDCU UR6, c[0x0][0x390]",
        "UISETP.NE.AND UP0, UPT, UR6, URZ, UPT",
        "LDG.E.128 R8, [R2.64]", "LDG.E.64 R12, [R2.64+0x10]",
        "LDG.E.128 R16, [R2.64+0x20]",
        "QMMA.16832.F32.E5M2.E4M3 R16, R8, R12, R16, UP0",
        "STG.E.128 [R2.64+0x30], R16",
    ], 120)
    accum = re.search(r"mma\.sync[^;]+\{([^}]+)\};", ptx)[1].split(",")
    inputs = re.search(r"ld\.global\.v4\.b32\s+\{([^}]+)\}, \[%\w+\+32\];", ptx)[1].split(",")
    pred = re.search(r"setp\.ne\.b32\s+(%p\d+),", ptx)[1]
    assert len(accum) == len(inputs) == 4
    for out, value in zip(accum, inputs):
        assert re.search(rf"selp\.f32\s+{out.strip()}, {value.strip()}, 0[fF]00000000, {pred};", ptx)


@pytest.mark.parametrize("sign", ["S32", "U32"])
def test_nvvm_integer_to_float_toward_zero(sign):
    ptx = lift_ptx([
        "LDC.64 R2, c[0x0][0x380]", "LDC R4, c[0x0][0x390]",
        f"I2F.RZ.{sign} R6, R4", "STG.E [R2.64], R6",
    ], 100)
    assert f"cvt.rz.f32.{sign.lower()}" in ptx


@pytest.mark.parametrize("opcode,reg", [("LDC", "R"), ("ULDC", "UR"), ("LDCU", "UR")])
@pytest.mark.parametrize("width", [64, 128])
def test_wide_constant_load_returns_each_word_in_order(opcode, reg, width):
    words = width // 32
    lines = ["LDC.64 R2, c[0x0][0x380]", f"{opcode}.{width} {reg}8, c[0x0][0x380]"]
    lines.extend(f"STG.E [R2.64+0x{4 * i:x}], {reg}{8 + i}" for i in range(words))
    compiled = lift_kernel(lines, 100)
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    compiled.triple = llvm.get_default_triple()
    machine = llvm.Target.from_default_triple().create_target_machine()
    compiled.data_layout = str(machine.target_data)
    u64, u32 = ctypes.c_uint64, ctypes.c_uint32
    with llvm.create_mcjit_compiler(compiled, machine) as engine:
        engine.finalize_object()
        call = ctypes.CFUNCTYPE(None, u64, u64, u32)(engine.get_function_address("test_call"))
        out = (u32 * 4)(*([0xdeadbeef] * 4))
        address = ctypes.addressof(out)
        call(address, 0xfedcba9876543210, 0)
        expected = [address & 0xffffffff, address >> 32, 0x76543210, 0xfedcba98]
        assert list(out) == expected[:words] + [0xdeadbeef] * (4 - words)


@pytest.mark.parametrize("opcode,operation", [
    ("ATOM.E.ADD.STRONG.GPU PT, R6, [R2.64], R4", "atomicrmw add"),
    ("ATOM.E.ADD.F32.STRONG.GPU PT, R6, [R2.64], R4", "atomicrmw fadd"),
    ("RED.E.ADD.STRONG.GPU [R2.64], R4", "atomicrmw add"),
])
def test_generic_atomic_resolves_shared_window(opcode, operation):
    lifted = str(lift_kernel(["LDC.64 R2, c[0x0][0x210]", "MOV R4, 0x1", opcode], 90))
    assert "call i64 @__culifter_shared_window_resolve" in lifted
    assert operation + " ptr " in lifted


@pytest.mark.parametrize("scale_setup,uses_unit_mma", [
    (["MOV R20, 0x7f7f7f7f", "MOV R21, 0x7f7f7f7f"], True),
    (["MOV R20, 0x7f7f7f7f", "MOV R21, 0x7e7e7e7e"], False),
    (["LDG.E.64 R20, [R2.64+0x38]"], False),
])
def test_qmma_block_scale_preserves_both_ue8m0_operands(scale_setup, uses_unit_mma):
    ptx = lift_ptx([
        "LDC.64 R2, c[0x0][0x380]",
        "LDG.E.128 R8, [R2.64]", "LDG.E.64 R12, [R2.64+0x10]",
        "LDG.E.128 R16, [R2.64+0x20]", *scale_setup,
        "QMMA.SF.16832.F32.E4M3.E5M2.E8 R16, R8, R12, R16, R20, R21, URZ",
        "STG.E.128 [R2.64+0x40], R16",
    ], 120)
    if uses_unit_mma:
        assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e5m2.f32" in ptx
        assert "block_scale" not in ptx
    else:
        scaled = re.search(r"mma\.sync[^;]*\.block_scale[^;]+;", ptx)[0]
        assert ".f32.e4m3.e5m2.f32.ue8m0" in scaled
        assert re.search(r", %r\d+, \{0, 0\}, %r\d+, \{0, 0\};", scaled)


def test_predicated_overwrite_of_one_qmma_scale_is_not_unity():
    ptx = lift_ptx([
        "LDC.64 R2, c[0x0][0x380]", "LDC R6, c[0x0][0x390]",
        "ISETP.NE.AND P0, PT, R6, RZ, PT",
        "LDG.E.128 R8, [R2.64]", "LDG.E.64 R12, [R2.64+0x10]",
        "LDG.E.128 R16, [R2.64+0x20]", "MOV R20, 0x7f7f7f7f",
        "@P0 MOV R20, 0x80808080", "MOV R21, 0x7f7f7f7f",
        "QMMA.SF.16832.F32.E4M3.E5M2.E8 R16, R8, R12, R16, R20, R21, URZ",
        "STG.E.128 [R2.64+0x40], R16",
    ], 120)
    assert ".block_scale.scale_vec::1X" in ptx


def test_ptxas_zero_selectors_roundtrip_registered_scales(tmp_path):
    import os
    import shutil
    import subprocess

    assembler = os.environ.get("PTXAS") or shutil.which("ptxas")
    if not assembler or "sm_120a" not in subprocess.check_output([assembler, "--help"], text=True):
        pytest.skip("requires a ptxas with the original sm_120a instruction")
    cubin = tmp_path / "probe.cubin"
    fixture = Path(__file__).with_name("qmma_block_scale.ptx")
    subprocess.run([assembler, "-arch=sm_120a", fixture, "-o", cubin], check=True)
    decoder = Path(assembler).resolve().with_name("cuobjdump")
    sass = subprocess.check_output([decoder, "-sass", cubin], text=True)
    assert re.search(r"QMMA\.SF\.16832\.F32\.E4M3\.E5M2\.E8[^;]+, URZ\s*;", sass)
    elf = Elf(cubin)
    out = io.StringIO()
    lifter = NVVMLifter(elf)
    lifter.lift_module(Module("qmma", SaSSParser(sass, elf)), out)
    assert not lifter.placeholder_log
    result = llvm.parse_assembly(out.getvalue())
    result.verify()
    assert ".block_scale.scale_vec::1X.f32.e4m3.e5m2.f32.ue8m0" in str(result)
