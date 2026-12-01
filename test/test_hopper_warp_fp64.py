import io
import os
import shutil
import subprocess

from llvmlite import binding as llvm
import pytest

from lift.lifter_nvvm import NVVMLifter
from parse.parser import SaSSParser
from sir.module import Module
from utils.elf import Elf


def warp_atom_ptx(k):
    # Each lane has 16 available input doubles and four output doubles.
    a_count, b_count = 16 * k // 32, 8 * k // 32
    total = a_count + b_count + 4
    def fragment(first, count):
        return "{" + ", ".join(f"%v{i}" for i in range(first, first + count)) + "}"
    lines = [".version 8.1", ".target sm_90a", ".address_size 64",
             ".visible .entry f64mma(.param .u64 src, .param .u64 dst) {",
             f".reg .f64 %v<{total}>, %d<4>;", ".reg .u32 %lane;", ".reg .u64 %in, %out, %off;",
             "ld.param.u64 %in, [src];", "ld.param.u64 %out, [dst];", "mov.u32 %lane, %tid.x;",
             "mul.wide.u32 %off, %lane, 128;", "add.u64 %in, %in, %off;",
             "mul.wide.u32 %off, %lane, 32;", "add.u64 %out, %out, %off;"]
    lines.extend(f"ld.global.f64 %v{i}, [%in+{8*i}];" for i in range(total))
    operands = ["{%d0,%d1,%d2,%d3}", fragment(0, a_count), fragment(a_count, b_count),
                fragment(a_count + b_count, 4)]
    lines.append(f"mma.sync.aligned.m16n8k{k}.row.col.f64.f64.f64.f64 " + ", ".join(operands) + ";")
    lines.extend(f"st.global.f64 [%out+{8*i}], %d{i};" for i in range(4))
    return "\n".join(lines + ["ret;", "}"]) + "\n"


@pytest.mark.parametrize("k", [4, 8, 16])
def test_original_hopper_fp64_warp_fragments(tmp_path, k):
    assembler = os.environ.get("PTXAS") or shutil.which("ptxas")
    dump = os.environ.get("CUOBJDUMP") or shutil.which("cuobjdump")
    if not assembler or not dump:
        pytest.skip("needs the CUDA toolkit to produce an original Hopper cubin")
    ptx, cubin = tmp_path / "atom.ptx", tmp_path / "atom.cubin"
    ptx.write_text(warp_atom_ptx(k))
    subprocess.run([assembler, "-arch=sm_90a", ptx, "-o", cubin], check=True)
    sass = subprocess.check_output([dump, "-sass", cubin], text=True)
    assert sass.count(f"DMMA.16x8x{k} ") == 1
    elf = Elf(cubin)
    lifter = NVVMLifter(elf)
    output = io.StringIO()
    lifter.lift_module(Module("warp_atom", SaSSParser(sass, elf)), output)
    assert not lifter.placeholder_log
    ir = llvm.parse_assembly(output.getvalue())
    ir.verify()
    intrinsic = f"llvm.nvvm.mma.m16n8k{k}.row.col.f64"
    calls = [ins for block in ir.get_function("f64mma").blocks for ins in block.instructions
             if ins.opcode == "call" and list(ins.operands)[-1].name == intrinsic]
    assert len(calls) == 1
    assert [str(v.type) for v in list(calls[0].operands)[:-1]] == ["double"] * (3 * k // 4 + 4)
    assert [str(t) for t in calls[0].type.elements] == ["double"] * 4
