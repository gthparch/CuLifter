"""CUDA grid workspace ABI on the SM80 and SM90 constant-buffer layouts."""
import io
import re
import shutil
import subprocess

import pytest
from llvmlite import binding as llvm

from lift.lifter_nvvm import NVVMLifter
from parse.parser import SaSSParser
from sir.module import Module
from utils.elf import Elf


@pytest.mark.parametrize("sm", [80, 90])
def test_cooperative_grid_abi_from_real_cubin(tmp_path, sm):
    ptxas, cuobjdump = shutil.which("ptxas"), shutil.which("cuobjdump")
    if not (ptxas and cuobjdump):
        pytest.skip("requires CUDA ptxas and cuobjdump")
    ptx, cubin = tmp_path / "workspace.ptx", tmp_path / "workspace.cubin"
    ptx.write_text(f""".version 8.0
.target sm_{sm}
.address_size 64
.visible .entry workspace(.param .u64 result) {{
    .reg .u32 hi, lo, prior;
    .reg .u64 workspace, out;
    ld.param.u64 out,[result];
    mov.u32 hi,%envreg1;
    mov.u32 lo,%envreg2;
    mov.b64 workspace,{{lo,hi}};
    atom.global.add.u32 prior,[workspace+4],1;
    st.global.u32 [out],prior;
    ret;
}}
""")
    subprocess.run([ptxas, f"-arch=sm_{sm}", ptx, "-o", cubin], check=True)
    sass = subprocess.check_output([cuobjdump, "-sass", cubin], text=True)
    elf = Elf(cubin)
    lifter = NVVMLifter(elf)
    lifted = io.StringIO()
    lifter.lift_module(Module("workspace", SaSSParser(sass, elf)), lifted)
    assert not lifter.placeholder_log
    module = llvm.parse_assembly(lifted.getvalue())
    module.verify()
    text = str(module)
    assert re.search(r'asm "mov.u32 \$0, %envreg1;', text)
    assert re.search(r'asm "mov.u32 \$0, %envreg2;', text)
    assert "atomicrmw add " in text


def test_packed_grid_dimensions_preserve_both_uniform_registers():
    from sir.instruction import Instruction
    from sir.operand import Operand
    from transform.sr_substitute_reverse import process

    # CUDA 12.1 SM80 reads gridDim.y and gridDim.z together. The latter
    # contributes to the expected arrival count even for a one-CTA grid.
    inst = Instruction("test", ["ULDC", "64"], [Operand.parse("UR8"), Operand.parse("c[0x0][0x10]")])
    insts = [inst]
    process(insts, {0x10: "SR_GRID_DIM.Y", 0x14: "SR_GRID_DIM.Z"})
    assert [(i.opcodes, [op.reg for op in i.operands]) for i in insts] == [
        (["S2R"], ["UR8", "SR_GRID_DIM.Y"]), (["S2R"], ["UR9", "SR_GRID_DIM.Z"])]
