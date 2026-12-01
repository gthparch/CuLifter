import io
from pathlib import Path
import shutil
import subprocess

import pytest
from llvmlite import binding as llvm

from lift.lifter_nvvm import NVVMLifter
from parse.parser import SaSSParser
from sir.module import Module
from utils.elf import Elf


def test_dense_sm80_bf16_k8_keeps_packed_registers_and_four_accumulators(tmp_path):
    nvcc, dump = shutil.which("nvcc"), shutil.which("cuobjdump")
    if not nvcc or not dump:
        pytest.skip("requires the CUDA Toolkit to compile the original SM80 atom")
    source = Path(__file__).parent / "sm90_synth/hmma1688bf16/kernel.cu"
    cubin = tmp_path / "atom.cubin"
    subprocess.run([nvcc, "-arch=sm_80", "-cubin", source, "-o", cubin], check=True)
    sass = subprocess.check_output([dump, "-sass", cubin], text=True)
    assert sass.count("HMMA.1688.F32.BF16") == 1
    elf = Elf(cubin)
    module = Module("bf16", SaSSParser(sass, elf))
    lifter = NVVMLifter(elf)
    output = io.StringIO()
    lifter.lift_module(module, output)
    assert not lifter.placeholder_log
    ir = llvm.parse_assembly(output.getvalue())
    ir.verify()
    name = "llvm.nvvm.mma.m16n8k8.row.col.bf16"
    calls = [list(inst.operands) for block in ir.get_function("kern_hmma1688bf16").blocks
             for inst in block.instructions if inst.opcode == "call" and list(inst.operands)[-1].name == name]
    assert len(calls) == 1
    assert [str(op.type) for op in calls[0][:-1]] == ["i32"] * 3 + ["float"] * 4
