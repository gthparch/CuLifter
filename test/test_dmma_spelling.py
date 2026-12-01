"""Both disassembler spellings of a real SM80 double-precision MMA atom."""
import io
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from llvmlite import binding as llvm
from lift.lifter_nvvm import NVVMLifter
from parse.parser import SaSSParser
from sir.module import Module
from utils.elf import Elf


def test_compact_dmma_884_keeps_fp64_register_pairs(tmp_path):
    nvcc, dump = shutil.which("nvcc"), shutil.which("cuobjdump")
    if not nvcc or not dump:
        pytest.skip("requires a CUDA Toolkit with SM80 support")
    source = Path(__file__).parent / "sm90_synth/dmma884/kernel.cu"
    cubin = tmp_path / "dmma.cubin"
    subprocess.run([nvcc, "-arch=sm_80", "-cubin", source, "-o", cubin], check=True)
    sass = subprocess.check_output([dump, "-sass", cubin], text=True)
    atom = r"\bDMMA\.(?:8x8x4|884)\b"
    assert len(re.findall(atom, sass)) == 1
    outputs = []
    for spelling in ("DMMA.884", "DMMA.8x8x4"):
        elf = Elf(cubin)
        module = Module("dmma", SaSSParser(re.sub(atom, spelling, sass), elf))
        lifter = NVVMLifter(elf)
        out = io.StringIO()
        lifter.lift_module(module, out)
        assert not lifter.placeholder_log
        ir = llvm.parse_assembly(out.getvalue())
        ir.verify()
        calls = [str(inst) for f in ir.functions for block in f.blocks for inst in block.instructions
                 if inst.opcode == "call" and "@llvm.nvvm.mma.m8n8k4.row.col.f64(" in str(inst)]
        assert len(calls) == 1
        assert len(re.findall(r"\bdouble [%0-9-]", calls[0])) == 4
        outputs.append(calls[0])
    assert outputs[0] == outputs[1]
