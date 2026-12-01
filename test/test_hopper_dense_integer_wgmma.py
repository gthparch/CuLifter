"""Exercise the original integer WGMMA encodings produced by the selected ptxas."""

import io
import os
import re
import shutil
import subprocess

from llvmlite import binding as llvm
import pytest

from lift.lifter_nvvm import NVVMLifter
from parse.parser import SaSSParser
from sir.module import Module
from utils.elf import Elf


def integer_atom(n, a, b, saturate):
    d = ", ".join(f"%d{i}" for i in range(n // 2))
    op = f"wgmma.mma_async.sync.aligned.m64n{n}k32"
    op += (".satfinite" if saturate else "") + f".s32.{a}.{b}"
    stores = "\n".join(f"st.global.u32 [%out+{i * 4}], %d{i};" for i in range(n // 2))
    return f"""
.version 8.4
.target sm_90a
.address_size 64
.visible .entry integer_wgmma(.param .u64 ad, .param .u64 bd, .param .u64 dst) {{
    .reg .u64 %a, %b, %out;
    .reg .b32 %d<{n // 2}>;
    ld.param.u64 %a, [ad];
    ld.param.u64 %b, [bd];
    ld.param.u64 %out, [dst];
    wgmma.fence.sync.aligned;
    {op} {{{d}}}, %a, %b, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
    {op} {{{d}}}, %a, %b, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
    {stores}
    ret;
}}
"""


@pytest.mark.parametrize("n,a,b,saturate", [
    (8, "s8", "s8", False), (64, "u8", "u8", False), (64, "s8", "u8", True),
    (128, "s8", "s8", True), (240, "u8", "s8", False), (256, "s8", "s8", False),
])
def test_dense_integer_issues_and_accumulate(tmp_path, n, a, b, saturate):
    assembler = os.environ.get("PTXAS") or shutil.which("ptxas")
    decoder = os.environ.get("CUOBJDUMP") or shutil.which("cuobjdump")
    if not assembler or not decoder:
        pytest.skip("needs CUDA Toolkit to generate the SM90a cubin")
    ptx, image = tmp_path / "source.ptx", tmp_path / "source.cubin"
    ptx.write_text(integer_atom(n, a, b, saturate))
    subprocess.run([assembler, "-arch=sm_90a", ptx, "-o", image], check=True)
    sass = subprocess.check_output([decoder, "-sass", image], text=True)
    assert sass.count(f"IGMMA.64x{n}x32.{a.upper()}.{b.upper()}") == 2
    elf = Elf(image)
    lifter = NVVMLifter(elf)
    output = io.StringIO()
    lifter.lift_module(Module("original_igmma", SaSSParser(sass, elf)), output)
    assert not lifter.placeholder_log
    module = llvm.parse_assembly(output.getvalue())
    module.verify()
    exp = f"m64n{n}k32" + (".satfinite" if saturate else "") + f".s32.{a}.{b}"
    issues = re.findall(r'wgmma\.mma_async\.sync\.aligned\.' + re.escape(exp) + r' ([^"]+);"', str(module))
    assert len(issues) == 2
    assert [line.rsplit(", ", 1)[1] for line in issues] == ["0", "1"]
    assert all(len(line.split("}")[0].split(",")) == n // 2 for line in issues)
