import re
import shutil
import subprocess

import pytest
from llvmlite import binding as llvm

from .test_ampere_copy_groups import lift
from .test_nvvm_sass_regressions import lift_ptx


@pytest.mark.parametrize("count", [1, 2, 4])
@pytest.mark.parametrize("sass,modifier", [("M88", ""), ("MT88", ".trans")])
def test_sm90_matrix_registers_and_transpose(count, sass, modifier):
    ptx = lift_ptx([f"LDSM.16.{sass}.{count} R4, [RZ]", f"STSM.16.{sass}.{count} [RZ], R4"], 90)
    ld = re.search(rf"ldmatrix\.sync\.aligned\.m8n8\.x{count}{re.escape(modifier)}\.shared\.b16 "
                   r"\{([^}]+)\}, \[(%rd\d+)\]", ptx)
    assert ld and len(ld[1].split(",")) == count
    assert f"stmatrix.sync.aligned.x{count}.m8n8{modifier}.shared.b16 [{ld[2]}], {{{ld[1]}}}" in ptx


@pytest.mark.parametrize("count", [1, 2, 4])
@pytest.mark.parametrize("modifier,sass", [("", "M88"), (".trans", "MT88")])
def test_sm80_ldmatrix_cubin_roundtrip(tmp_path, count, modifier, sass):
    if not all(shutil.which(tool) for tool in ("ptxas", "cuobjdump")):
        pytest.skip("requires ptxas and cuobjdump")
    registers = ", ".join(f"v{i}" for i in range(count))
    stores = "".join(f"st.global.b32 [out+{4*i}], v{i};\n" for i in range(count))
    op = f"ldmatrix.sync.aligned.m8n8.x{count}{modifier}.shared.b16"
    src = tmp_path / "matrix.ptx"
    src.write_text(f""".version 7.0
.target sm_80
.address_size 64
.visible .entry probe(.param .u32 row_addr, .param .u64 result) {{
    .reg .u32 row; .reg .b32 v<{count}>; .reg .u64 out;
    ld.param.u32 row, [row_addr];
    ld.param.u64 out, [result];
    {op} {{{registers}}}, [row];
    {stores}
    ret;
}}
""")
    original = src.with_suffix(".cubin")
    subprocess.run(["ptxas", "-arch=sm_80", src, "-o", original], check=True)
    listing = subprocess.check_output(["cuobjdump", "-sass", original], text=True)
    width = r"(?:\.1)?" if count == 1 else rf"\.{count}"
    expected = rf"\bLDSM\.16\.{sass}{width}\s"
    assert re.search(expected, listing)
    ir = lift(listing, original)
    assert op in str(ir)
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    target = llvm.Target.from_triple(ir.triple).create_target_machine(cpu="sm_80", features="+ptx70")
    recovered = tmp_path / "recovered.ptx"
    recovered.write_text(target.emit_assembly(ir))
    cubin = recovered.with_suffix(".cubin")
    subprocess.run(["ptxas", "-arch=sm_80", recovered, "-o", cubin], check=True)
    assert re.search(expected, subprocess.check_output(["cuobjdump", "-sass", cubin], text=True))
