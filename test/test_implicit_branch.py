import io

from llvmlite import binding as llvm
import pytest

from lift.lifter_nvvm import NVVMLifter
from .test_nvvm_sass_regressions import FIXTURES, parse_kernel
from utils.elf import Elf


@pytest.mark.parametrize("modifier", ["NOT_TID0", "TID0"])
def test_implicit_thread_condition_preserves_the_fallthrough(modifier):
    # In SM100 NVJET the guarded instruction is a TMEM release. Use a store
    # here to check that the branch alone signals missing semantics.
    lines=["LDC.64 R2, c[0x0][0x380]", "MOV R0, 0x9", f"BRA.U.{modifier} 0x40",
           "STG.E [R2.64], R0", "STG.E [R2.64+0x4], R0"]
    elf=Elf(FIXTURES/"test_call_sm100.elf")
    module=parse_kernel(lines,100,"test_call",elf)
    lifter=NVVMLifter(elf)
    output=io.StringIO()
    lifter.lift_module(module,output)
    ir=llvm.parse_assembly(output.getvalue())
    ir.verify()
    entry=str(ir.get_function("test_call"))
    assert len(lifter.placeholder_log)==1
    assert lifter.placeholder_log[0]["opcode"]=="BRA.U."+modifier
    assert "call i1 @sass_unsupported_bra_u_"+modifier.lower() in entry
    assert "br i1 %unresolved_branch_condition" in entry
    assert entry.count("store i32 9,")==2
