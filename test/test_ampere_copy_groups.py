"""Ampere copy-group recovery, including different uses of the same physical scoreboard."""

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


TESTS = Path(__file__).parent


def lift(sass, cubin, mutate=None):
    elf = Elf(cubin)
    module = Module("copy_groups", SaSSParser(sass, elf))
    if mutate:
        mutate(module.functions[0].instructions)
    lifter = NVVMLifter(elf)
    result = io.StringIO()
    lifter.lift_module(module, result)
    assert not lifter.placeholder_log
    lifted = llvm.parse_assembly(result.getvalue())
    lifted.verify()
    return lifted


def protocol(module):
    return re.findall(r'asm sideeffect "(cp\.async\.(?:commit_group|wait_group \d+|ca\.shared\.global))',
                      str(module))


COPY = "cp.async.ca.shared.global"
COMMIT = "cp.async.commit_group"
WAIT0 = "cp.async.wait_group 0"
EXACT = [COPY, COMMIT, COPY, COMMIT, "cp.async.wait_group 1", WAIT0]


@pytest.mark.parametrize("disassembler,args", [("cuobjdump", ["-sass"]), ("nvdisasm", ["-hex"])])
def test_real_sm80_cubin_roundtrip(tmp_path, disassembler, args):
    tools = [shutil.which(tool) for tool in ("ptxas", disassembler)]
    if not all(tools):
        pytest.skip("requires ptxas and the CUDA disassembler")
    cubin = tmp_path / "input.cubin"
    subprocess.run([tools[0], "-arch=sm_80", TESTS / "addrtest/copy_groups_sm80.ptx", "-o", cubin], check=True)
    sass = subprocess.check_output([tools[1], *args, cubin], text=True)
    ir = lift(sass, cubin)
    assert protocol(ir) == EXACT
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    machine = llvm.Target.from_triple(ir.triple).create_target_machine(cpu="sm_80", features="+ptx70")
    ptx = tmp_path / "recovered.ptx"
    ptx.write_text(machine.emit_assembly(ir))
    subprocess.run([tools[0], "-arch=sm_80", ptx, "-o", tmp_path / "recovered.cubin"], check=True)


@pytest.mark.parametrize("case", ["dedicated", "renumbered", "other_wait", "shared_writer",
                                  "shared_reader", "implicit_wait", "mixed_boards", "no_control"])
def test_copy_groups_with_scheduler_variants(case):
    # The checked-in Hopper kernel uses the same Ampere instruction family.
    fixture = TESTS / "sm90_synth/ldgsts_barrier"

    def change(insts):
        commit, retry = [i for i in insts if i.opcodes == ["LDGDEPBAR"]]
        waits = [i for i in insts if i.opcodes == ["DEPBAR", "LE"]]
        if case == "renumbered":
            # Leave other scoreboard owners untouched by swapping the two physical IDs.
            for i in insts:
                ctl = i.ctl_code
                for field in ("WrtB", "ReadB"):
                    n = getattr(ctl, field)
                    if n in (0, 3):
                        setattr(ctl, field, 3 - n)
                bits = ctl.WaitB
                ctl.WaitB = (bits & ~9) | ((bits & 1) << 3) | ((bits >> 3) & 1)
            for wait in waits:
                wait.operands[0].name = "SB3"
        elif case == "other_wait":
            waits[0].operands[0].name = "SB5"
        elif case == "shared_writer":
            insts[0].ctl_code.WrtB = 0
        elif case == "shared_reader":
            insts[0].ctl_code.ReadB = 0
        elif case == "implicit_wait":
            insts[0].ctl_code.WaitB |= 1
        elif case == "mixed_boards":
            retry.ctl_code.WrtB = 3
        elif case == "no_control":
            commit.ctl_code = None

    ir = lift((fixture / "kernel.sass").read_text(), fixture / "kernel.cubin", change)
    expected = EXACT if case in ("dedicated", "renumbered") else [COPY, COMMIT, WAIT0] * 2
    if case == "other_wait":
        expected = [COPY, COMMIT, COPY, COMMIT, WAIT0]
    assert protocol(ir) == expected

@pytest.mark.parametrize("guard,zero", [("PT", False), ("!PT", True)])
def test_ldgsts_constant_source_predicate(guard, zero):
    fixture = TESTS / "sm90_synth/ldgsts_barrier"
    sass = (fixture / "kernel.sass").read_text()
    sass, n = re.subn(r"(LDGSTS\.E \[R9\], desc\[UR6\]\[R2\.64\])", r"\1, " + guard, sass)
    assert n == 1
    calls = [s for s in str(lift(sass, fixture / "kernel.cubin")).splitlines() if "cp.async.ca.shared.global" in s]
    assert len(calls) == 2
    assert ("4, $2;" in calls[0] and "i32 0)" in calls[0]) == zero
    assert "4;" in calls[1]
