"""SM90 ptxas emits PREEXIT/ACQBULK for the two griddepcontrol operations."""
import re

from .test_nvvm_sass_regressions import lift_ptx


def test_sm90_programmatic_launch_trigger_and_acquire():
    ptx = lift_ptx(["PREEXIT", "ACQBULK"], 90)
    trigger = ptx.index("griddepcontrol.launch_dependents;")
    wait = ptx.index("griddepcontrol.wait;")
    assert trigger < wait < ptx.index("cp.async.bulk.wait_group 0;")


def test_sm90_cluster_shared_and_global_proxy_fences():
    ptx = lift_ptx(["MEMBAR.ALL.GPU", "FENCE.VIEW.ASYNC.S", "FENCE.VIEW.ASYNC.G"], 90)
    assert ptx.index("membar.gl;") < ptx.index("fence.proxy.async.shared::cta;")
    assert ptx.index("fence.proxy.async.shared::cta;") < ptx.index("fence.proxy.async.global;")


def test_sm90_tensor_and_data_prefetch_preserve_64bit_addresses():
    for load, op, expected in [
        ("ULDC.64 UR4", "UTMACCTL.PF [UR4]", "prefetch.tensormap"),
        ("LDC.64 R4", "CCTL.E.PF1 [R4]", "prefetch.global.L1"),
        ("LDC.64 R4", "CCTL.E.PF2 [R4]", "prefetch.global.L2"),
    ]:
        ptx = lift_ptx([load + ", c[0x0][0x210]", op], 90)
        address = re.search(r"ld\.param\.[bu]64\s+(%rd\d+), \[test_call_param_0\]", ptx)
        assert address and f"{expected} [{address[1]}];" in ptx
