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


def test_sm90_bulk_prefetch_uses_bytes_and_a_64bit_start():
    ptx = lift_ptx(["ULDC.64 UR4, c[0x0][0x210]", "UMOV UR6, 0x8", "UBLKPF.L2 [UR4], UR6"], 90)
    addr = re.search(r"ld\.param\.[bu]64\s+(%rd\d+), \[test_call_param_0\]", ptx)
    size = re.search(r"mov\.[bu]32\s+(%r\d+), 128;", ptx)
    assert addr and size
    assert f"cp.async.bulk.prefetch.L2.global [{addr[1]}], {size[1]};" in ptx

def test_sm90_bulk_store_publishes_shared_data_to_a_full_global_pointer():
    ptx = lift_ptx(["ULDC.64 UR4, c[0x0][0x210]", "UMOV UR7, 0x80", "UMOV UR8, 0x10",
                    "UBLKCP.G.S [UR4], [UR7], UR8"], 90)
    dst = re.search(r"ld\.param\.[bu]64\s+(%rd\d+), \[test_call_param_0\]", ptx)
    assert dst and f"cp.async.bulk.global.shared::cta.bulk_group [{dst[1]}]," in ptx
    assert "cp.async.bulk.commit_group;" in ptx and "cp.async.bulk.wait_group 0;" in ptx
    assert re.search(r"mov\.[bu]32\s+%r\d+, 256;", ptx)
    assert "mbarrier::complete_tx" not in ptx
