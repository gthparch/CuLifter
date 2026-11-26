import re

import pytest

from .test_nvvm_sass_regressions import lift_ptx


@pytest.mark.parametrize("count", [1, 2, 4])
@pytest.mark.parametrize("sass,modifier", [("M88", ""), ("MT88", ".trans")])
def test_sm90_matrix_registers_and_transpose(count, sass, modifier):
    ptx = lift_ptx([f"LDSM.16.{sass}.{count} R4, [RZ]", f"STSM.16.{sass}.{count} [RZ], R4"], 90)
    ld = re.search(rf"ldmatrix\.sync\.aligned\.m8n8\.x{count}{re.escape(modifier)}\.shared\.b16 "
                   r"\{([^}]+)\}, \[(%rd\d+)\]", ptx)
    assert ld and len(ld[1].split(",")) == count
    assert f"stmatrix.sync.aligned.x{count}.m8n8{modifier}.shared.b16 [{ld[2]}], {{{ld[1]}}}" in ptx
