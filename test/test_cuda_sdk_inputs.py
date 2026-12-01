"""A header-only SDK dump or a verified placeholder must never count as a lift."""
from pathlib import Path
import subprocess
import sys

import pytest

CHECK = Path(__file__).with_name("cuda_sdk") / "check_definitions.py"
ANNOTATION = '!nvvm.annotations = !{!0}\n!0 = !{ptr @example, !"kernel", i32 1}\n'


@pytest.mark.parametrize("listing, definition, valid", [
    ("Function : example", "define void @example() { ret void }\n" + ANNOTATION, True),
    ("64bit elf: sm=90", "define void @example() { ret void }\n" + ANNOTATION, False),
    ("Function : example", "declare void @example()\n" + ANNOTATION, False),
    ("Function : example", "define void @example() { ret void }\n", False),
    ("Function : example", "define void @example() { call void @sass_unsupported_xyz() ret void }\n" +
     "declare void @sass_unsupported_xyz()\n" + ANNOTATION, False),
    ("Function : example", "define void @example() { ret void }\n" +
     "define weak void @sass_unsupported_xyz() { ret void }\n" + ANNOTATION, False),
])
def test_verify_sdk_definitions(tmp_path, listing, definition, valid):
    sass = tmp_path / "input.sass"
    ir = tmp_path / "module.ll"
    sass.write_text(listing)
    ir.write_text(definition)
    result = subprocess.run([sys.executable, CHECK, sass, ir, "nvvm"], capture_output=True, text=True)
    assert (result.returncode == 0) == valid, result.stdout + result.stderr
