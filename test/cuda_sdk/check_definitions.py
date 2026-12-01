"""Reject empty IR and missing functions, including header-only ELF inputs."""
import re
import sys
from pathlib import Path

from llvmlite import binding

sass, ir, backend = sys.argv[1:]
names = set(re.findall(r"^\s*Function\s*:\s*(\S+)", Path(sass).read_text(), re.M))
source = Path(ir).read_text()
module = binding.parse_assembly(source)
defined = {fn.name for fn in module.functions if not fn.is_declaration}
if not names or names - defined:
    sys.exit(f"Missing SASS functions in IR: {sorted(names - defined)} (input count {len(names)})")
if any(fn.name.startswith("sass_unsupported_") for fn in module.functions):
    sys.exit("Unsupported SASS placeholders in verified IR")
if backend == "nvvm":
    annotated = set(re.findall(r'@"?([^"\s,]+)"?,\s*!"kernel",\s*i32 1', source))
    if not (annotated & names):
        sys.exit("No defined SASS entry annotated as an NVVM kernel")
print(f"{len(names)} SASS function(s) defined")
