import re

from sir.function import Function
from sir.instruction import Instruction

from parse.parser_base import SaSSParserBase


_INSTR_LINE_RE = re.compile(
    r"^Instr\s+(?P<idx>\d+)\s+@\s+(?P<addr>0x[0-9a-fA-F]+)\s+\(\d+\)\s+-\s+(?P<body>.+?)\s*;?\s*$"
)


class SaSSParser_NVBit_SM75(SaSSParserBase):
    def __init__(self, isa, file, elf):
        super().__init__(isa, file, elf)
        self._lines = file.splitlines()

    def apply(self):
        funcs = []
        curr_func = None
        insts = []

        def finalize_current():
            nonlocal curr_func, insts
            if curr_func and insts:
                while insts and insts[-1].is_nop():
                    insts.pop()
                if not insts:
                    curr_func = None
                    insts = []
                    return
                last_inst = insts[-1]
                if not (last_inst.is_exit() or last_inst.is_return() or last_inst.is_branch()):
                    new_id = f"{int(last_inst.id, 16) + 1:04x}"
                    insts.append(Instruction(new_id, ["EXIT"], [], None, None))
                curr_func.instructions = insts
                funcs.append(curr_func)
            curr_func = None
            insts = []

        for raw_line in self._lines:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("inspecting "):
                finalize_current()
                name = self._parse_function_name(line, len("inspecting "))
                curr_func = Function(name)
                insts = []
                continue

            if line.startswith("Function "):
                finalize_current()
                name = self._parse_function_name(line, len("Function "))
                curr_func = Function(name)
                insts = []
                continue

            if curr_func is None:
                continue

            if line.startswith("kernel "):
                finalize_current()
                continue

            if line.startswith("Basic block id") or line.startswith("Basic Block ID"):
                continue

            if line.startswith("Inject ") or line.startswith("Load module"):
                continue

            match = _INSTR_LINE_RE.match(line)
            if not match:
                continue

            inst_id = f"{int(match.group('addr'), 16):04x}"
            body = match.group("body").rstrip()
            if body.endswith(";"):
                body = body[:-1].rstrip()

            opcode, pflag, rest = self.get_inst_opcode(body)
            rest = rest.replace(" ", "")
            rest = self._normalize_const_mem_operands(rest)
            rest = self._normalize_mem_operands(rest)
            operands = self.get_inst_operands(rest)
            operands = self._strip_branch_predicate(opcode, operands)
            operands_detail = ",".join(operands)
            inst = self.parse_instruction(inst_id, opcode, pflag, operands, operands_detail, curr_func)

            insts.append(inst)

        finalize_current()
        return funcs

    def _parse_function_name(self, line, prefix_len):
        content = line[prefix_len:].strip()
        if " - " in content:
            content = content.split(" - ", 1)[0].strip()
        return content

    def _strip_branch_predicate(self, opcode, operands):
        if opcode not in ("BRA", "PBRA"):
            return operands

        idx = 0
        while idx < len(operands) and self._is_predicate_operand(operands[idx]):
            idx += 1
        return operands[idx:]

    def _is_predicate_operand(self, operand):
        if operand.startswith("P") and operand[1:].isdigit():
            return True
        if operand.startswith("!P") and operand[2:].isdigit():
            return True
        if operand in ("PT", "!PT"):
            return True
        return False

    def _normalize_const_mem_operands(self, operand_str):
        # c[bank][Rn] -> c[bank][Rn+0x0]; immediate-index form needs no rewrite.
        operand_str = re.sub(
            r"c\[(0x[0-9a-fA-F]+)]\[(U?R\d+(?:\.[A-Za-z0-9]+)?)\]",
            r"c[\1][\2+0x0]",
            operand_str,
        )
        return operand_str

    def _normalize_mem_operands(self, operand_str):
        operand_str = re.sub(
            r"\[(R[0-9]+(?:\.[A-Z0-9]+)?)\+UR(\d+)\+(0x[0-9a-fA-F]+)\]",
            r"[\1+\3+UR\2]",
            operand_str,
        )
        operand_str = re.sub(
            r"\[(R[0-9]+(?:\.[A-Z0-9]+)?)\+UR(\d+)]",
            r"[\1+0x0+UR\2]",
            operand_str,
        )
        return operand_str
