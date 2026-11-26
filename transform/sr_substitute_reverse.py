from transform.transform import SaSSTransform
from sir.operand import Operand
from sir.instruction import Instruction

from transform.sr_substitute import _sr_map_for_isa


PRE_HOPPER_STACK_POINTER_ISAS = frozenset({
    "sm_70", "sm_70a", "sm_75", "sm_80", "sm_80a", "sm_86", "sm_86a", "sm_89", "sm_89a",
})


class SRSubstituteReverse(SaSSTransform):
    def apply(self, module):
        print("=== Start of SRSubstituteReverse ===")
        count = 0

        isa = module.isa
        offset_to_sr = {offset: sr for sr, offset in _sr_map_for_isa(isa).items()}
        if isa in PRE_HOPPER_STACK_POINTER_ISAS:
            # Direct constant-bank operands use the stack-pointer slot.
            # Explicit S2R instructions still read the real block index.
            del offset_to_sr[0x28]

        for func in module.functions:
            for block in func.blocks:
                count += process(block.instructions, offset_to_sr)

        self.total_sr_reverse = count
        print(f"SRSubstituteReverse: processed {count} operands")
        print("=== End of SRSubstituteReverse ===")


def process(instructions, offset_to_sr):
    count = 0

    # Track which offsets have been processed and their corresponding temp register names
    offset_to_temp_reg = {}
    new_instructions = []

    for inst in instructions:
        # A wide constant load can cover several independent launch dimensions.
        # Replacing only its low word with an S2R silently zeroes the others.
        if inst.opcodes[0] in ("LDC", "ULDC", "LDCU") and len(inst.operands) == 2:
            dest, src = inst.operands
            if dest.is_reg_group and src.is_arg and (not src.is_reg or src.is_rz):
                offsets = [src.offset + 4 * i for i in range(len(dest.reg_group))]
                if any(offset in offset_to_sr for offset in offsets):
                    for i, (word, offset) in enumerate(zip(dest.reg_group, offsets)):
                        if offset in offset_to_sr:
                            source = Operand.from_reg(offset_to_sr[offset], offset_to_sr[offset])
                            opcode = "S2R"
                        else:
                            source = Operand.from_cm(f"c[0x0][{offset:#x}]", offset)
                            opcode = inst.opcodes[0]
                        new_instructions.append(Instruction(
                            id=f"{inst.id}_word{i}", opcodes=[opcode], operands=[word, source],
                            parentBB=inst.parent, pflag=inst.pflag.clone() if inst.pflag else None))
                    count += len(offsets)
                    continue
        for idx, operand in enumerate(inst.operands):
            # A register-indexed read can have the same displacement as a
            # special register while addressing an ordinary constant-bank word.
            if (not operand.is_arg or (operand.is_reg and not operand.is_rz)
                    or operand.offset not in offset_to_sr):
                continue
            offset = operand.offset

            if offset not in offset_to_temp_reg:
                sr_name = offset_to_sr[offset]
                temp_reg_name = f"sr_temp_{hex(offset)}"
                offset_to_temp_reg[offset] = temp_reg_name
                sr_operand = Operand.from_reg(sr_name, sr_name)
                temp_operand = Operand.from_reg(temp_reg_name, temp_reg_name)
                s2r_inst = Instruction(
                    id=f"s2r_{hex(offset)}",
                    opcodes=["S2R"],
                    operands=[temp_operand, sr_operand],
                    parentBB=inst.parent,
                )
                new_instructions.append(s2r_inst)
                count += 1

            temp_reg_name = offset_to_temp_reg[offset]
            new_operand = Operand.from_reg(
                temp_reg_name,
                temp_reg_name,
                suffix=operand.suffix,
                reuse=operand.reuse,
            )
            new_operand.set_type_desc(operand.get_type_desc())
            inst.operands[idx] = new_operand

        new_instructions.append(inst)

    instructions.clear()
    instructions.extend(new_instructions)

    return count
