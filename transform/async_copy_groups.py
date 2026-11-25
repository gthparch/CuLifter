"""Recover the LDGSTS completion queue before SASS control codes or users disappear."""

# A PTX thread has one cp.async group queue. If the SASS scheduler shares a
# scoreboard with other instructions, finish each copy at issue instead.
DRAIN_EACH_COPY = -1


def copy_group_boards(module):
    functions = module.functions
    commits = {f.name: [i for i in f.instructions if i.opcodes[0] == "LDGDEPBAR"]
               for f in functions}
    if not any(commits.values()):
        return {}

    # A device call can issue copies that its caller commits or waits for.
    # The physical scoreboard contract of a separately compiled callee is unknown.
    if any(i.is_call() for f in functions for i in f.instructions):
        return {f.name: DRAIN_EACH_COPY for f in functions}

    boards = {}
    for f in functions:
        if not commits[f.name]:
            continue
        slots = {i.ctl_code.WrtB for i in commits[f.name] if i.ctl_code}
        board = next(iter(slots)) if len(slots) == 1 else DRAIN_EACH_COPY
        if 0 <= board < 6 and _dedicated_board(f.instructions, board):
            boards[f.name] = board
        else:
            boards[f.name] = DRAIN_EACH_COPY
    return boards


def _dedicated_board(instructions, board):
    for inst in instructions:
        ctl = inst.ctl_code
        # A wait encoded in an instruction's stall mask also drains the board.
        # That instruction can be eliminated by SASS DCE, so retain correctness
        # with the synchronous path if the protocol uses an implicit wait.
        if ctl is None or ctl.WaitB & (1 << board) or ctl.ReadB == board:
            return False
        if inst.opcodes[0] == "LDGDEPBAR":
            if ctl.WrtB != board or inst.opcodes != ["LDGDEPBAR"] or inst.operands:
                return False
        elif ctl.WrtB == board:
            return False
        if inst.opcodes[0] == "DEPBAR" and any(op.name.upper() == f"SB{board}" for op in inst.operands):
            if (inst.opcodes != ["DEPBAR", "LE"] or len(inst.operands) != 2
                    or inst.operands[0].name.upper() != f"SB{board}"
                    or inst.operands[1].immediate_value not in range(8)):
                return False
    return True
