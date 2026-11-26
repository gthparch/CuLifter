"""Match multiple interleaved CTA-group-1 allocation lifetimes before SSA."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sir.instruction import Instruction
from sir.operand import Operand
from transform.tmem_pair import _compile, _match, _registers, _unknown_control_target


class _Unproven(Exception):
    """A caller, address or SW-state operation falls outside the proved protocol."""


def _require(condition):
    if not condition:
        raise _Unproven


_TRAPS = [_compile(["BPT.TRAP 0x1", *copy_pc, "IMAD.MOV.U32 R3, RZ, RZ, 0x0", "RET.REL.NODEC R2 0x0"])
          for copy_pc in ([], ["IMAD.MOV.U32 R2, RZ, RZ, R4"])]


@dataclass(frozen=True)
class _ColumnParameter:
    offset: int


def _column_operand(columns):
    if isinstance(columns, _ColumnParameter):
        return Operand.parse(f"c[0x0][{columns.offset:#x}]")
    return Operand.from_immediate(str(columns), columns)


class _Flow:
    """Prove register values over direct branches and validated trap calls."""

    def __init__(self, insts):
        self.insts = insts
        self.pc = {int(inst.id, 16): i for i, inst in enumerate(insts)}
        self.pred = [set() for _ in insts]
        self.defs = [_registers(inst.get_defs()) for inst in insts]
        self.groups = {}
        self.values = {}
        self.first_warp_edges = {}
        syncs, calls, stubs = {}, {}, {}
        for i, inst in enumerate(insts):
            op = inst.opcodes[0]
            _require(not _unknown_control_target(inst) and op not in ("SSY", "PRET", "BREAK", "BMOV"))
            if op == "BSSY":
                _require(inst.opcodes[1:] in ([], ["RECONVERGENT"]) and not inst.pflag and len(inst.operands) == 2)
                key = inst.operands[0].name
                _require(key not in syncs)
                syncs[key] = (self.target(i), inst.opcodes[1:])
            if op == "BSYNC":
                _require(not inst.pflag and len(inst.operands) == 1 and
                         syncs.pop(inst.operands[0].name, None) == (i + 1, inst.opcodes[1:]))
            if inst.is_call():
                # Each direct call is to a returning ptxas trap stub. Model
                # its register clobber at this call, avoiding spurious edges
                # between separate callers of the same cold routine.
                dst = self.target(i)
                _require(inst.opcodes == ["CALL", "REL", "NOINC"] and not inst.pflag)
                for pattern in _TRAPS:
                    trap = _match(pattern, insts, dst, self.pc)
                    if trap:
                        break
                else:
                    raise _Unproven
                regs = trap[2]
                _require(int(regs["R3"][1:]) == int(regs["R2"][1:]) + 1)
                self.defs[i].add(regs["R3"])
                if "R4" in regs:
                    self.defs[i].add(regs["R2"])
                calls[i] = regs.get("R4", regs["R2"])
                stubs[dst] = dst + len(pattern) - 1
            if inst.is_branch():
                self.pred[self.target(i)].add(i)
            terminal = (inst.is_return() or (inst.is_exit() and not inst.operands) or
                        (op == "BRA" and len(inst.operands) == 1))
            if i + 1 < len(insts) and (not terminal or inst.pflag):
                self.pred[i + 1].add(i)
        _require(not syncs)
        _require({i for i, inst in enumerate(insts) if inst.is_return()} == set(stubs.values()))
        for dst, end in stubs.items():
            _require(not self.pred[dst] and all(self.pred[i] == {i - 1} for i in range(dst + 1, end + 1)))
        for i, reg in calls.items():
            _require(i + 1 < len(insts) and self.value(i, reg) == int(insts[i + 1].id, 16))

    def target(self, i):
        _require(self.insts[i].operands)
        target = self.insts[i].operands[-1].immediate_value
        _require(target in self.pc)
        return self.pc[target]

    def single_entry(self, start, end):
        for i in range(start + 1, end):
            _require(all(start <= p < end for p in self.pred[i]))

    def previous_events(self, site, events):
        # Trap paths cannot execute the next lifetime. _Flow checked that
        # every direct call in this kernel enters an unconditional BPT.TRAP.
        found = set()
        for first_warp in (True, False):
            visited, pending = set(), [site]
            while pending:
                successor = pending.pop()
                for i in self.pred[successor]:
                    if i in visited or self.insts[i].is_call():
                        continue
                    if not self.warp_edge(i, successor, first_warp):
                        continue
                    visited.add(i)
                    if i in events:
                        found.add(i)
                    elif i == 0:
                        found.add(None)
                    else:
                        pending.append(i)
        return found

    def warp_edge(self, i, successor, first_warp):
        inst = self.insts[i]
        if inst.opcodes not in (["BRA"], ["EXIT"]) or not inst.pflag:
            return True
        if i not in self.first_warp_edges:
            try:
                condition = self.value(i, inst.pflag.reg)
            except _Unproven:
                condition = None
            self.first_warp_edges[i] = (bool(inst.pflag.is_not_reg) if condition == "outside-first-warp" else None)
        taken_in_first_warp = self.first_warp_edges[i]
        if taken_in_first_warp is None:
            return True
        branch_taken = first_warp == taken_in_first_warp
        if inst.is_exit():
            return not branch_taken
        return (self.target(i) == successor) == branch_taken

    def writers(self, site, reg):
        pending, seen, found = list(self.pred[site]), set(), set()
        _require(site != 0 and pending)
        while pending:
            i = pending.pop()
            if i in seen:
                continue
            seen.add(i)
            if reg in self.defs[i]:
                _require(not self.insts[i].pflag)
                found.add(i)
            else:
                _require(i != 0 and self.pred[i])
                pending.extend(self.pred[i])
        _require(found)
        return found

    def value(self, site, reg, active=frozenset()):
        if reg in ("RZ", "URZ"):
            return 0
        key = (site, reg)
        if key in self.values:
            return self.values[key]
        _require(key not in active and len(active) < 32)
        values = {self.definition(i, reg, active | {key}) for i in self.writers(site, reg)}
        _require(len(values) == 1)
        self.values[key] = values.pop()
        return self.values[key]

    def address(self, site, operand, active=frozenset()):
        _require(operand.is_mem_addr and not (operand.index_reg or operand.prefix or operand.suffix or operand.desc_reg)
                 and (operand.offset is None or isinstance(operand.offset, int)))
        base = self.value(site, operand.reg, active)
        _require(isinstance(base, tuple) and base[0] == "ranked")
        return base[1] + (operand.offset or 0)

    def definition(self, i, reg, active):
        # Only the small expression language used by ptxas to construct
        # cluster-local addresses, group numbers and ownership bits.
        inst = self.insts[i]
        opcode = ".".join(inst.opcodes)
        operands = inst.operands

        def arg(n):
            op = operands[n]
            if op.is_immediate:
                _require(isinstance(op.immediate_value, int))
                return op.immediate_value
            _require(op.reg and op.name.removesuffix(".reuse") == op.reg)
            return self.value(i, op.reg, active)

        if i in self.groups and reg == operands[1].reg:
            return ("group", self.groups[i])
        _require(operands and operands[0].name == reg)
        if opcode in ("S2R", "S2UR") and len(operands) == 2 and operands[1].name == "SR_CgaCtaId":
            return "rank"
        if opcode == "S2R" and len(operands) == 2 and operands[1].name == "SR_TID.X":
            return "thread-x"
        if (opcode in ("ISETP.GT.U32.AND", "ISETP.GE.U32.AND") and len(operands) == 5 and
                operands[1].name == operands[4].name == "PT" and arg(2) == "thread-x" and
                arg(3) == (31 if opcode.startswith("ISETP.GT.") else 32)):
            return "outside-first-warp"
        # ptxas also materializes integer ownership masks as FP16 subnormals.
        if (opcode == "HFMA2" and len(operands) == 5 and operands[1].name == "-RZ" and
                operands[2].name == "RZ" and operands[3].is_immediate and operands[4].is_immediate and
                operands[3].immediate_value == 0 and 0 < operands[4].immediate_value < 2**-14):
            return Operand.pack_half2_from_immediates(operands[4].immediate_value, operands[3].immediate_value)
        if opcode == "LDC" and len(operands) == 2:
            op = operands[1]
            if op.is_const_mem and op.const_mem_bank == 0 and not op.reg and not op.index_reg:
                return _ColumnParameter(op.offset)
        if opcode == "SHF.R.S32.HI" and len(operands) == 4 and operands[1].name == "RZ" and arg(2) == 5:
            return ("units", arg(3))
        if opcode == "LOP3.LUT" and len(operands) == 6 and operands[3].name == "RZ" and operands[5].name == "!PT":
            if operands[1].name == "RZ" and arg(4) == 0x33:
                return ("not", arg(2))
            if operands[2].is_immediate and arg(2) == 0xffff and arg(4) == 0xc0:
                return ("low16", arg(1))
        if opcode in ("MOV", "UMOV") and len(operands) == 2:
            return arg(1)
        if (opcode in ("IMAD.MOV.U32", "IMAD.U32") and len(operands) == 4 and
                operands[1].name == operands[2].name == "RZ"):
            return arg(3)
        if opcode in ("LEA", "ULEA") and len(operands) == 4 and arg(3) == 24 and arg(1) == "rank":
            offset = arg(2)
            _require(isinstance(offset, int))
            return ("ranked", offset)
        if opcode == "LDS" and len(operands) == 2:
            return ("handle", self.address(i, operands[1], active), i)
        if opcode == "LDS.U8" and len(operands) == 2:
            return ("byte", self.address(i, operands[1], active))
        if (opcode == "IADD3" and len(operands) == 6 and operands[1].name == operands[2].name == "PT"
                and operands[5].name == "RZ"):
            return ("add", arg(3), arg(4))
        if opcode == "VIADD" and len(operands) == 3:
            return ("add", arg(1), arg(2))
        if opcode == "SHF.L.U32" and len(operands) == 4 and operands[3].name == "RZ":
            return ("shl", arg(1), arg(2))
        if opcode == "IMAD.SHL.U32" and len(operands) == 4 and arg(2) == 32 and operands[3].name == "RZ":
            return ("columns", arg(1))
        if (opcode == "LOP3.LUT" and len(operands) == 6 and operands[3].name == "RZ"
                and arg(4) == 0xfc and operands[5].name == "!PT"):
            return ("or", arg(1), arg(2))
        if (opcode == "ISETP.NE.AND" and len(operands) == 5 and operands[1].name == "PT" and
                operands[3].name == "RZ" and operands[4].name == "PT"):
            return ("nonzero", arg(2))
        raise _Unproven


@lru_cache(maxsize=1)
def _protocols():
    from transform.tmem_column import _aligned_patterns
    allocs, frees = [], []
    for form, guarded in (("unit", False), ("aligned", False), ("129_unit_gpr", True), ("129_multi_gpr", True)):
        alloc, free = _aligned_patterns(form)
        lines = [line for line, _ in alloc]
        begin = next(i for i, line in enumerate(lines) if line.startswith("ELECT "))
        core = lines[begin:lines.index("found:") + 1]
        allocs.append((guarded, _compile(core)))
        if not guarded:
            allocs.append((guarded, _compile([core[0], "NOP", *core[1:]])))
            # Later allocations can reload CTA rank in the elected arm and
            # overwrite that register with the ownership-map address.
            if form == "unit":
                allocs.append((False, _compile([core[0], "UMOV UR10, STATIC_DST",
                                                "ULEA UR10, UR9, UR10, 0x18", "NOP", *core[1:]])))
            ranked = core.copy()
            ranked.insert(2, "S2UR UR5, SR_CgaCtaId")
            lea = ranked.index("ULEA UR5, UR9, UR4, 0x18")
            ranked.pop(lea)
            ranked.insert(ranked.index("DEPBAR.LE SB0, 0x36"), "ULEA UR5, UR5, UR4, 0x18")
            for padding in range(4):
                allocs.append((guarded, _compile([ranked[0], *(["NOP"] * padding), *ranked[1:]])))
            # ptxas can give the first find and retry separate write barriers.
            split = core.copy()
            barrier = "DEPBAR.LE SB0, 0x36"
            split[split.index(barrier)] = "DEPBAR.LE SB1, 0x36"
            allocs.append((guarded, _compile(split)))
        # The compiler schedules the publication-slot and mask loads among
        # independent instructions. Prove those reaching values at the first
        # ownership-map load; match the checks and release mask from there.
        lines = [line for line, _ in free]
        start = next(i for i, line in enumerate(lines)
                     if line.startswith(("LDS R5, [UR9]", "LDS R3, [UR9+0x14]")))
        end = lines.index("UTCATOMSWS.AND URZ, UR4")
        release = lines[start:end + 1]
        single_unit = form in ("unit", "129_unit_gpr")
        frees.append((guarded, single_unit, "R0", _compile(release)))
        if form == "unit":
            tail = {"IMAD.U32 R2, RZ, RZ, UR4": "IMAD.U32 R3, RZ, RZ, UR4",
                    "REDUX UR6, R2": "REDUX UR6, R3"}
            frees.append((False, True, "R0", _compile([tail.get(line, line) for line in release])))
        if form == "129_unit_gpr":
            # An ordinary register addresses the map. The incoming handle's
            # register is recycled as the low-half check after its last use.
            gpr = {"LDS R5, [UR9]": "LDS R5, [R9]",
                   "LOP3.LUT R0, R0, 0xffff, RZ, 0xc0, !PT": "LOP3.LUT R0, R8, 0xffff, RZ, 0xc0, !PT",
                   "LOP3.LUT R3, R0, 0xffff, R5, 0x80, !PT": "LOP3.LUT R8, R0, 0xffff, R5, 0x80, !PT",
                   "ISETP.NE.AND P0, PT, R3, R2, PT": "ISETP.NE.AND P0, PT, R8, R2, PT"}
            frees.append((True, True, "R8", _compile([gpr.get(line, line) for line in release])))
    directory = Path(__file__).with_name("patterns")
    dynamic_alloc = (directory / "tmem_single_param_alloc.sass").read_text().splitlines()
    allocs.append((False, _compile(dynamic_alloc)))
    dynamic_free = (directory / "tmem_single_param_free.sass").read_text().splitlines()
    frees.append((False, False, None, _compile(dynamic_free)))
    return allocs, frees


def _at_atom(pattern, insts, atom, by_pc):
    start = atom - next(i for i, (line, _) in enumerate(pattern) if line.startswith("UTCATOMSWS"))
    if start >= 0:
        match = _match(pattern, insts, start, by_pc)
        if match:
            return start, match[2]


@dataclass(frozen=True)
class _Allocation:
    guarded: bool
    slot: int
    columns: int | _ColumnParameter
    first: int
    retry: int
    elect: int
    join: int


def _release_join(flow, elect):
    # ptxas can start the next election immediately after the preceding
    # collective release. Only the successful free and its two trap exits
    # may feed this join. All release protocols are checked before rewriting.
    predecessors = flow.pred[elect]
    if len(predecessors) != 3:
        return False
    success = []
    for i in predecessors:
        if flow.insts[i].is_call():
            continue
        if flow.insts[i].opcodes != ["BRA"] or flow.insts[i].pflag or not i:
            return False
        if not flow.insts[i - 1].is_call():
            success.append(i)
    if len(success) != 1:
        return False
    i, = success
    free = i - 1
    while free >= 0 and ".".join(flow.insts[free].opcodes) in (
            "ISETP.EQ.U32.AND", "IMAD.U32", "ATOMS.AND", "NOP"):
        free -= 1
    if free < 0 or flow.insts[free].opcodes != ["UTCATOMSWS", "AND"]:
        return False
    flow.single_entry(free, i + 1)
    return True


def _allocation(flow, first, retry, guarded_bytes, static_bytes):
    insts = flow.insts
    for guarded, pattern in _protocols()[0]:
        match = _at_atom(pattern, insts, first, flow.pc)
        if match:
            break
    else:
        raise _Unproven
    elect, regs = match
    if "SB1" in regs:
        for i, name in ((first, "SB1"), (retry, "SB0")):
            control = insts[i].ctl_code
            _require(control and control.WrtB == int(regs[name][2:]))
    found = flow.pc[regs["@found"]]
    join = flow.pc[regs["@sync" if guarded else "@join"]]
    if "NCOLS" in regs:
        columns = _ColumnParameter(regs["NCOLS"])
        _require(columns.offset % 4 == 0)
        mask = ("not", ("shl", -1, ("units", columns)))
    else:
        units = regs.get("UNITS", 1)
        _require(units in (1, 2, 4, 8, 16))
        columns = 32 * units
        mask = (1 << units) - 1
        _require(regs.get("MASK", 1) == mask)
    _require(first < retry < found < join)
    _require(insts[join].opcodes == ["WARPSYNC", "ALL"] and not insts[join].pflag)
    _require(elect > 0)
    start = elect - 1
    if guarded:
        guard = insts[start]
        _require(guard.opcodes == ["BRA"] and guard.pflag and not guard.pflag.is_not_reg and
                 flow.value(start, guard.pflag.reg) == ("nonzero", ("byte", 0x40)))
        cold = flow.target(start)
        _require(found < cold < join and insts[cold - 1].opcodes == ["BRA"] and
                 not insts[cold - 1].pflag and flow.target(cold - 1) == join)
        end = cold - 1
        # Find the warp convergence point before the permit check. Between
        # it and the branch ptxas only computes addresses and tests the byte.
        start -= 1
        while start >= 0 and ".".join(insts[start].opcodes) in (
                "NOP", "MOV", "UMOV", "LEA", "ULEA", "S2R", "LDS.U8", "ISETP.NE.AND"):
            _require(not insts[start].pflag)
            start -= 1
    else:
        end = join
    _require(start >= 0)
    boundary = insts[start]
    synced = not boundary.pflag and (boundary.opcodes == ["WARPSYNC", "ALL"] or
             (not guarded and boundary.opcodes == ["BAR", "SYNC", "DEFER_BLOCKING"] and
              len(boundary.operands) == 2 and boundary.operands[1].immediate_value == 32))
    if not synced:
        _require(not guarded and _release_join(flow, elect))
        start = elect
    flow.single_entry(start, join)

    # Both successful FIND edges produce the same symbolic group. Follow it
    # through the success-path shifts, packed masks and handle store.
    flow.groups[first] = flow.groups[retry] = first
    group = ("group", first)
    stores, bitmaps = [], []
    for i in range(found, end):
        inst = insts[i]
        _require(not inst.pflag)
        if inst.opcodes == ["STS"]:
            _require(len(inst.operands) == 2)
            addr, src = inst.operands
            _require(src.name == src.reg and flow.value(i, src.reg) == ("columns", group))
            stores.append(flow.address(i, addr))
        elif inst.opcodes == ["ATOMS", "OR"]:
            _require(len(inst.operands) == 3)
            dest, addr, src = inst.operands
            _require(dest.name == "RZ" and src.name == src.reg)
            bitmaps.append((flow.address(i, addr), flow.value(i, src.reg)))
        else:
            _require(".".join(inst.opcodes) in ("VIADD", "IADD3", "SHF.L.U32", "IMAD.SHL.U32", "MOV", "UMOV", "LEA", "ULEA", "LOP3.LUT"))
    run = ("shl", mask, group)
    if guarded:
        expected = [(0x50, ("or", ("shl", 1, ("add", group, 16)), run))]
    else:
        expected = [(0x54, run), (0x58, ("shl", 1, group))]
    _require(len(stores) == 1 and bitmaps == expected)
    slot, = stores
    _require(0x400 <= slot < 1 << 24 and slot % 4 == 0 and slot + 4 <= (guarded_bytes if guarded else static_bytes))
    if guarded:
        # A denied permit writes -1 to the very same slot before its trap.
        _require(insts[join - 1].is_call())
        sentinels = []
        for i in range(cold, join - 1):
            inst = insts[i]
            _require(not inst.pflag)
            if inst.opcodes == ["STS"]:
                _require(len(inst.operands) == 2)
                addr, src = inst.operands
                _require(src.name == src.reg and flow.value(i, src.reg) in (-1, 0xffffffff))
                sentinels.append(flow.address(i, addr))
            else:
                _require(".".join(inst.opcodes) in ("LEA", "MOV", "IMAD.MOV.U32"))
        _require(sentinels == [slot])
    return _Allocation(guarded, slot, columns, first, retry, elect, join)


def _release(flow, free, guarded):
    insts = flow.insts
    for form_guarded, single_unit, handle_reg, pattern in _protocols()[1]:
        if form_guarded == guarded:
            match = _at_atom(pattern, insts, free, flow.pc)
            if match:
                start, regs = match
                break
    else:
        raise _Unproven
    flow.single_entry(start, free + 1)
    for label in ("@bad_run", "@bad_start"):
        target = flow.pc.get(regs[label])
        _require(target is not None and target > free and target + 1 < len(insts) and
                 insts[target].opcodes == ["MOV"] and insts[target + 1].is_call())
    _require(flow.address(start, insts[start].operands[1]) == (0x50 if guarded else 0x54))
    # The incoming handle comes from the same ranked shared slot as the store.
    # The release uses its low 16 bits to compute the freed group.
    if handle_reg is None:
        # The dynamic release template checks both mask values and both trap
        # branches. Its incoming count must come from the same parameter as
        # allocation, and its handle from that allocation's published slot.
        truncated = flow.value(start, regs["R0"])
        units = flow.value(start, regs["R9"])
        _require(isinstance(truncated, tuple) and truncated[0] == "low16")
        loaded = truncated[1]
        _require(isinstance(loaded, tuple) and loaded[0] == "handle")
        _require(isinstance(units, tuple) and units[0] == "units" and isinstance(units[1], _ColumnParameter))
        _require(flow.value(start, regs["R4"]) == -1)
        return loaded[1], units[1], loaded[2]
    loaded = flow.value(start, regs[handle_reg])
    _require(isinstance(loaded, tuple) and loaded[0] == "handle")
    mask = flow.value(start, regs["R3" if guarded else "R5"])
    _require(mask in (1, 3, 15, 255, 65535))
    if single_unit:
        _require(mask == 1)
    elif guarded:
        _require(flow.value(start, regs["R7"]) == 1)
    return loaded[1], 32 * mask.bit_length(), loaded[2]


def recover_lifetimes(insts, sites, guarded_bytes, static_bytes):
    """Recover the whole set; return whether the CUDA 12.9 entry needs guard initialization."""
    try:
        finds = [i for i in sites if insts[i].opcodes == ["UTCATOMSWS", "FIND_AND_SET", "ALIGN"]]
        frees = [i for i in sites if insts[i].opcodes == ["UTCATOMSWS", "AND"]]
        _require(len(finds) == 2 * len(frees) and len(sites) == len(finds) + len(frees) and frees)
        flow = _Flow(insts)
        allocs, releases = [], []
        for first, retry in zip(finds[::2], finds[1::2]):
            alloc = _allocation(flow, first, retry, guarded_bytes, static_bytes)
            _require(int(insts[alloc.elect].id, 16) + 1 not in flow.pc)
            allocs.append(alloc)
        guarded = allocs[0].guarded
        _require(all(alloc.guarded == guarded for alloc in allocs))
        for free in frees:
            slot, columns, load = _release(flow, free, guarded)
            releases.append((free, slot, columns, load))

        for slot in {alloc.slot for alloc in allocs}:
            lifetimes = [alloc for alloc in allocs if alloc.slot == slot]
            ends = [release for release in releases if release[1] == slot]
            _require(len(ends) == len(lifetimes))
            free_events = {free for free, _, _, _ in ends}
            events = {a.join for a in lifetimes} | free_events
            for i, (a, (free, _, columns, load)) in enumerate(zip(lifetimes, ends)):
                _require(a.join < load <= free and a.columns == columns)
                if len(lifetimes) > 1:
                    _require((not i or ends[i - 1][0] < a.elect) and
                             flow.previous_events(a.elect, events) <= (free_events | {None}) and
                             flow.previous_events(load, events) == {a.join} and
                             flow.previous_events(free, events) == {a.join})
    except _Unproven:
        return False

    # Defer every edit until the entire set matches. Visit elections in
    # reverse program order so insertion does not invalidate instruction indices.
    for free, _, columns, _ in releases:
        insts[free].opcodes.append("ALIGNED_RELEASE")
        insts[free].operands.append(_column_operand(columns))
    for alloc in reversed(allocs):
        address = Operand.from_immediate(hex(alloc.slot), alloc.slot)
        for i in (alloc.first, alloc.retry):
            insts[i].opcodes.append("ALLOCATED")
            insts[i].operands[2] = address.clone()
        pc = insts[alloc.elect].id
        insts[alloc.elect].id = f"{int(pc, 16) + 1:04x}"
        columns = _column_operand(alloc.columns)
        insts.insert(alloc.elect, Instruction(pc, ["TMEMALLOC1"], [address, columns]))
    return guarded
