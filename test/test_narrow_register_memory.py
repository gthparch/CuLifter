"""Check architectural memory widths when SSA inference assigns a float register."""

import ctypes
from types import SimpleNamespace

import pytest
from llvmlite import binding as llvm, ir

from lift.lifter_nvvm import NVVMLifter
from sir.instruction import Instruction
from sir.operand import Operand


@pytest.mark.parametrize("load, store, space", [("LDG", "STG", 1), ("LD", "ST", 0), ("LDS", "STS", 3), ("LDL", "STL", 5)])
@pytest.mark.parametrize("modifier, width", [("U8", 1), ("S8", 1), ("U16", 2), ("S16", 2)])
def test_narrow_load_store_float_register_keeps_only_original_bytes(load, store, space, modifier, width):
    llvm.initialize_native_target()
    llvm.initialize_native_asmprinter()
    machine = llvm.Target.from_default_triple().create_target_machine()
    lifter = NVVMLifter(SimpleNamespace(arg_map={}, const_data={}))
    lifter.sir_module = SimpleNamespace(isa="sm_80")
    module = lifter.llvm_module = ir.Module()
    module.triple = llvm.get_default_triple()
    module.data_layout = str(machine.target_data)
    i32, i64 = ir.IntType(32), ir.IntType(64)
    memory_type = ir.ArrayType(ir.IntType(8), 16)
    if space in (3, 5):
        mem = ir.GlobalVariable(module, memory_type, "shared_mem", addrspace=3 if space == 3 else 0)
        mem.initializer = ir.Constant(memory_type, None)
        mem.align = 16
        if space == 3:
            lifter.SharedMem = mem
        else:
            lifter._local_mem = mem
    elif space == 0:
        lifter.SharedMem = ir.Constant(ir.PointerType(memory_type, 3), None)

    # R0 has FP32 users elsewhere; all memory transfers still use the opcode.
    routine = ir.Function(module, ir.FunctionType(i32, [i64, i64, i32]), "transfer")
    builder = ir.IRBuilder(routine.append_basic_block("entry"))
    registers = {}
    data = Operand.parse("R0")
    data.set_type_desc("Float32")

    def memory_instruction(mnemonic, name, value, reading):
        token = "[" + name + ("]" if space in (3, 5) else ".64]")
        ptr = Operand.parse(token)
        operands = [data, ptr] if reading else [ptr, data]
        opcodes = [mnemonic, modifier] if space in (3, 5) else [mnemonic, "E", modifier]
        inst = Instruction("0000", opcodes, operands)
        ptr = inst.get_uses()[0]
        if space in (3, 5):
            ptr.set_type_desc("Int32")
            registers[name] = builder.trunc(value, i32)
        else:
            ptr.set_type_desc("Int64")
            for i, part in enumerate(ptr.reg_group):
                part.set_type_desc("Int32")
                shifted = builder.lshr(value, i64(32 * i))
                registers[part.name] = builder.trunc(shifted, i32)
        return inst

    ld = memory_instruction(load, "R2", routine.args[0], True)
    st = memory_instruction(store, "R4", routine.args[1], False)
    lifter.lift_instruction(ld, builder, registers, {})
    observed = builder.bitcast(registers["R0"], i32)
    registers["R0"] = builder.bitcast(routine.args[2], ir.FloatType())
    lifter.lift_instruction(st, builder, registers, {})
    builder.ret(observed)
    compiled = llvm.parse_assembly(str(module))
    compiled.verify()

    with llvm.create_mcjit_compiler(compiled, machine) as engine:
        engine.finalize_object()
        signature = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32)
        run = signature(engine.get_function_address("transfer"))
        memory = (ctypes.c_uint8 * 16)(*([0xDB] * 16))
        base = ctypes.addressof(memory)
        if space in (3, 5):
            memory = (ctypes.c_uint8 * 16).from_address(engine.get_global_value_address("shared_mem"))
            memory[:] = bytes([0xDB] * 16)
            base = 0
        seed = 0x81 if width == 1 else 0x8123
        offset = width
        memory[offset:offset + width] = seed.to_bytes(width, "little")
        expected = bytearray(memory)
        expected[10:10 + width] = bytes.fromhex("a4b7")[:width]
        extended = seed - (1 << (8 * width)) if modifier.startswith("S") else seed
        assert run(base + offset, base + 10, 0xDD31B7A4) == extended & 0xFFFFFFFF
        assert bytes(memory) == expected
