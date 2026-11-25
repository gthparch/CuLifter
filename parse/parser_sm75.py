from sir.function import Function
from sir.basicblock import BasicBlock
from sir.instruction import Instruction
from sir.controlcode import ControlCode
from sir.operand import Operand
from sir.operand import InvalidOperandException

from parse.parser_base import SaSSParserBase
from parse.parser_base import UnmatchedControlCode

SM75_CTLCODE_LEN = 1

class SaSSParser_SM75(SaSSParserBase):
    def __init__(self, isa, file, elf):
        super().__init__(isa, file, elf)
        self.CtlCodes = []
        # Parse the function body from file lines
    def parse_func_body(self, line, Insts, CurrFunc):
        # Process function body 
        items = line.split('*/')
        if len(items) == 2:
            # Parse the control code
            self.parse_control_code(items[0], self.CtlCodes)

            if len(Insts) <= 0:
                raise UnmatchedControlCode
            else:
                Idx = len(Insts) - 1
                CtlCode = self.CtlCodes[0]
                Insts[Idx].set_ctl_code(CtlCode)
                
                # Remove the control code from temprory storage
                self.CtlCodes.remove(CtlCode)
        elif len(items) == 3:    
            # Retrieve instruction ID
            inst_id = self.get_inst_num(items[0])
            # Retrieve instruction opcode
            inst_opcode, pflag, rest_content = self.get_inst_opcode(items[1])
            rest_content = rest_content.replace(" ", "")

            # Retrieve instruction operands
            inst_ops = self.get_inst_operands(rest_content)
            
            encoding = self._extract_inst_encoding(line)
            # Create instruction
            inst = self.parse_instruction(
                inst_id,
                inst_opcode,
                pflag,
                inst_ops,
                rest_content,
                CurrFunc,
                encoding,
            )

            # Add instruction into list
            Insts.append(inst)
            
    # Parse control code 
    def parse_control_code(self, Content, ControlCodes):
        content = Content.replace("/*", "").strip()
        ControlCodes.append(ControlCode.from_sm75_upper_word(content))
        return ControlCodes
