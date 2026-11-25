class PresetCtlCodeException(Exception):
    pass

class ControlCode:
    def __init__(self, content, WaitB, ReadB, WrtB, Yield, Stall):
        self.content = content
        self.WaitB = WaitB
        self.ReadB = ReadB
        self.WrtB = WrtB
        self.Yield = Yield
        self.Stall = Stall
        
    @classmethod
    def from_sm75_upper_word(cls, content):
        # Volta+ instructions carry the 17 scheduling bits at bits 105..121.
        fields = int(content, 16) >> 41
        return cls(content, (fields >> 11) & 0x3f, (fields >> 8) & 7,
                   (fields >> 5) & 7, (fields >> 4) & 1, fields & 0xf)

    def dump(self):
        print("wait {} read {} wrt {} yield {} stall {}".format(self.WaitB, self.ReadB, self.WrtB, self.Yield, self.Stall))
