class ActionState:
    def __init__(self, left=False, right=False, jump=False):
        self.left = left
        self.right = right
        self.jump = jump

    @classmethod
    def none(cls):
        return cls()

    def __repr__(self):
        return f"ActionState(L:{int(self.left)},R:{int(self.right)},J:{int(self.jump)})"

    def as_array(self):
        return [int(self.left), int(self.right), int(self.jump)]
