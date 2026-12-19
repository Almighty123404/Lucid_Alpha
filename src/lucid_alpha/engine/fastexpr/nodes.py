"""AST node types and the language error type."""


class WQError(Exception):
    pass


class Num:
    def __init__(self, v):
        self.v = v


class Field:
    def __init__(self, name):
        self.name = name


class Call:
    def __init__(self, name, args):
        self.name = name
        self.args = args


class Bin:
    def __init__(self, op, l, r):
        self.op = op
        self.l = l
        self.r = r


class Neg:
    def __init__(self, x):
        self.x = x


class Assign:
    def __init__(self, name, expr):
        self.name = name
        self.expr = expr
