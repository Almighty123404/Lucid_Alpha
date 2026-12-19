"""Tokenizer and recursive-descent parser for expressions and multi-statement programs."""

from .nodes import Assign, Bin, Call, Field, Neg, Num, WQError


SYMBOLS = ['<=', '>=', '==', '!=', '<', '>', '+', '-', '*', '/', '^', '(', ')', ',', '&', '|', ';', '=', '?', ':']


_PREC = {'|': 1, '&': 2, '<': 3, '>': 3, '<=': 3, '>=': 3, '==': 3, '!=': 3, '+': 4, '-': 4, '*': 5, '/': 5, '^': 6}


def tokenize(s):
    toks = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c.isdigit() or (c == '.' and i + 1 < n and s[i + 1].isdigit()):
            j = i
            while j < n and (s[j].isdigit() or s[j] == '.'):
                j += 1
            text = s[i:j]
            if text.count('.') > 1:
                raise WQError(f"Invalid number literal '{text}' at position {i}")
            toks.append(('NUM', float(text) if '.' in text else int(text), i))
            i = j
            continue
        if c.isalpha() or c == '_':
            j = i
            while j < n and (s[j].isalnum() or s[j] == '_'):
                j += 1
            toks.append(('ID', s[i:j], i))
            i = j
            continue
        for sym in SYMBOLS:
            if s.startswith(sym, i):
                toks.append(('SYM', sym, i))
                i += len(sym)
                break
        else:
            raise WQError(f"Unexpected character '{c}' at position {i}")
    toks.append(('EOF', None, n))
    return toks


class Parser:
    # Depth guard: recursive descent burns ~9 C-stack frames per paren level,
    # so Python's own limit (1000) trips near depth ~110 — the guard must sit
    # well below that (100) to convert the crash into a catchable WQError.
    # Brain parity: node caps exist downstream (GP NODE_CAP); the parser
    # rejects first with a catchable WQError instead of raw RecursionError.
    MAX_DEPTH = 100

    def __init__(self, toks):
        self.toks = toks
        self.i = 0
        self.depth = 0

    def _deeper(self):
        self.depth += 1
        if self.depth > self.MAX_DEPTH:
            raise WQError(f"Expression nesting exceeds {self.MAX_DEPTH} levels")
        return self.depth

    def peek(self):
        return self.toks[self.i]

    def next(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def expect(self, kind, value=None):
        t = self.next()
        if t[0] != kind or (value is not None and t[1] != value):
            want = value if value is not None else kind
            raise WQError(f"Expected '{want}' at position {t[2]}, got '{t[1]}'")
        return t

    def parse(self):
        node = self.ternary_expr()
        t = self.peek()
        if t[0] != 'EOF':
            raise WQError(f"Unexpected token '{t[1]}' at position {t[2]}")
        return node

    def ternary_expr(self):
        # C-style ternary, loosest precedence, right-associative. Desugars to
        # the existing if_else(cond, a, b) call, inheriting its evaluator
        # (elementwise np.where), arity check, and dimension rules. Missing
        # ':' raises (no silent half-ternary). Depth-guarded here because all
        # nesting (parens, call args, ?: chains) funnels through this method.
        self._deeper()
        try:
            node = self.or_expr()
            if self.peek()[:2] == ('SYM', '?'):
                self.next()
                a = self.ternary_expr()
                self.expect('SYM', ':')
                b = self.ternary_expr()
                return Call('if_else', [node, a, b])
            return node
        finally:
            self.depth -= 1

    def or_expr(self):
        node = self.and_expr()
        while self.peek()[:2] == ('SYM', '|'):
            self.next()
            node = Bin('|', node, self.and_expr())
        return node

    def and_expr(self):
        node = self.cmp_expr()
        while self.peek()[:2] == ('SYM', '&'):
            self.next()
            node = Bin('&', node, self.cmp_expr())
        return node

    def cmp_expr(self):
        node = self.add_expr()
        while self.peek()[0] == 'SYM' and self.peek()[1] in ('<', '>', '<=', '>=', '==', '!='):
            op = self.next()[1]
            node = Bin(op, node, self.add_expr())
        return node

    def add_expr(self):
        node = self.mul_expr()
        while self.peek()[0] == 'SYM' and self.peek()[1] in ('+', '-'):
            op = self.next()[1]
            node = Bin(op, node, self.mul_expr())
        return node

    def mul_expr(self):
        node = self.unary()
        while self.peek()[0] == 'SYM' and self.peek()[1] in ('*', '/'):
            op = self.next()[1]
            node = Bin(op, node, self.unary())
        return node

    def unary(self):
        signs = 0
        while self.peek()[:2] in (('SYM', '-'), ('SYM', '+')):
            if self.next()[1] == '-':
                signs += 1
        node = self.power()
        return Neg(node) if signs % 2 else node

    def power(self):
        node = self.atom()
        if self.peek()[:2] == ('SYM', '^'):
            self.next()
            return Bin('^', node, self.power())
        return node

    def atom(self):
        t = self.next()
        if t[0] == 'NUM':
            return Num(t[1])
        if t[0] == 'ID':
            if self.peek()[:2] == ('SYM', '('):
                self.next()
                args = []
                if self.peek()[:2] != ('SYM', ')'):
                    args.append(self.ternary_expr())
                    while self.peek()[:2] == ('SYM', ','):
                        self.next()
                        args.append(self.ternary_expr())
                self.expect('SYM', ')')
                return Call(t[1], args)
            return Field(t[1])
        if t[:2] == ('SYM', '('):
            node = self.ternary_expr()
            self.expect('SYM', ')')
            return node
        raise WQError(f"Unexpected token '{t[1]}' at position {t[2]}")


def parse(s):
    if not isinstance(s, str) or not s.strip():
        raise WQError("Empty expression")
    return Parser(tokenize(s)).parse()


def _split_top_level(s):
    """Split on ';' at paren depth 0 (Sec 4.3 multi-statement scripts)."""
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        if ch == ';' and depth == 0:
            parts.append(''.join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append(''.join(cur))
    return parts


def parse_program(s):
    """Parse 'name = expr; ...; final' scripts (Sec 4.1/4.3).

    Returns (bindings, final_node) where bindings is a list of Assign and
    final_node is the alpha output expression. A trailing 'name = expr'
    counts as the output. Bare identifiers on the RHS are fields/locals.
    """
    if not isinstance(s, str) or not s.strip():
        raise WQError("Empty expression")
    stmts = [p.strip() for p in _split_top_level(s) if p.strip()]
    if not stmts:
        raise WQError("Empty expression")
    bindings = []
    final = None
    for i, st in enumerate(stmts):
        toks = tokenize(st)
        # assignment iff ID '=' ... at top level (tokens: ID, '=', rest, EOF)
        if (len(toks) >= 3 and toks[0][0] == 'ID' and toks[1][:2] == ('SYM', '=')):
            name = toks[0][1]
            sub = Parser(toks[2:])
            node = sub.ternary_expr()
            if sub.peek()[0] != 'EOF':
                t = sub.peek()
                raise WQError(f"Unexpected token '{t[1]}' at position {t[2]}")
            bindings.append(Assign(name, node))
            if i == len(stmts) - 1:
                final = Field(name)
        else:
            node = Parser(toks).parse()
            if i == len(stmts) - 1:
                final = node
            else:
                raise WQError(f"Only assignments allowed before the final expression (statement {i + 1})")
    return bindings, final


def parse_any(s):
    """Parse single expressions and multi-statement programs (Sec 4.3).

    Returns ('single', node) or ('program', bindings, final).
    """
    bindings, final = parse_program(s)
    if not bindings:
        return ('single', final)
    return ('program', bindings, final)
