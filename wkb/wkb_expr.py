"""Q(z) given as a formula -> (num, den) coefficient lists (highest power first).

    qparse("x**4 - 5*x**2 + 4")                 -> ([1, 0, -5, 0, 4], [1])
    qparse("(x**2-1)/x**2")                     -> ([1, 0, -1], [1, 0, 0])
    qparse("x**3 + lam*x + 1", lam=-1.9+0.3j)

Arithmetic runs over the ring of rational functions: numerator and denominator are multiplied as
polynomials (np.polymul), so division is exact and POLE ORDERS SURVIVE (no cancellation, no
floating division of values).  The formula is parsed with `ast`, nothing is eval'ed.
Supported: + - * / **(integer), unary -, parentheses, numbers (incl. complex `2j`), the variable,
named parameters, the constants I/i/j (imaginary unit), pi, e.
Not supported: implicit multiplication ("2x") -- write 2*x.
"""
import ast
import cmath
import math

import numpy as np


def _trim(p):
    p = np.atleast_1d(np.asarray(p, dtype=complex))
    nz = np.nonzero(np.abs(p) > 0)[0]
    return p[nz[0]:] if len(nz) else np.array([0j])


class RatFun:
    """num/den with polynomial coefficient arrays (highest first)."""
    __slots__ = ("num", "den")

    def __init__(self, num, den=(1.0,)):
        self.num, self.den = _trim(num), _trim(den)

    @staticmethod
    def const(c):
        return RatFun([c])

    def __add__(self, o):
        o = _as(o)
        return RatFun(np.polyadd(np.polymul(self.num, o.den), np.polymul(o.num, self.den)),
                      np.polymul(self.den, o.den))
    __radd__ = __add__

    def __neg__(self):
        return RatFun(-self.num, self.den)

    def __sub__(self, o):
        return self + (-_as(o))

    def __rsub__(self, o):
        return _as(o) + (-self)

    def __mul__(self, o):
        o = _as(o)
        return RatFun(np.polymul(self.num, o.num), np.polymul(self.den, o.den))
    __rmul__ = __mul__

    def __truediv__(self, o):
        o = _as(o)
        if np.all(o.num == 0):
            raise ZeroDivisionError("division by the zero polynomial")
        return RatFun(np.polymul(self.num, o.den), np.polymul(self.den, o.num))

    def __rtruediv__(self, o):
        return _as(o) / self

    def __pow__(self, k):
        if isinstance(k, RatFun):
            if len(k.num) == 1 and len(k.den) == 1:
                k = k.num[0] / k.den[0]
            else:
                raise ValueError("exponent must be a number")
        kr = complex(k)
        if kr.imag != 0 or kr.real != int(kr.real):
            raise ValueError("only integer powers are supported, got %r" % (k,))
        k = int(kr.real)
        base = self if k >= 0 else RatFun(self.den, self.num)
        out = RatFun([1.0])
        for _ in range(abs(k)):
            out = out * base
        return out


def _as(x):
    return x if isinstance(x, RatFun) else RatFun.const(x)


_CONST = {"I": 1j, "i": 1j, "j": 1j, "pi": math.pi, "e": math.e}


def _eval(node, var, params):
    if isinstance(node, ast.Expression):
        return _eval(node.body, var, params)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, complex)):
            return RatFun.const(node.value)
        raise ValueError("bad constant %r" % (node.value,))
    if isinstance(node, ast.Name):
        if node.id == var:
            return RatFun([1.0, 0.0])
        if node.id in params:
            return RatFun.const(params[node.id])
        if node.id in _CONST:
            return RatFun.const(_CONST[node.id])
        raise ValueError("unknown name %r (pass it as a parameter)" % node.id)
    if isinstance(node, ast.UnaryOp):
        v = _eval(node.operand, var, params)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return v
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left, var, params), _eval(node.right, var, params)
        op = node.op
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            return a * b
        if isinstance(op, ast.Div):
            return a / b
        if isinstance(op, ast.Pow):
            return a ** b
    raise ValueError("unsupported syntax: %s" % ast.dump(node))


def _clean(p):
    """complex -> real list when the imaginary parts vanish; normalize -0."""
    p = _trim(p)
    if np.all(np.abs(p.imag) <= 1e-15 * max(1.0, np.max(np.abs(p)))):
        return [float(x.real) + 0.0 for x in p]
    return [complex(x) for x in p]


def qparse(expr, var="x", **params):
    """Formula -> (num, den), highest power first; the denominator is normalized to be monic."""
    tree = ast.parse(expr.replace("^", "**"), mode="eval")
    r = _eval(tree, var, params)
    lead = r.den[0]
    return _clean(r.num / lead), _clean(r.den / lead)


if __name__ == "__main__":
    assert qparse("x**4 - 5*x**2 + 4") == ([1.0, 0.0, -5.0, 0.0, 4.0], [1.0])
    assert qparse("(x**2-1)/x**2") == ([1.0, 0.0, -1.0], [1.0, 0.0, 0.0])
    n, d = qparse("(x**2 - x + 0.3)/(x**2*(x-1)**2)")
    assert d == [1.0, -2.0, 1.0, 0.0, 0.0]
    print(qparse("x**3 + lam*x + 1", lam=-1.9 + 0.3j))
    print("ok")
