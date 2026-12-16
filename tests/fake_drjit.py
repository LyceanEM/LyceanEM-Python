"""
A NumPy stand-in for the part of Dr.Jit that ``lyceanem.holography_ad`` uses, with real automatic differentiation.

Dr.Jit cannot always be installed where the tests run. This module lets the
Dr.Jit code path of the differentiable operator run end to end, with
forward- and reverse-mode derivatives that the tests compare with finite
differences. It mirrors the Dr.Jit 1.x names and calling conventions for
exactly the functions that path calls (``Float``/``Float64``/``UInt32``/
``Complex2f``/``Complex2f64`` built from NumPy arrays, ``gather``,
``block_sum``, ``block_reduce``, ``exp``, ``sincos``, ``floor``,
``minimum``, ``maximum``, ``detach``, ``real``, ``imag``, ``sum``,
``enable_grad``, ``grad``, ``set_grad``, ``forward``, ``forward_from``,
``forward_to``, ``backward``, ``backward_from``) and nothing else, so a call
outside that subset fails here as it should be reviewed. It checks the
derivative logic, not Dr.Jit itself: ``tests/test_holography_ad.py`` runs
the same checks on real Dr.Jit where it is installed.

Install it with ``sys.modules["drjit"] = fake_drjit``.
"""
from __future__ import annotations

import enum
import itertools

import numpy as np

_counter = itertools.count()


class ReduceOp(enum.Enum):
    Add = 0
    Max = 1


class ArrayBase:
    """Base of every array type here (``drjit.ArrayBase`` in Dr.Jit)."""


class _Node:
    """One AD graph node: parent edges (node, jvp, vjp) and the accumulated derivative."""

    __slots__ = ("id", "parents", "grad")

    def __init__(self, parents=()):
        self.id = next(_counter)
        self.parents = list(parents)
        self.grad = None


class _FloatBase(ArrayBase):
    dtype = np.float32

    def __init__(self, value=0.0):
        if isinstance(value, _FloatBase):
            value = value.v
        a = np.array(value, dtype=self.dtype, copy=True).reshape(-1)
        self.v = a
        self.node = None

    # -- helpers -----------------------------------------------------------------
    @classmethod
    def _wrap(cls, value, parents=()):
        out = cls.__new__(cls)
        out.v = np.asarray(value, dtype=cls.dtype).reshape(-1)
        live = [(p.node, j, b) for p, j, b in parents if isinstance(p, _FloatBase) and p.node is not None]
        out.node = _Node(live) if live else None
        return out

    def _coerce(self, other):
        if isinstance(other, _FloatBase):
            if type(other) is not type(self):
                raise TypeError(f"mixed {type(self).__name__} and {type(other).__name__}")
            return other
        if isinstance(other, (int, float, np.floating, np.integer)):
            return type(self)(float(other))
        raise TypeError(f"unsupported operand {type(other).__name__} (Dr.Jit needs an explicit array type)")

    def __len__(self):
        return len(self.v)

    def numpy(self):
        return self.v.copy()

    def __repr__(self):
        return f"{type(self).__name__}({self.v})"

    # -- arithmetic -----------------------------------------------------------------
    def _binary(self, other, f, da, db):
        a, b = self, self._coerce(other)
        n = max(len(a), len(b))
        if len(a) not in (1, n) or len(b) not in (1, n):
            raise ValueError(f"incompatible sizes {len(a)} and {len(b)}")
        av, bv = a.v, b.v
        return type(self)._wrap(
            f(av, bv),
            [(a, lambda t, av=av, bv=bv: da(av, bv) * t, lambda g, av=av, bv=bv, n=len(a): _unb(da(av, bv) * g, n)),
             (b, lambda t, av=av, bv=bv: db(av, bv) * t, lambda g, av=av, bv=bv, n=len(b): _unb(db(av, bv) * g, n))])

    def __add__(self, o):
        return self._binary(o, np.add, lambda a, b: 1.0, lambda a, b: 1.0)

    __radd__ = __add__

    def __sub__(self, o):
        return self._binary(o, np.subtract, lambda a, b: 1.0, lambda a, b: -1.0)

    def __rsub__(self, o):
        return self._coerce(o).__sub__(self)

    def __mul__(self, o):
        return self._binary(o, np.multiply, lambda a, b: b, lambda a, b: a)

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self._binary(o, np.divide, lambda a, b: 1.0 / b, lambda a, b: -a / (b * b))

    def __rtruediv__(self, o):
        return self._coerce(o).__truediv__(self)

    def __neg__(self):
        return self * -1.0

    def __pow__(self, p):
        if not isinstance(p, (int, float)):
            raise TypeError("only constant exponents are supported here")
        v = self.v
        return type(self)._wrap(v ** p, [(self, lambda t: p * v ** (p - 1) * t, lambda g: p * v ** (p - 1) * g)])


def _unb(g, n):
    """Reverse of broadcasting a length-1 array to len(g)."""
    g = np.broadcast_to(np.asarray(g), (max(np.size(g), 1),))
    return np.array([g.sum()]) if n == 1 and g.size != 1 else g


class Float(_FloatBase):
    dtype = np.float32


class Float64(_FloatBase):
    dtype = np.float64


class UInt32(ArrayBase):
    def __init__(self, value=0):
        if isinstance(value, _FloatBase):
            value = np.floor(value.v)
        self.v = np.array(value, copy=True).reshape(-1).astype(np.int64)
        if np.any(self.v < 0):
            raise ValueError("UInt32 from a negative value")
        self.node = None

    def __len__(self):
        return len(self.v)

    def __add__(self, o):
        return UInt32(self.v + (o.v if isinstance(o, UInt32) else int(o)))

    __radd__ = __add__

    def numpy(self):
        return self.v.astype(np.uint32)


class _ComplexBase(ArrayBase):
    real_type = Float

    def __init__(self, re, im):
        rt = self.real_type
        self.re = re if isinstance(re, rt) else rt(re)
        self.im = im if isinstance(im, rt) else rt(im)


class Complex2f(_ComplexBase):
    real_type = Float


class Complex2f64(_ComplexBase):
    real_type = Float64


# ----------------------------------------------------------------------------
# Functions
# ----------------------------------------------------------------------------
def real(z):
    return z.re


def imag(z):
    return z.im


def detach(x):
    return type(x)._wrap(x.v.copy())


def gather(dtype, source, index, active=True):
    if not isinstance(source, dtype):
        raise TypeError(f"gather: source is {type(source).__name__}, dtype {dtype.__name__}")
    idx = index.v
    n = len(source)
    if np.any(idx >= n):
        raise IndexError("gather index out of range")

    def vjp(g, idx=idx, n=n):
        out = np.zeros(n)
        np.add.at(out, idx, np.broadcast_to(g, idx.shape))
        return out

    return dtype._wrap(source.v[idx], [(source, lambda t, idx=idx: np.broadcast_to(t, (n,))[idx], vjp)])


def block_sum(value, block_size):
    return block_reduce(ReduceOp.Add, value, block_size)


def block_reduce(op, value, block_size, mode=None, where=True):
    b = int(block_size)
    if len(value) % b:
        raise ValueError("block_reduce: size is not a multiple of the block size")
    v = value.v.reshape(-1, b)
    if op is ReduceOp.Add:
        return type(value)._wrap(v.sum(axis=1), [(value, lambda t: np.broadcast_to(t, (len(value),))
                                                  .reshape(-1, b).sum(axis=1), lambda g: np.repeat(g, b))])
    if op is ReduceOp.Max:
        if value.node is not None:
            raise NotImplementedError("block_reduce(Max) on a differentiable input: detach it first")
        return type(value)._wrap(v.max(axis=1))
    raise NotImplementedError(op)


def _unary(x, f, df):
    v = x.v
    return type(x)._wrap(f(v), [(x, lambda t: df(v) * t, lambda g: df(v) * g)])


def exp(x):
    return _unary(x, np.exp, np.exp)


def sin(x):
    return _unary(x, np.sin, np.cos)


def cos(x):
    return _unary(x, np.cos, lambda v: -np.sin(v))


def sincos(x):
    return sin(x), cos(x)


def sqrt(x):
    return _unary(x, np.sqrt, lambda v: 0.5 / np.sqrt(v))


def floor(x):
    return type(x)._wrap(np.floor(x.v))                     # piecewise constant: no derivative


def _minmax(a, b, pick):
    T = type(a) if isinstance(a, _FloatBase) else type(b)
    a = a if isinstance(a, _FloatBase) else T(float(a))
    b = b if isinstance(b, _FloatBase) else T(float(b))
    n = max(len(a), len(b))
    av, bv = np.broadcast_to(a.v, (n,)), np.broadcast_to(b.v, (n,))
    ma = pick(av, bv)
    return T._wrap(np.where(ma, av, bv),
                   [(a, lambda t: np.where(ma, t, 0.0), lambda g, k=len(a): _unb(np.where(ma, g, 0.0), k)),
                    (b, lambda t: np.where(ma, 0.0, t), lambda g, k=len(b): _unb(np.where(ma, 0.0, g), k))])


def minimum(a, b):
    return _minmax(a, b, lambda x, y: x <= y)


def maximum(a, b):
    return _minmax(a, b, lambda x, y: x >= y)


def sum(x, axis=None):                                       # noqa: A001 (Dr.Jit's name)
    n = len(x)
    return type(x)._wrap(np.array([x.v.sum()]), [(x, lambda t: np.array([np.broadcast_to(t, (n,)).sum()]),
                                                   lambda g: np.full(n, float(np.asarray(g).reshape(-1)[0])))])


# ----------------------------------------------------------------------------
# AD interface
# ----------------------------------------------------------------------------
def enable_grad(*xs):
    for x in xs:
        if x.node is None:
            x.node = _Node()


def set_grad(x, value):
    if x.node is None:
        raise RuntimeError("set_grad on a variable without gradients enabled")
    x.node.grad = np.broadcast_to(np.asarray(value.v if isinstance(value, _FloatBase) else value, float),
                                  (len(x),)).copy()


def grad(x):
    if x.node is None or x.node.grad is None:
        return type(x)(np.zeros(len(x)))
    return type(x)(x.node.grad)


def _ancestors(nodes):
    seen, stack = {}, list(nodes)
    while stack:
        nd = stack.pop()
        if nd.id in seen:
            continue
        seen[nd.id] = nd
        stack.extend(p for p, _, _ in nd.parents)
    return seen


def backward_from(y):
    """Propagate y's gradient to every input it depends on (accumulating, as Dr.Jit does)."""
    nodes = _ancestors([y.node])
    order = sorted(nodes.values(), key=lambda nd: -nd.id)
    acc = {y.node.id: np.asarray(y.node.grad, float)}
    for nd in order:
        g = acc.get(nd.id)
        if g is None:
            continue
        for p, _, vjp in nd.parents:
            c = np.asarray(vjp(g), float)
            acc[p.id] = acc[p.id] + c if p.id in acc else c
    for nd in order:
        if not nd.parents and nd.id in acc and nd is not y.node:      # leaves keep their gradient
            nd.grad = acc[nd.id] if nd.grad is None else nd.grad + acc[nd.id]


def backward(y):
    if y.node is None:
        raise RuntimeError("backward: the output does not depend on any differentiable input")
    y.node.grad = np.ones(len(y))
    backward_from(y)


_live = []                     # outputs whose forward derivative was asked for


def forward_from(x):
    """Push x's gradient forward through every node created after it (tangents on every node)."""
    if x.node is None or x.node.grad is None:
        raise RuntimeError("forward_from: set a gradient on the input first")
    tan = {x.node.id: np.asarray(x.node.grad, float)}
    global _forward_state
    _forward_state = tan


_forward_state: dict = {}


def _tangent(node):
    """Tangent of a node under the last forward_from (memoised over the graph)."""
    if node.id in _forward_state:
        return _forward_state[node.id]
    t = None
    for p, jvp, _ in node.parents:
        tp = _tangent(p)
        if tp is not None:
            c = np.asarray(jvp(tp), float)
            t = c if t is None else t + c
    _forward_state[node.id] = t
    return t


def forward(x):
    set_grad(x, 1.0)
    forward_from(x)


def forward_to(*ys):
    out = []
    for y in ys:
        t = None if y.node is None else _tangent(y.node)
        out.append(type(y)(np.zeros(len(y)) if t is None else np.broadcast_to(t, (len(y),))))
    return out[0] if len(out) == 1 else tuple(out)


def _grad_with_forward(x):
    """``grad`` that also returns forward tangents of outputs after ``forward``/``forward_from``."""
    if x.node is not None and x.node.grad is None and _forward_state:
        t = _tangent(x.node)
        if t is not None:
            return type(x)(np.broadcast_to(t, (len(x),)))
    return _grad_plain(x)


_grad_plain = grad
grad = _grad_with_forward
