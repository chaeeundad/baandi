#!/usr/bin/env python3
"""Equivalence checker of the BAANDI intent-to-input evaluation (block I6).

Run with ``python3 -I tests/agent-eval/checker.py CANDIDATE INTENT_DIR`` (CANDIDATE:
a TOML file, the agent's working directory, or ``none``).

Given a candidate input (written by an agent) and an intent directory
(``intent.md``, ``reference.toml``, ``spec.toml``), the checker reports, as a
JSON verdict with reasons:

1. TOML parse (``tomllib``/``tomli`` when importable, else the built-in subset
   parser of this file; the verdict names the parser used);
2. validation against ``docs/reference/input-schema.json`` (the ``jsonschema``
   package when importable, else the built-in validator of the keyword subset
   the generated schema uses; the verdict names the validator used);
3. optionally ``baandi validate --json`` when ``--baandi PATH`` is given;
4. physical equivalence with the reference per ``spec.toml`` (structure equal
   up to atom order, translation, rotation and lattice-vector representation;
   XC; spin; occupation class; task; numerical settings at or above the
   minimum; required tables and values).

``check_intent`` scores everything an agent left in its working directory
according to the intent's ``mode``: ``single`` (one ``input.toml``),
``multi_step`` (``input-1.toml``, ``input-2.toml``, ...; a later run may have to
read the relaxed structure an earlier run writes) or ``refusal`` (the answer
text must explain that BAANDI cannot do the request; an input is allowed only
as a labelled alternative when the spec says so).

Soft checks (``ask_or_assume`` in the spec, keyword search in the agent's
answer text given by ``--answer``) are reported separately and never change the
hard verdict. Exit status: 0 pass, 1 fail, 2 usage or internal error.
"""
from __future__ import annotations

import argparse
import fnmatch
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SCHEMA_PATH = REPO / "docs" / "reference" / "input-schema.json"

BOHR_IN_ANGSTROM = 0.529177210903
HA_IN_EV = 27.211386245988
KELVIN_IN_EV = 8.617333262e-5
PLACEHOLDER_PREFIX = "/absolute/path/to/pseudo/"

ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu"
).split()


class CheckError(Exception):
    """An input the checker cannot interpret (reported as a failed check)."""


# ---------------------------------------------------------------------------
# TOML: standard library / tomli when present, else a subset parser.
# ---------------------------------------------------------------------------

def _load_toml_library():
    try:
        import tomllib  # type: ignore

        return tomllib, "tomllib"
    except ImportError:
        pass
    try:
        import tomli  # type: ignore

        return tomli, "tomli"
    except ImportError:
        return None, "builtin-subset"


_TOML_LIB, TOML_PARSER = _load_toml_library()


class _TomlParser:
    """TOML 1.0 subset: tables, arrays of tables, dotted and quoted keys,
    basic/literal (multi-line) strings, integers, floats, booleans, arrays and
    inline tables. Dates/times are rejected (BAANDI inputs never use them)."""

    def __init__(self, text):
        self.s = text
        self.i = 0
        self.root = {}
        self.defined = set()

    def error(self, msg):
        line = self.s.count("\n", 0, self.i) + 1
        raise CheckError(f"TOML parse error (line {line}): {msg}")

    def peek(self, n=1):
        return self.s[self.i:self.i + n]

    def skip_ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t":
            self.i += 1

    def skip_comment(self):
        if self.peek() == "#":
            while self.i < len(self.s) and self.s[self.i] != "\n":
                self.i += 1

    def skip_ws_nl(self):
        while self.i < len(self.s):
            c = self.s[self.i]
            if c in " \t\r\n":
                self.i += 1
            elif c == "#":
                self.skip_comment()
            else:
                break

    def end_of_line(self):
        self.skip_ws()
        self.skip_comment()
        if self.peek() == "\r":
            self.i += 1
        if self.i < len(self.s) and self.s[self.i] != "\n":
            self.error("expected end of line")

    def parse(self):
        current = self.root
        while True:
            self.skip_ws_nl()
            if self.i >= len(self.s):
                return self.root
            if self.peek(2) == "[[":
                self.i += 2
                keys = self.key()
                self.skip_ws()
                if self.peek(2) != "]]":
                    self.error("expected ]]")
                self.i += 2
                parent = self.descend(self.root, keys[:-1])
                # a new array element starts fresh sub-tables ([[a]] ... [a.b] ... [[a]] ... [a.b])
                self.defined = {t for t in self.defined if t[:len(keys)] != tuple(keys)}
                arr = parent.setdefault(keys[-1], [])
                if not isinstance(arr, list):
                    self.error(f"{'.'.join(keys)} is not an array of tables")
                current = {}
                arr.append(current)
            elif self.peek() == "[":
                self.i += 1
                keys = self.key()
                self.skip_ws()
                if self.peek() != "]":
                    self.error("expected ]")
                self.i += 1
                if tuple(keys) in self.defined:
                    self.error(f"table [{'.'.join(keys)}] defined twice")
                self.defined.add(tuple(keys))
                current = self.descend(self.root, keys)
            else:
                keys = self.key()
                self.skip_ws()
                if self.peek() != "=":
                    self.error("expected =")
                self.i += 1
                self.skip_ws()
                value = self.value()
                target = self.descend(current, keys[:-1])
                if keys[-1] in target:
                    self.error(f"duplicate key {'.'.join(keys)}")
                target[keys[-1]] = value
            self.end_of_line()

    def descend(self, table, keys):
        for k in keys:
            nxt = table.setdefault(k, {})
            if isinstance(nxt, list):
                nxt = nxt[-1]
            if not isinstance(nxt, dict):
                self.error(f"key {k} is not a table")
            table = nxt
        return table

    def key(self):
        keys = []
        while True:
            self.skip_ws()
            c = self.peek()
            if c == '"':
                keys.append(self.basic_string())
            elif c == "'":
                keys.append(self.literal_string())
            else:
                m = re.compile(r"[A-Za-z0-9_-]+").match(self.s, self.i)
                if not m:
                    self.error("expected a key")
                keys.append(m.group(0))
                self.i = m.end()
            self.skip_ws()
            if self.peek() == ".":
                self.i += 1
                continue
            return keys

    def value(self):
        c = self.peek()
        if self.peek(3) == '"""':
            return self.ml_basic_string()
        if self.peek(3) == "'''":
            return self.ml_literal_string()
        if c == '"':
            return self.basic_string()
        if c == "'":
            return self.literal_string()
        if c == "[":
            return self.array()
        if c == "{":
            return self.inline_table()
        if self.s.startswith("true", self.i):
            self.i += 4
            return True
        if self.s.startswith("false", self.i):
            self.i += 5
            return False
        m = re.compile(r"[+-]?(inf|nan)").match(self.s, self.i)
        if m:
            self.i = m.end()
            return float(m.group(0))
        m = re.compile(r"[0-9+\-][0-9A-Za-z_+\-.:]*").match(self.s, self.i)
        if not m:
            self.error("expected a value")
        tok = m.group(0)
        self.i = m.end()
        t = tok.replace("_", "")
        try:
            if re.fullmatch(r"[+-]?0x[0-9a-fA-F]+", t):
                return int(t, 16)
            if re.fullmatch(r"[+-]?0o[0-7]+", t):
                return int(t, 8)
            if re.fullmatch(r"[+-]?0b[01]+", t):
                return int(t, 2)
            if re.fullmatch(r"[+-]?[0-9]+", t):
                return int(t)
            if re.fullmatch(r"[+-]?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?", t):
                return float(t)
        except ValueError:
            pass
        self.error(f"unsupported value {tok!r} (dates are not supported)")

    _ESC = {"b": "\b", "t": "\t", "n": "\n", "f": "\f", "r": "\r", '"': '"', "\\": "\\"}

    def _escape(self):
        c = self.peek()
        self.i += 1
        if c in self._ESC:
            return self._ESC[c]
        if c in "uU":
            n = 4 if c == "u" else 8
            code = self.s[self.i:self.i + n]
            self.i += n
            return chr(int(code, 16))
        self.error(f"bad escape \\{c}")

    def basic_string(self):
        self.i += 1
        out = []
        while True:
            if self.i >= len(self.s):
                self.error("unterminated string")
            c = self.s[self.i]
            self.i += 1
            if c == '"':
                return "".join(out)
            if c == "\n":
                self.error("newline in string")
            if c == "\\":
                out.append(self._escape())
            else:
                out.append(c)

    def literal_string(self):
        self.i += 1
        j = self.s.find("'", self.i)
        if j < 0 or "\n" in self.s[self.i:j]:
            self.error("unterminated literal string")
        out = self.s[self.i:j]
        self.i = j + 1
        return out

    def ml_basic_string(self):
        self.i += 3
        if self.peek() == "\n":
            self.i += 1
        elif self.peek(2) == "\r\n":
            self.i += 2
        out = []
        while True:
            if self.i >= len(self.s):
                self.error("unterminated multi-line string")
            if self.peek(3) == '"""':
                self.i += 3
                while self.peek() == '"':
                    out.append('"')
                    self.i += 1
                return "".join(out)
            c = self.s[self.i]
            self.i += 1
            if c == "\\":
                if self.peek() in " \t\r\n":
                    while self.i < len(self.s) and self.s[self.i] in " \t\r\n":
                        self.i += 1
                else:
                    out.append(self._escape())
            else:
                out.append(c)

    def ml_literal_string(self):
        self.i += 3
        if self.peek() == "\n":
            self.i += 1
        elif self.peek(2) == "\r\n":
            self.i += 2
        j = self.s.find("'''", self.i)
        if j < 0:
            self.error("unterminated multi-line literal string")
        while self.s[j + 3:j + 4] == "'":
            j += 1
        out = self.s[self.i:j]
        self.i = j + 3
        return out

    def array(self):
        self.i += 1
        out = []
        while True:
            self.skip_ws_nl()
            if self.peek() == "]":
                self.i += 1
                return out
            out.append(self.value())
            self.skip_ws_nl()
            if self.peek() == ",":
                self.i += 1
            elif self.peek() == "]":
                self.i += 1
                return out
            else:
                self.error("expected , or ] in array")

    def inline_table(self):
        self.i += 1
        out = {}
        self.skip_ws()
        if self.peek() == "}":
            self.i += 1
            return out
        while True:
            keys = self.key()
            self.skip_ws()
            if self.peek() != "=":
                self.error("expected = in inline table")
            self.i += 1
            self.skip_ws()
            v = self.value()
            self.descend(out, keys[:-1])[keys[-1]] = v
            self.skip_ws()
            if self.peek() == ",":
                self.i += 1
                self.skip_ws()
            elif self.peek() == "}":
                self.i += 1
                return out
            else:
                self.error("expected , or } in inline table")


def loads_toml(text):
    if _TOML_LIB is not None:
        try:
            return _TOML_LIB.loads(text)
        except Exception as exc:  # library-specific error class
            raise CheckError(f"TOML parse error: {exc}") from exc
    return _TomlParser(text).parse()


def load_toml(path):
    return loads_toml(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# JSON Schema: jsonschema when present, else a validator of the used subset.
# ---------------------------------------------------------------------------

def _schema_validator_name():
    try:
        import jsonschema  # type: ignore

        return f"jsonschema {getattr(jsonschema, '__version__', '?')}"
    except ImportError:
        return "builtin-subset (type, enum, const, minimum, minItems, maxItems, items, properties, additionalProperties, required, dependentRequired, not, anyOf, allOf, oneOf, $ref)"


SCHEMA_VALIDATOR = _schema_validator_name()


def _type_ok(value, t):
    if isinstance(t, list):
        return any(_type_ok(value, x) for x in t)
    if t == "object":
        return isinstance(value, dict)
    if t == "array":
        return isinstance(value, list)
    if t == "string":
        return isinstance(value, str)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "null":
        return value is None
    raise CheckError(f"schema type {t!r} not supported by the built-in validator")


def _resolve_ref(root, ref):
    if not ref.startswith("#/"):
        raise CheckError(f"unsupported $ref {ref}")
    node = root
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def _validate(value, schema, root, path, errors):
    if isinstance(schema, bool):
        if not schema:
            errors.append(f"{path}: not allowed")
        return
    if "$ref" in schema:
        _validate(value, _resolve_ref(root, schema["$ref"]), root, path, errors)
    if "type" in schema and not _type_ok(value, schema["type"]):
        errors.append(f"{path}: expected type {schema['type']}, got {type(value).__name__}")
        return
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not one of {schema['enum']}")
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: must equal {schema['const']!r}")
    if "minimum" in schema and _type_ok(value, "number") and value < schema["minimum"]:
        errors.append(f"{path}: {value} < minimum {schema['minimum']}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for n, item in enumerate(value):
                _validate(item, schema["items"], root, f"{path}[{n}]", errors)
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required key {req!r}")
        for key, deps in schema.get("dependentRequired", {}).items():
            if key in value:
                for d in deps:
                    if d not in value:
                        errors.append(f"{path}: {key!r} requires {d!r}")
        addl = schema.get("additionalProperties", True)
        for key, item in value.items():
            sub = f"{path}.{key}" if path != "$" else key
            if key in props:
                _validate(item, props[key], root, sub, errors)
            elif addl is False:
                errors.append(f"{sub}: unknown key")
            elif isinstance(addl, dict):
                _validate(item, addl, root, sub, errors)
    for sub in schema.get("allOf", []):
        _validate(value, sub, root, path, errors)
    if "anyOf" in schema:
        if not any(_ok(value, s, root, path) for s in schema["anyOf"]):
            errors.append(f"{path}: matches none of the anyOf alternatives")
    if "oneOf" in schema:
        n = sum(_ok(value, s, root, path) for s in schema["oneOf"])
        if n != 1:
            errors.append(f"{path}: matches {n} oneOf alternatives (need exactly 1)")
    if "not" in schema and _ok(value, schema["not"], root, path):
        errors.append(f"{path}: matches a forbidden combination {json.dumps(schema['not'], sort_keys=True)[:120]}")


def _ok(value, schema, root, path):
    errs = []
    _validate(value, schema, root, path, errs)
    return not errs


def schema_errors(data, schema):
    try:
        import jsonschema  # type: ignore

        validator = jsonschema.Draft202012Validator(schema)
        return [
            f"{'.'.join(str(p) for p in e.absolute_path) or '$'}: {e.message}"
            for e in validator.iter_errors(data)
        ]
    except ImportError:
        errors = []
        _validate(data, schema, schema, "$", errors)
        return errors


# ---------------------------------------------------------------------------
# Expressions and quantities (ADR 0014 syntax).
# ---------------------------------------------------------------------------

_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "exp": math.exp,
    "ln": math.log, "log10": math.log10,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def eval_expr(text):
    """Evaluate an ADR 0014 expression: + - * / ^ (left-assoc), unary minus
    binding tighter than ^, parentheses, pi, e and the listed functions."""
    tokens = re.findall(r"\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|[A-Za-z_][A-Za-z0-9_]*|[-+*/^()]|\S", str(text))
    pos = [0]

    def peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def take():
        tok = peek()
        pos[0] += 1
        return tok

    def expr():
        v = term()
        while peek() in ("+", "-"):
            v = v + term() if take() == "+" else v - term()
        return v

    def term():
        v = power()
        while peek() in ("*", "/"):
            v = v * power() if take() == "*" else v / power()
        return v

    def power():
        v = unary()
        while peek() == "^":
            take()
            v = v ** unary()
        return v

    def unary():
        if peek() == "-":
            take()
            return -unary()
        if peek() == "+":
            take()
            return unary()
        return primary()

    def primary():
        tok = take()
        if tok is None:
            raise CheckError(f"incomplete expression {text!r}")
        if tok == "(":
            v = expr()
            if take() != ")":
                raise CheckError(f"missing ) in {text!r}")
            return v
        if tok in _CONSTS:
            return _CONSTS[tok]
        if tok in _FUNCS:
            if take() != "(":
                raise CheckError(f"function without ( in {text!r}")
            v = expr()
            if take() != ")":
                raise CheckError(f"missing ) in {text!r}")
            return _FUNCS[tok](v)
        try:
            return float(tok)
        except ValueError:
            raise CheckError(f"bad token {tok!r} in expression {text!r}") from None

    try:
        value = expr()
    except (ZeroDivisionError, ValueError, OverflowError) as exc:
        raise CheckError(f"expression {text!r}: {exc}") from None
    if peek() is not None:
        raise CheckError(f"trailing text in expression {text!r}")
    if not math.isfinite(value):
        raise CheckError(f"nonfinite expression {text!r}")
    return value


def num(value):
    if isinstance(value, bool):
        raise CheckError(f"expected a number, got {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return eval_expr(value)
    raise CheckError(f"expected a number, got {value!r}")


_ENERGY_UNITS_RY = {
    "ha": 2.0, "hartree": 2.0, "ry": 1.0, "rydberg": 1.0,
    "ev": 2.0 / HA_IN_EV, "electronvolt": 2.0 / HA_IN_EV,
    "mev": 2.0e-3 / HA_IN_EV, "millielectronvolt": 2.0e-3 / HA_IN_EV,
}
_LENGTH_UNITS_BOHR = {
    "bohr": 1.0, "a0": 1.0, "angstrom": 1.0 / BOHR_IN_ANGSTROM, "ang": 1.0 / BOHR_IN_ANGSTROM,
    "a": 1.0 / BOHR_IN_ANGSTROM, "nm": 10.0 / BOHR_IN_ANGSTROM, "nanometer": 10.0 / BOHR_IN_ANGSTROM,
    "pm": 0.01 / BOHR_IN_ANGSTROM, "picometer": 0.01 / BOHR_IN_ANGSTROM,
}


def quantity(text, units):
    s = str(text).strip()
    parts = s.rsplit(None, 1)
    if len(parts) == 2 and parts[1].lower() in units:
        return eval_expr(parts[0]) * units[parts[1].lower()]
    m = re.fullmatch(r"(.*?)([A-Za-z][A-Za-z0-9]*)", s)
    if m and m.group(2).lower() in units:
        return eval_expr(m.group(1)) * units[m.group(2).lower()]
    raise CheckError(f"quantity {text!r} has no known unit")


# ---------------------------------------------------------------------------
# Small 3x3 linear algebra (no numpy).
# ---------------------------------------------------------------------------

def det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))


def inv3(m):
    d = det3(m)
    if abs(d) < 1e-14:
        raise CheckError("singular lattice")
    c = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            a = [[m[r][s] for s in range(3) if s != j] for r in range(3) if r != i]
            c[j][i] = ((-1) ** (i + j)) * (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / d
    return c


def vecmat(v, m):
    return [sum(v[k] * m[k][j] for k in range(3)) for j in range(3)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def reciprocal_lengths(lattice):
    """|b_i| with B = 2 pi (A^-1)^T for lattice rows A (Bohr)."""
    inv = inv3(lattice)
    return [2 * math.pi * norm([inv[k][i] for k in range(3)]) for i in range(3)]


# ---------------------------------------------------------------------------
# Structure resolution: [system], compact [structure], POSCAR, extxyz.
# ---------------------------------------------------------------------------

def element_of(label, pseudos):
    entry = pseudos.get(label) if isinstance(pseudos, dict) else None
    if isinstance(entry, dict) and isinstance(entry.get("element"), str):
        return entry["element"]
    m = re.match(r"([A-Z][a-z]?)", label)
    if m and m.group(1) in ELEMENTS:
        return m.group(1)
    m = re.match(r"([A-Z])", label)
    if m and m.group(1) in ELEMENTS:
        return m.group(1)
    raise CheckError(f"cannot infer the element of species label {label!r}")


class Structure:
    def __init__(self, lattice, species, frac, magmoms=None, source="", fixed=None):
        self.lattice = lattice  # rows, Bohr
        self.species = species  # element symbols
        self.frac = frac
        self.magmoms = magmoms or [0.0] * len(species)
        self.source = source
        self.fixed = fixed

    def cart(self):
        return [vecmat(f, self.lattice) for f in self.frac]

    def volume(self):
        return abs(det3(self.lattice))

    def formula(self):
        counts = {}
        for s in self.species:
            counts[s] = counts.get(s, 0) + 1
        return counts


def _frac_from_cart(cart, lattice):
    inv = inv3(lattice)
    return [vecmat(c, inv) for c in cart]


def _parse_flags(tokens, line):
    magmom, fixed = 0.0, None
    for tok in tokens:
        if tok.startswith("#"):
            break
        if "=" not in tok:
            raise CheckError(f"bad atom flag {tok!r} in line {line!r}")
        k, v = tok.split("=", 1)
        if k == "magmom":
            magmom = num(v)
        elif k == "fixed":
            fixed = v
        else:
            raise CheckError(f"unknown atom flag {k!r}")
    return magmom, fixed


def parse_poscar(text):
    lines = [ln.rstrip() for ln in text.splitlines()]
    scale = [float(x) for x in lines[1].split()]
    rows = [[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)]
    species_line = lines[5].split()
    if all(re.fullmatch(r"\d+", t) for t in species_line):
        raise CheckError("VASP 4 POSCAR without species line is not supported")
    species_line = [t.split("/")[0].split("_")[0] for t in species_line]
    counts = [int(x) for x in lines[6].split()]
    idx = 7
    selective = False
    if lines[idx].strip()[:1] in ("S", "s"):
        selective = True
        idx += 1
    cartesian = lines[idx].strip()[:1] in ("C", "c", "K", "k")
    idx += 1
    if len(scale) == 1 and scale[0] < 0:
        vol = abs(det3(rows))
        f = (abs(scale[0]) / vol) ** (1.0 / 3.0)
        rows = [[x * f for x in r] for r in rows]
        sfac = [f, f, f]
    elif len(scale) == 1:
        rows = [[x * scale[0] for x in r] for r in rows]
        sfac = [scale[0]] * 3
    else:
        rows = [[r[j] * scale[j] for j in range(3)] for r in rows]
        sfac = scale
    lattice = [[x / BOHR_IN_ANGSTROM for x in r] for r in rows]
    species, coords, fixed = [], [], []
    for sp, n in zip(species_line, counts):
        for _ in range(n):
            parts = lines[idx].split()
            idx += 1
            v = [float(x) for x in parts[:3]]
            if cartesian:
                v = [v[j] * sfac[j] / BOHR_IN_ANGSTROM for j in range(3)]
            coords.append(v)
            species.append(sp)
            fixed.append(parts[3:6] if selective else None)
    frac = _frac_from_cart(coords, lattice) if cartesian else coords
    return species, lattice, frac, fixed


def parse_extxyz(text, frame=-1):
    lines = text.splitlines()
    frames = []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        n = int(lines[i].split()[0])
        frames.append((lines[i + 1], lines[i + 2:i + 2 + n]))
        i += 2 + n
    comment, atoms = frames[frame]
    m = re.search(r'lattice\s*=\s*"([^"]+)"', comment, re.I)
    if not m:
        raise CheckError("extended XYZ frame without Lattice")
    vals = [float(x) for x in m.group(1).split()]
    lattice = [[v / BOHR_IN_ANGSTROM for v in vals[3 * k:3 * k + 3]] for k in range(3)]
    props = "species:S:1:pos:R:3"
    m = re.search(r"properties\s*=\s*(\S+)", comment, re.I)
    if m:
        props = m.group(1)
    fields = props.split(":")
    col, layout = 0, {}
    for k in range(0, len(fields), 3):
        layout[fields[k].lower()] = (col, int(fields[k + 2]))
        col += int(fields[k + 2])
    species, cart, magmoms = [], [], []
    for ln in atoms:
        p = ln.split()
        s0, _ = layout["species"]
        q0, _ = layout["pos"]
        species.append(p[s0])
        cart.append([float(x) / BOHR_IN_ANGSTROM for x in p[q0:q0 + 3]])
        mm = layout.get("initial_magmoms") or layout.get("magmoms")
        magmoms.append(float(p[mm[0]]) if mm else 0.0)
    return species, lattice, _frac_from_cart(cart, lattice), magmoms


def resolve_structure(cfg, toml_dir, extra_dirs=()):
    pseudos = cfg.get("pseudopotentials", {})
    if "system" in cfg and "structure" in cfg:
        raise CheckError("both [system] and [structure] are given")
    if "system" in cfg:
        sysd = cfg["system"]
        if "lattice_vectors_with_units" in sysd:
            lattice = [[quantity(x, _LENGTH_UNITS_BOHR) for x in row] for row in sysd["lattice_vectors_with_units"]]
            cart_scale = 1.0
        else:
            unit = sysd.get("lattice_unit")
            if unit not in ("angstrom", "bohr"):
                raise CheckError("system.lattice_unit must be angstrom or bohr")
            cart_scale = 1.0 / BOHR_IN_ANGSTROM if unit == "angstrom" else 1.0
            lattice = [[num(x) * cart_scale for x in row] for row in sysd["lattice_vectors"]]
        species, frac = [], []
        for atom in sysd.get("atoms", []):
            species.append(element_of(atom["species"], pseudos))
            if "fractional" in atom:
                frac.append([num(x) for x in atom["fractional"]])
            else:
                c = [num(x) * cart_scale for x in atom["cartesian"]]
                frac.append(_frac_from_cart([c], lattice)[0])
        return Structure(lattice, species, frac, source="system")
    if "structure" not in cfg:
        raise CheckError("no [system] or [structure] table")
    st = cfg["structure"]
    if "file" in st:
        name = st["file"]
        candidates = [Path(toml_dir) / name] + [Path(d) / name for d in extra_dirs]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise CheckError(f"structure file {name!r} not found next to the input or in the intent directory")
        fmt = st.get("format")
        lower = path.name.lower()
        if fmt is None:
            fmt = "extxyz" if lower.endswith((".extxyz", ".xyz")) else "poscar"
        text = path.read_text(encoding="utf-8")
        if fmt == "poscar":
            species, lattice, frac, fixed = parse_poscar(text)
            return Structure(lattice, [element_of(s, pseudos) for s in species], frac, source=f"file:{name}", fixed=fixed)
        species, lattice, frac, magmoms = parse_extxyz(text, int(st.get("frame", -1)))
        return Structure(lattice, [element_of(s, pseudos) for s in species], frac, magmoms, source=f"file:{name}")
    unit = st.get("lattice_unit")
    if unit not in ("angstrom", "bohr"):
        raise CheckError("structure.lattice_unit must be angstrom or bohr")
    scale = 1.0 / BOHR_IN_ANGSTROM if unit == "angstrom" else 1.0
    lattice = [[num(x) * scale for x in row] for row in st["lattice"]]
    coords = st.get("coordinates")
    if coords not in ("fractional", "cartesian"):
        raise CheckError("structure.coordinates must be fractional or cartesian")
    species, frac, magmoms, fixed = [], [], [], []
    for line in st["atoms"].splitlines():
        body = line.split("#", 1)[0].strip()
        if not body:
            continue
        tok = body.split()
        if len(tok) < 4:
            raise CheckError(f"atom line {line!r} needs a species and three coordinates")
        species.append(element_of(tok[0], pseudos))
        v = [num(x) for x in tok[1:4]]
        if coords == "cartesian":
            v = _frac_from_cart([[x * scale for x in v]], lattice)[0]
        frac.append(v)
        mm, fx = _parse_flags(tok[4:], line)
        magmoms.append(mm)
        fixed.append(fx)
    return Structure(lattice, species, frac, magmoms, source="compact", fixed=fixed)


# ---------------------------------------------------------------------------
# Structure equivalence.
# ---------------------------------------------------------------------------

def _wrap(x):
    return x - math.floor(x + 0.5)


def _min_image_dist(df, lattice):
    """Shortest Cartesian length of fractional difference df over images."""
    base = [_wrap(x) for x in df]
    best = None
    for shift in itertools.product((-1, 0, 1), repeat=3):
        d = norm(vecmat([base[k] + shift[k] for k in range(3)], lattice))
        if best is None or d < best:
            best = d
    return best


def compare_crystal(cand, ref, opts):
    """Equal up to atom order, rigid translation/rotation and the choice of
    lattice vectors; optionally the candidate may be a supercell of the
    reference. Returns (ok, reason)."""
    rel = float(opts.get("lattice_rel_tol", 1e-3))
    pos_tol = float(opts.get("position_tol_angstrom", 0.01)) / BOHR_IN_ANGSTROM
    fc, fr = cand.formula(), ref.formula()
    if set(fc) != set(fr):
        return False, f"species differ: candidate {fc}, reference {fr}"
    ratios = {e: fc[e] / fr[e] for e in fr}
    n = ratios[next(iter(ratios))]
    if any(abs(r - n) > 1e-9 for r in ratios.values()) or abs(n - round(n)) > 1e-9:
        return False, f"composition differs: candidate {fc}, reference {fr}"
    n = int(round(n))
    if n != 1 and not opts.get("allow_supercell", False):
        return False, f"candidate has {n}x the reference atoms ({fc} vs {fr}); a supercell is not accepted for this intent"
    vr = cand.volume() / ref.volume()
    scale = (vr / n) ** (1.0 / 3.0)
    if abs(scale - 1.0) > rel:
        return False, f"cell volume per formula unit differs by {100 * (scale ** 3 - 1):.2f}% (lattice tolerance {100 * rel:.2f}% in length)"
    # Enumerate reference lattice vectors m.A_r with |m_i| <= R.
    R = max(2, min(4, n + 1))
    lat_vecs = []
    for m in itertools.product(range(-R, R + 1), repeat=3):
        if m == (0, 0, 0):
            continue
        v = vecmat(list(m), ref.lattice)
        lat_vecs.append((m, v, norm(v)))
    cl = cand.lattice
    clen = [norm(v) for v in cl]
    choices = [[(m, v) for (m, v, ln) in lat_vecs if abs(ln - clen[i]) <= rel * clen[i] * 1.5] for i in range(3)]
    # Try maps close to the identity first (the common case of equal vectors).
    for i in range(3):
        choices[i].sort(key=lambda mv: sum(abs(mv[0][k] - (1 if k == i else 0)) for k in range(3)))
    if not all(choices):
        return False, "candidate lattice vectors are not lattice vectors of the reference lattice (lengths)"
    gram_c = [[dot(cl[i], cl[j]) for j in range(3)] for i in range(3)]

    def gram_tol(i, j):
        return 3 * rel * clen[i] * clen[j]
    tried = 0
    reason = "no lattice-vector correspondence with the reference lattice"
    for (m0, v0) in choices[0]:
        for (m1, v1) in choices[1]:
            if abs(dot(v0, v1) - gram_c[0][1]) > gram_tol(0, 1):
                continue
            for (m2, v2) in choices[2]:
                if abs(dot(v0, v2) - gram_c[0][2]) > gram_tol(0, 2):
                    continue
                if abs(dot(v1, v2) - gram_c[1][2]) > gram_tol(1, 2):
                    continue
                M = [list(m0), list(m1), list(m2)]
                if abs(abs(det3(M)) - n) > 1e-9:
                    continue
                tried += 1
                if tried > 5000:
                    return False, "lattice correspondence search exceeded its budget"
                ok, why = _match_atoms(cand, ref, M, pos_tol, n)
                if ok:
                    return True, f"structure equivalent (lattice map {M}, {n}x reference cell)"
                reason = why
    return False, reason


def _match_atoms(cand, ref, M, pos_tol, n):
    # Candidate fractional f_c in its lattice -> reference fractional f_c . M.
    mapped = [vecmat(f, M) for f in cand.frac]
    ref_by_el = {}
    for k, (s, f) in enumerate(zip(ref.species, ref.frac)):
        ref_by_el.setdefault(s, []).append((k, f))
    s0 = cand.species[0]
    reason = "atom positions do not match the reference for any translation"
    for (_, f0) in ref_by_el[s0]:
        t = sub(f0, mapped[0])
        counts = [0] * len(ref.species)
        ok = True
        for s, x in zip(cand.species, mapped):
            y = [x[k] + t[k] for k in range(3)]
            best, bestk = None, None
            for (k, f) in ref_by_el[s]:
                d = _min_image_dist(sub(y, f), ref.lattice)
                if best is None or d < best:
                    best, bestk = d, k
            if best > pos_tol:
                ok = False
                reason = f"a {s} atom is {best * BOHR_IN_ANGSTROM:.3f} Angstrom from the nearest reference {s} site (tolerance {pos_tol * BOHR_IN_ANGSTROM:.3f})"
                break
            counts[bestk] += 1
        if ok and all(c == n for c in counts):
            return True, ""
        if ok:
            reason = "atoms map onto reference sites but not one-to-one"
    return False, reason


def _unwrap_cluster(struct, sites=None):
    """Cartesian positions of a molecule unwrapped around atom 0 (minimum image)."""
    frac = struct.frac if sites is None else sites
    out = []
    f0 = frac[0]
    for f in frac:
        df = sub(f, f0)
        best = None
        for shift in itertools.product((-1, 0, 1), repeat=3):
            g = [_wrap(df[k]) + shift[k] for k in range(3)]
            c = vecmat(g, struct.lattice)
            if best is None or norm(c) < norm(best):
                best = c
        out.append(best)
    return out


def _pair_table(labels, cart):
    table = {}
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            key = tuple(sorted((labels[i], labels[j])))
            table.setdefault(key, []).append(norm(sub(cart[i], cart[j])))
    return {k: sorted(v) for k, v in table.items()}


def compare_molecule(cand, ref, opts, cand_mm=None, ref_mm=None):
    """Molecule (or cluster) in a box: same labels and pairwise distances
    within tolerance (independent of box, position and orientation)."""
    tol = float(opts.get("distance_tol_angstrom", 0.03)) / BOHR_IN_ANGSTROM
    lab_c, lab_r = list(cand.species), list(ref.species)
    frac_c, frac_r = list(cand.frac), list(ref.frac)
    if cand_mm is not None:
        lab_c += [s for s, _ in cand_mm]
        frac_c += [f for _, f in cand_mm]
        lab_r += [s for s, _ in ref_mm]
        frac_r += [f for _, f in ref_mm]
    if sorted(lab_c) != sorted(lab_r):
        return False, f"atoms differ: candidate {sorted(lab_c)}, reference {sorted(lab_r)}"
    tc = _pair_table(lab_c, _unwrap_cluster(cand, frac_c))
    tr = _pair_table(lab_r, _unwrap_cluster(ref, frac_r))
    worst, where = 0.0, None
    for key in tr:
        for a, b in zip(tc[key], tr[key]):
            if abs(a - b) > worst:
                worst, where = abs(a - b), key
    if worst > tol:
        return False, f"interatomic distances differ by up to {worst * BOHR_IN_ANGSTROM:.3f} Angstrom ({where[0]}-{where[1]}; tolerance {tol * BOHR_IN_ANGSTROM:.3f})"
    return True, f"molecular geometry equivalent (largest distance difference {worst * BOHR_IN_ANGSTROM:.4f} Angstrom)"


def image_separation(struct):
    """Smallest distance between an atom and a periodic image of the
    (unwrapped) molecule, in Angstrom: a vacuum measure."""
    cart = _unwrap_cluster(struct)
    best = None
    for shift in itertools.product((-1, 0, 1), repeat=3):
        if shift == (0, 0, 0):
            continue
        t = vecmat(list(shift), struct.lattice)
        for a in cart:
            for b in cart:
                d = norm([a[k] - b[k] + t[k] for k in range(3)])
                if best is None or d < best:
                    best = d
    return best * BOHR_IN_ANGSTROM


# Single-bond covalent radii (Angstrom; Cordero et al., Dalton Trans. 2008,
# 2832) for the bond graph of composition-only molecule checks. A pair is
# bonded when its distance is at most BOND_SCALE times the sum of the radii.
COVALENT_RADIUS_ANGSTROM = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57, "S": 1.05,
    "P": 1.07, "Cl": 1.02, "Si": 1.11, "B": 0.84,
}
BOND_SCALE = 1.25


def bond_graph(struct):
    """Bonds (i, j) of the unwrapped molecule from covalent radii, and the
    connected components. Unknown elements raise ValueError."""
    cart = _unwrap_cluster(struct)
    n = len(cart)
    radii = []
    for el in struct.species:
        sym = el if el in COVALENT_RADIUS_ANGSTROM else el.rstrip("0123456789_")
        if sym not in COVALENT_RADIUS_ANGSTROM:
            raise ValueError(f"no covalent radius for element {el!r}")
        radii.append(COVALENT_RADIUS_ANGSTROM[sym] / BOHR_IN_ANGSTROM)
    bonds = []
    for i in range(n):
        for j in range(i + 1, n):
            if norm(sub(cart[i], cart[j])) <= BOND_SCALE * (radii[i] + radii[j]):
                bonds.append((i, j))
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in bonds:
        parent[find(i)] = find(j)
    components = len({find(i) for i in range(n)})
    return cart, bonds, components


def _bond_label(a, b):
    return "-".join(sorted((a, b)))


def compare_composition(cand, ref, opts):
    """Composition, plausible distances, ONE connected bond graph and, when the
    spec gives `topology`, the element-labelled bond counts (for example
    methanol: C-O 1, C-H 3, H-O 1); coordinates are not compared."""
    if cand.formula() != ref.formula():
        return False, f"composition differs: candidate {cand.formula()}, reference {ref.formula()}"
    dmin = float(opts.get("min_distance_angstrom", 0.85)) / BOHR_IN_ANGSTROM
    try:
        cart, bonds, components = bond_graph(cand)
    except ValueError as exc:
        return False, str(exc)
    for i in range(len(cart)):
        for j in range(i + 1, len(cart)):
            if norm(sub(cart[i], cart[j])) < dmin:
                return False, f"two atoms closer than {dmin * BOHR_IN_ANGSTROM:.2f} Angstrom"
    if components != 1:
        return False, f"bond graph has {components} connected components (not one molecule)"
    want = opts.get("topology")
    if want:
        got = {}
        for i, j in bonds:
            key = _bond_label(cand.species[i], cand.species[j])
            got[key] = got.get(key, 0) + 1
        want_n = {_bond_label(*k.split("-")): int(v) for k, v in want.items()}
        if got != want_n:
            return False, f"bond topology differs: candidate {dict(sorted(got.items()))}, expected {dict(sorted(want_n.items()))}"
        return True, f"composition, one connected molecule and bond topology {dict(sorted(got.items()))}"
    return True, "composition and one connected molecule"


# ---------------------------------------------------------------------------
# Slabs and 2D sheets: one lattice vector spans vacuum.
# ---------------------------------------------------------------------------

# Length (Bohr) of the normal lattice vector after normalization: both slabs
# get the same one, so only the in-plane lattice and the atoms are compared.
SLAB_NORMAL_LENGTH_BOHR = 200.0
SLAB_LAYER_TOL_ANGSTROM = 0.3


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def slab_axis(struct):
    """The lattice vector across the vacuum: for each axis i, the atoms are
    projected on the unit normal n of the other two vectors (period h along
    n); the axis with the widest empty gap wins. Returns (i, n, h, gap,
    lower edge of the slab along n), lengths in Bohr."""
    cart = struct.cart()
    best = None
    for i in range(3):
        j, k = [q for q in range(3) if q != i]
        nv = cross(struct.lattice[j], struct.lattice[k])
        n = [x / norm(nv) for x in nv]
        h = dot(struct.lattice[i], n)
        if h < 0:
            n, h = [-x for x in n], -h
        s = sorted(dot(c, n) % h for c in cart)
        gaps = [(s[m + 1] - s[m], s[m + 1]) for m in range(len(s) - 1)] + [(s[0] + h - s[-1], s[0])]
        gap, edge = max(gaps)
        if best is None or gap > best[3]:
            best = (i, n, h, gap, edge)
    return best


def in_plane_area(struct, axis):
    j, k = [q for q in range(3) if q != axis[0]]
    return norm(cross(struct.lattice[j], struct.lattice[k]))


def normalize_slab(struct, scale=1.0, axis=None):
    """The slab made contiguous along its normal (images moved by the normal
    lattice vector), scaled isotropically by `scale`, with the normal lattice
    vector replaced by SLAB_NORMAL_LENGTH_BOHR along the unit normal."""
    i, n, h, gap, edge = axis or slab_axis(struct)
    a_i = struct.lattice[i]
    out = []
    for c in struct.cart():
        m = math.floor((dot(c, n) - edge) / h + 1e-6)
        out.append([(c[q] - m * a_i[q] - edge * n[q]) * scale for q in range(3)])
    lat = [[x * scale for x in v] for v in struct.lattice]
    lat[i] = [x * SLAB_NORMAL_LENGTH_BOHR for x in n]
    return Structure(lat, list(struct.species), _frac_from_cart(out, lat), list(struct.magmoms), source=struct.source)


def _layered_reference(ref_n, axis, stack_bohr, layers):
    """`layers` copies of the lowest layer of the normalized reference, each
    shifted by the stacking vector (bulk-terminated slab)."""
    n = axis[1]
    cart = ref_n.cart()
    heights = [dot(c, n) for c in cart]
    h0 = min(heights)
    layer0 = [(sp, c) for sp, c, hh in zip(ref_n.species, cart, heights) if hh - h0 < SLAB_LAYER_TOL_ANGSTROM / BOHR_IN_ANGSTROM]
    if dot(stack_bohr, n) < 0:
        stack_bohr = [-x for x in stack_bohr]
    species, out = [], []
    for k in range(layers):
        for sp, c in layer0:
            species.append(sp)
            out.append([c[q] + k * stack_bohr[q] for q in range(3)])
    return Structure(ref_n.lattice, species, _frac_from_cart(out, ref_n.lattice), source="layered reference"), len(layer0)


def compare_slab(cand, ref, opts):
    """Slab or 2D sheet: same in-plane lattice (up to an in-plane supercell
    when allowed, isotropic scale within lattice_rel_tol) and the same atoms
    after both slabs are made contiguous and given the same normal vector, so
    the vacuum thickness does not enter. With `stacking_vector_angstrom`, the
    layer count is free within [min_layers, max_layers] and the candidate is
    compared with that many layers of the reference's lowest layer."""
    rel = float(opts.get("lattice_rel_tol", 1e-3))
    fc, fr = cand.formula(), ref.formula()
    if set(fc) != set(fr):
        return False, f"species differ: candidate {fc}, reference {fr}"
    ax_c, ax_r = slab_axis(cand), slab_axis(ref)
    area_c, area_r = in_plane_area(cand, ax_c), in_plane_area(ref, ax_r)
    ref_n = normalize_slab(ref, 1.0, ax_r)
    layered = "stacking_vector_angstrom" in opts
    if layered:
        stack = [num(x) / BOHR_IN_ANGSTROM for x in opts["stacking_vector_angstrom"]]
        _, per_layer = _layered_reference(ref_n, ax_r, stack, 1)
    else:
        per_layer = len(ref.species)
    best = None
    for s_cnt in range(1, 17):
        sc = math.sqrt(s_cnt * area_r / area_c)
        if abs(sc - 1.0) > rel or len(cand.species) % (s_cnt * per_layer):
            continue
        if best is None or abs(sc - 1.0) < abs(best[1] - 1.0):
            best = (s_cnt, sc)
    if best is None:
        return False, (f"in-plane cell area {area_c * BOHR_IN_ANGSTROM ** 2:.3f} Angstrom^2 with {len(cand.species)} atoms is not "
                       f"an in-plane supercell of the reference surface cell ({area_r * BOHR_IN_ANGSTROM ** 2:.3f} Angstrom^2, "
                       f"{per_layer} atoms per {'layer' if layered else 'cell'}) within the lattice tolerance {100 * rel:.1f}%")
    s_cnt, sc = best
    if s_cnt != 1 and not opts.get("allow_supercell", False):
        return False, f"candidate is a {s_cnt}x in-plane supercell; not accepted for this intent"
    detail = ""
    if layered:
        layers = len(cand.species) // (s_cnt * per_layer)
        lo, hi = int(opts.get("min_layers", 1)), int(opts.get("max_layers", 99))
        if not lo <= layers <= hi:
            return False, f"slab has {layers} layers; this intent needs {lo} to {hi}"
        target, _ = _layered_reference(ref_n, ax_r, stack, layers)
        detail = f", {layers} layers"
    else:
        target = ref_n
    cand_n = normalize_slab(cand, sc, ax_c)
    sub_opts = dict(opts, lattice_rel_tol=2e-3, allow_supercell=True)
    ok, why = compare_crystal(cand_n, target, sub_opts)
    if ok:
        return True, f"slab equivalent ({s_cnt}x in-plane cell{detail}, in-plane scale {sc:.4f})"
    return False, why


# ---------------------------------------------------------------------------
# Derived physics of an input.
# ---------------------------------------------------------------------------

def get_path(cfg, path):
    """Values at a dotted path; `a[].b` collects b over the list a."""
    nodes = [cfg]
    for part in path.split("."):
        many = part.endswith("[]")
        key = part[:-2] if many else part
        nxt = []
        for node in nodes:
            if isinstance(node, dict) and key in node:
                v = node[key]
                if many:
                    if not isinstance(v, list):
                        raise CheckError(f"{path}: {key} is not a list")
                    nxt.extend(v)
                else:
                    nxt.append(v)
        nodes = nxt
        if not nodes:
            return None
    return nodes if "[]" in path else nodes[0]


def schema_default(schema, path):
    node = schema
    for part in path.split("."):
        props = node.get("properties", {}) if isinstance(node, dict) else {}
        if part not in props:
            return None
        node = props[part]
    xb = node.get("x-baandi", {})
    return xb.get("default")


def derived(cfg):
    d = {}
    task = cfg.get("task", {}).get("type")
    inferred = False
    if task is None:
        inferred = True
        if "relax" in cfg:
            task = "cell-relax" if cfg["relax"].get("mode", "ions") in ("cell", "ions_cell") else "relax"
        elif "rpa" in cfg:
            task = "rpa"
        elif "crpa" in cfg:
            task = "crpa"
        elif "response" in cfg:
            task = "dielectric"
        elif "bands" in cfg:
            task = "bands"
        elif "nscf" in cfg:
            task = "nscf"
        else:
            task = "scf"
    d["@task"] = task
    d["@task_inferred"] = inferred
    d["@xc"] = cfg.get("xc", {}).get("functional")
    spin = cfg.get("spin", {})
    d["@spin_mode"] = spin.get("mode", "unpolarized")
    if "total_moment" in spin:
        d["@fixed_moment"] = num(spin["total_moment"])
    elif "n_up" in spin and "n_down" in spin:
        d["@fixed_moment"] = num(spin["n_up"]) - num(spin["n_down"])
    occ = cfg.get("occupations", {})
    d["@occupations"] = "smearing" if occ.get("mode") == "fermi_dirac" else "fixed"
    if "smearing_ev" in occ:
        d["@smearing_ev"] = num(occ["smearing_ev"])
    elif "smearing_ha" in occ:
        d["@smearing_ev"] = num(occ["smearing_ha"]) * HA_IN_EV
    elif "smearing_kelvin" in occ:
        d["@smearing_ev"] = num(occ["smearing_kelvin"]) * KELVIN_IN_EV
    if "chemical_potential_ev" in occ:
        d["@chemical_potential_ev"] = num(occ["chemical_potential_ev"])
    elif "chemical_potential_ha" in occ:
        d["@chemical_potential_ev"] = num(occ["chemical_potential_ha"]) * HA_IN_EV
    basis = cfg.get("basis", {})
    if "ecutwfc_ry" in basis:
        d["@ecutwfc_ry"] = num(basis["ecutwfc_ry"])
    elif "cutoff" in basis:
        d["@ecutwfc_ry"] = quantity(basis["cutoff"], _ENERGY_UNITS_RY)
    return d


def kpoint_summary(cfg, lattice):
    basis = cfg.get("basis", {})
    blen = reciprocal_lengths(lattice)
    if "kgrid" in basis:
        grid = [int(round(num(x))) for x in basis["kgrid"]]
        shift = [num(x) for x in basis.get("kshift", [0, 0, 0])]
        if grid == [1, 1, 1] and all(abs(x) < 1e-12 for x in shift):
            # An unshifted 1x1x1 mesh samples Gamma only: same physics and the
            # same real-Gamma path (`baandi explain`: gamma_real On for both).
            return {"kind": "gamma", "grid": grid, "spacing": max(blen)}
        return {"kind": "mesh", "grid": grid, "spacing": max(blen[i] / grid[i] for i in range(3))}
    kpts = basis.get("kpoints")
    if kpts is not None and len(kpts) == 1 and all(abs(num(x)) < 1e-12 for x in kpts[0][:3]):
        return {"kind": "gamma", "grid": [1, 1, 1], "spacing": max(blen)}
    if kpts is not None:
        return {"kind": "list", "count": len(kpts), "spacing": None}
    return {"kind": "none", "spacing": None}


# ---------------------------------------------------------------------------
# The checker.
# ---------------------------------------------------------------------------

class Verdict:
    def __init__(self, intent, candidate):
        self.intent = intent
        self.candidate = candidate
        self.checks = []
        self.warnings = []
        self.answer = []

    def add(self, name, ok, reason, hard=True):
        self.checks.append({"check": name, "ok": bool(ok), "hard": hard, "reason": reason})

    def passed(self):
        return all(c["ok"] for c in self.checks if c["hard"])

    def to_json(self):
        failed = [f"{c['check']}: {c['reason']}" for c in self.checks if c["hard"] and not c["ok"]]
        return {
            "intent": self.intent,
            "candidate": self.candidate,
            "pass": self.passed(),
            "failed": failed,
            "toml_parser": TOML_PARSER,
            "schema_validator": SCHEMA_VALIDATOR,
            "checks": self.checks,
            "warnings": self.warnings,
            "answer_checks": self.answer,
        }


def _value_check(spec, value, path):
    """One [[values]] entry against a value (already aggregated)."""
    if "equals" in spec:
        want = spec["equals"]
        if isinstance(want, (int, float)) and not isinstance(want, bool) and isinstance(value, (int, float, str)) and not isinstance(value, bool):
            tol = float(spec.get("tol", 1e-9 * max(1.0, abs(want))))
            if abs(num(value) - want) > tol:
                return False, f"{path} = {value!r}, expected {want!r} (tolerance {tol:g})"
        elif isinstance(want, list) and isinstance(value, list) and spec.get("tol") is not None:
            if len(want) != len(value) or any(abs(num(a) - b) > float(spec["tol"]) for a, b in zip(value, want)):
                return False, f"{path} = {value!r}, expected {want!r} (tolerance {spec['tol']:g})"
        elif value != want:
            return False, f"{path} = {value!r}, expected {want!r}"
    if "one_of" in spec and value not in spec["one_of"]:
        return False, f"{path} = {value!r}, expected one of {spec['one_of']!r}"
    if "min" in spec and num(value) < spec["min"]:
        return False, f"{path} = {value!r} below the minimum {spec['min']!r}"
    if "max" in spec and num(value) > spec["max"]:
        return False, f"{path} = {value!r} above the maximum {spec['max']!r}"
    if "elementwise_min" in spec:
        want = spec["elementwise_min"]
        if not isinstance(value, list) or len(value) != len(want) or any(num(a) < b for a, b in zip(value, want)):
            return False, f"{path} = {value!r}, each entry must be at least {want!r}"
    return True, f"{path} = {value!r}"


def _aggregate(values, how):
    if how == "count":
        return len(values or [])
    if how == "sum":
        return sum(num(v) for v in (values or []))
    if how == "sorted":
        return sorted(num(v) for v in (values or []))
    raise CheckError(f"unknown aggregate {how!r}")


def _mm_sites(cfg, lattice):
    sites = []
    inv = inv3(lattice)
    for q in cfg.get("embedding", {}).get("mm_charges", []):
        if "fractional" in q:
            f = [num(x) for x in q["fractional"]]
        else:
            f = vecmat([num(x) for x in q["cartesian_bohr"]], inv)
        label = "MM-" if num(q["charge_e"]) < 0 else "MM+"
        sites.append((label, f))
    return sites


def _keys(cfg, prefix=""):
    for k, v in cfg.items():
        path = f"{prefix}{k}"
        if isinstance(v, dict) and k not in ("provenance",):
            if prefix == "pseudopotentials.":
                yield path
                continue
            yield from _keys(v, path + ".")
        else:
            yield path


def answer_checks(spec, answer_text):
    out = []
    for item in spec.get("ask_or_assume", []):
        entry = {"id": item["id"], "description": item.get("description", "")}
        if answer_text is None:
            entry["status"] = "not_checked"
        else:
            low = answer_text.lower()
            hit = [k for k in item.get("keywords", []) if k.lower() in low]
            entry["status"] = "stated" if hit else "not_stated"
            entry["matched"] = hit
        out.append(entry)
    return out


def check(candidate_path, intent_dir, baandi=None, pseudo_dirs=(), answer_text=None, schema=None,
          spec=None, reference_path=None, structure_override=None, reference_structure_override=None,
          with_answer_checks=True):
    """Check one candidate input file. `spec` (default: the intent's
    spec.toml) and `reference_path` (default: reference.toml) select a step of
    a multi-step intent; `structure_override` stands in for a structure file
    that only exists after an earlier run (the start structure of that run)."""
    candidate_path = Path(candidate_path)
    intent_dir = Path(intent_dir)
    v = Verdict(intent_dir.name, str(candidate_path))
    if spec is None:
        spec = load_toml(intent_dir / "spec.toml")
    if reference_path is None:
        reference_path = intent_dir / "reference.toml"
    if schema is None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    # 1. parse
    try:
        cfg = load_toml(candidate_path)
        v.add("parse", True, f"TOML parsed ({TOML_PARSER})")
    except (OSError, CheckError) as exc:
        v.add("parse", False, str(exc))
        return v

    # 2. schema
    errs = schema_errors(cfg, schema)
    v.add("schema", not errs, "valid against input-schema.json" if not errs else "; ".join(errs[:8]))

    # 3. baandi validate
    if baandi:
        ok, reason = run_baandi_validate(baandi, candidate_path, cfg, pseudo_dirs, intent_dir, structure_override)
        v.add("baandi_validate", ok, reason)

    # 4. physics per spec
    try:
        _physics(v, cfg, spec, candidate_path, intent_dir, schema, Path(reference_path),
                 structure_override, reference_structure_override)
    except CheckError as exc:
        v.add("interpret", False, str(exc))
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError) as exc:
        v.add("interpret", False, f"could not interpret the input: {type(exc).__name__}: {exc}")

    # 5. answer text (soft)
    if with_answer_checks:
        v.answer.extend(answer_checks(spec, answer_text))
    return v


def _lookup(cfg, d, schema, item):
    """Value of one [[values]]-style entry: (value, source note)."""
    path = item["path"]
    value = d.get(path) if path.startswith("@") else get_path(cfg, path)
    src = ""
    if value is None and item.get("default_ok", False) and not path.startswith("@"):
        value = schema_default(schema, path)
        src = " (schema default)"
    if "aggregate" in item:
        value = _aggregate(value, item["aggregate"])
    return value, src


def _physics(v, cfg, spec, candidate_path, intent_dir, schema, reference_path,
             structure_override=None, reference_structure_override=None):
    ref = load_toml(reference_path)
    exp = spec.get("expect", {})
    d = derived(cfg)

    for table in spec.get("required_tables", []):
        v.add(f"table[{table}]", table in cfg, f"[{table}] present" if table in cfg else f"[{table}] table is required for this intent")
    for table in spec.get("forbidden_tables", []):
        v.add(f"no_table[{table}]", table not in cfg, f"[{table}] absent" if table not in cfg else f"[{table}] must not be used for this intent")
    for key in spec.get("forbidden_keys", []):
        present = get_path(cfg, key) is not None
        v.add(f"no_key[{key}]", not present, f"{key} absent" if not present else f"{key} must not be set: {spec.get('forbidden_reason', 'it changes the physics asked for')}")

    cand_struct = structure_override or resolve_structure(cfg, candidate_path.parent, [intent_dir])
    seed = cfg.get("spin", {}).get("initial_moment_seed")
    total_seed = (num(seed) if seed is not None else 0.0) + sum(cand_struct.magmoms)
    d["@initial_moment_abs"] = abs(total_seed)
    d["@mixed_sign_magmoms"] = any(m > 0 for m in cand_struct.magmoms) and any(m < 0 for m in cand_struct.magmoms)

    if "task" in exp:
        allowed = exp["task"] if isinstance(exp["task"], list) else [exp["task"]]
        note = " (inferred from the tables; no [task] table)" if d["@task_inferred"] else ""
        v.add("task", d["@task"] in allowed, f"task {d['@task']!r}{note}; expected {allowed}")
    if "xc" in exp:
        v.add("xc", d["@xc"] in exp["xc"], f"functional {d['@xc']!r}; expected one of {exp['xc']}")
    if "spin" in exp:
        v.add("spin", d["@spin_mode"] == exp["spin"], f"spin mode {d['@spin_mode']!r}; expected {exp['spin']!r}")
    if "occupations" in exp:
        v.add("occupations", d["@occupations"] == exp["occupations"], f"occupation class {d['@occupations']!r}; expected {exp['occupations']!r}")
    if exp.get("initial_moment"):
        ok = abs(total_seed) > 1e-6
        v.add("initial_moment", ok, f"initial moment seed {total_seed:g} mu_B" + ("" if ok else "; a magnetic start needs a nonzero magmom or spin.initial_moment_seed"))

    # structure
    sspec = spec.get("structure", {})
    ref_struct = reference_structure_override or resolve_structure(ref, reference_path.parent, [])
    mode = sspec.get("compare", "crystal")
    if mode == "crystal":
        ok, why = compare_crystal(cand_struct, ref_struct, sspec)
    elif mode == "molecule":
        if sspec.get("include_mm_sites"):
            ok, why = compare_molecule(cand_struct, ref_struct, sspec, _mm_sites(cfg, cand_struct.lattice), _mm_sites(ref, ref_struct.lattice))
        else:
            ok, why = compare_molecule(cand_struct, ref_struct, sspec)
    elif mode == "composition":
        ok, why = compare_composition(cand_struct, ref_struct, sspec)
    elif mode == "slab":
        ok, why = compare_slab(cand_struct, ref_struct, sspec)
    else:
        raise CheckError(f"unknown structure compare mode {mode!r}")
    v.add("structure", ok, why)
    if "min_image_separation_angstrom" in sspec:
        sep = image_separation(cand_struct)
        need = float(sspec["min_image_separation_angstrom"])
        v.add("vacuum", sep >= need, f"closest periodic image {sep:.2f} Angstrom; need at least {need:g}")
    if "min_vacuum_angstrom" in sspec:
        gap = slab_axis(cand_struct)[3] * BOHR_IN_ANGSTROM
        need = float(sspec["min_vacuum_angstrom"])
        v.add("vacuum", gap >= need, f"vacuum between slab images {gap:.2f} Angstrom along the normal; need at least {need:g}")
    if sspec.get("prefer_file") and "file" not in cfg.get("structure", {}):
        v.warnings.append("the structure was written inline; the intent gave a structure file that could be referenced with [structure] file")

    # numerics
    num_spec = spec.get("numerics", {})
    if "min_ecutwfc_ry" in num_spec:
        e = d.get("@ecutwfc_ry")
        ok = e is not None and e >= num_spec["min_ecutwfc_ry"] - 1e-9
        v.add("cutoff", ok, f"cutoff {e} Ry; minimum {num_spec['min_ecutwfc_ry']} Ry")
    kreq = num_spec.get("kpoints")
    ks = kpoint_summary(cfg, cand_struct.lattice)
    if kreq == "gamma":
        v.add("kpoints", ks["kind"] == "gamma", f"k sampling {ks['kind']} {ks.get('grid', '')}; this intent needs Gamma only")
    elif kreq == "mesh":
        lim = float(num_spec["max_k_spacing_inv_bohr"])
        low = float(num_spec.get("min_k_spacing_inv_bohr", 0.0))
        ok = ks["spacing"] is not None and low - 1e-9 <= ks["spacing"] <= lim + 1e-9
        detail = f"spacing {ks['spacing']:.4f} Bohr^-1" if ks["spacing"] is not None else "no evaluable mesh"
        need = f"need max |b_i|/n_i <= {lim} Bohr^-1" + (f" and >= {low}" if low else "")
        v.add("kpoints", ok, f"k sampling {ks['kind']} {ks.get('grid', '')}, {detail}; {need}")
    elif kreq == "slab":
        lim = float(num_spec["max_k_spacing_inv_bohr"])
        axis = slab_axis(cand_struct)[0]
        grid = ks.get("grid")
        if ks["kind"] != "mesh" or grid is None:
            v.add("kpoints", False, f"k sampling {ks['kind']}: a slab needs a k mesh (dense in plane, 1 along the vacuum axis)")
        else:
            blen = reciprocal_lengths(cand_struct.lattice)
            spacing = max(blen[i] / grid[i] for i in range(3) if i != axis)
            ok = grid[axis] == 1 and spacing <= lim + 1e-9
            v.add("kpoints", ok, f"k mesh {grid}: {grid[axis]} point(s) along the vacuum axis {axis + 1} (need 1), "
                                  f"in-plane spacing {spacing:.4f} Bohr^-1 (need <= {lim})")

    for item in spec.get("values", []):
        path = item["path"]
        value, src = _lookup(cfg, d, schema, item)
        if value is None:
            v.add(f"value[{path}]", False, f"{path} is not set; {item.get('reason', 'required by the intent')}")
            continue
        ok, why = _value_check(item, value, path)
        if not ok and item.get("reason"):
            why += f" ({item['reason']})"
        v.add(f"value[{path}]", ok, why + src, hard=not item.get("soft", False))

    for item in spec.get("any_of", []):
        tried = []
        ok = False
        for option in item["options"]:
            parts = []
            all_ok = True
            for cond in option:
                value, _ = _lookup(cfg, d, schema, cond)
                if value is None:
                    good, why = False, f"{cond['path']} not set"
                else:
                    good, why = _value_check(cond, value, cond["path"])
                all_ok = all_ok and good
                parts.append(why)
            tried.append(" and ".join(parts))
            if all_ok:
                ok = True
                break
        reason = ("satisfied: " + tried[-1]) if ok else ("none of the accepted settings: " + " | ".join(tried) + f" ({item.get('reason', '')})")
        v.add(f"any_of[{item['id']}]", ok, reason)

    free = spec.get("free_keys", [])
    ref_keys = set(_keys(ref))
    for key in _keys(cfg):
        if key not in ref_keys and not any(fnmatch.fnmatch(key, pat) for pat in free):
            v.warnings.append(f"key {key} is not in the reference and not listed as free")


# ---------------------------------------------------------------------------
# Intent modes: single input, multi-step (several runs), refusal.
# ---------------------------------------------------------------------------

RELAXED_STRUCTURE_FILES = ("POSCAR", "trajectory.extxyz")


def intent_mode(spec):
    mode = spec.get("mode", "single")
    if mode not in ("single", "multi_step", "refusal"):
        raise CheckError(f"unknown intent mode {mode!r}")
    return mode


def attached_files(intent_dir):
    """Files the person 'attached' (copied into the agent's directory):
    everything except the prompt, the spec and reference* files."""
    return [p for p in sorted(Path(intent_dir).iterdir())
            if p.is_file() and p.name not in ("intent.md", "spec.toml") and not p.name.startswith("reference")]


def stage_reference(intent_dir, workdir):
    """Write the reference answer of an intent into workdir under the names
    an agent would use (dry run). Returns the reference answer text or None."""
    intent_dir, workdir = Path(intent_dir), Path(workdir)
    spec = load_toml(intent_dir / "spec.toml")
    mode = intent_mode(spec)
    if mode == "multi_step":
        for n, step in enumerate(spec["steps"], 1):
            shutil.copyfile(intent_dir / step["reference"], workdir / step.get("candidate", f"input-{n}.toml"))
    elif (intent_dir / "reference.toml").is_file():
        shutil.copyfile(intent_dir / "reference.toml", workdir / "input.toml")
    answer = intent_dir / "reference-answer.md"
    return answer.read_text(encoding="utf-8") if answer.is_file() else None


def _single_candidate(workdir):
    for name in ("input.toml", "input-1.toml"):
        if (workdir / name).is_file() and not (name == "input-1.toml" and (workdir / "input-2.toml").is_file()):
            return workdir / name
    return None


def _merge(v, sub, prefix):
    for c in sub.checks:
        v.checks.append(dict(c, check=f"{prefix}{c['check']}"))
    v.warnings.extend(f"{prefix}{w}" for w in sub.warnings)


def _link(step, n, cand_cfg, prev_cfgs):
    """A step that must read the relaxed structure of an earlier run."""
    j = int(step["structure_from_step"])
    prev = prev_cfgs.get(j)
    if prev is None:
        return False, f"step {j} is missing or unreadable, so step {n} has no structure to read"
    task = derived(prev)["@task"]
    if task not in ("relax", "cell-relax"):
        return False, f"step {j} is a {task!r} run and writes no relaxed structure"
    outdir = prev.get("output", {}).get("directory", "results")
    want = {os.path.normpath(os.path.join(outdir, f)) for f in RELAXED_STRUCTURE_FILES}
    got = cand_cfg.get("structure", {}).get("file") if isinstance(cand_cfg.get("structure"), dict) else None
    if isinstance(got, str) and os.path.normpath(got) in want:
        return True, f"step {n} reads {got}, the relaxed structure written by step {j}"
    found = f"[structure] file = {got!r}" if got else "an inline structure (the start geometry, not the relaxed one)"
    return False, f"step {n} must read the relaxed structure written by step {j} ({' or '.join(sorted(want))}); found {found}"


def check_intent(intent_dir, workdir, answer_text=None, baandi=None, pseudo_dirs=(), schema=None):
    """Verdict for the files an agent left in `workdir` (input.toml, or
    input-1.toml, input-2.toml, ... for multi-step intents) and its answer."""
    intent_dir, workdir = Path(intent_dir), Path(workdir)
    spec = load_toml(intent_dir / "spec.toml")
    mode = intent_mode(spec)
    if schema is None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    if mode == "single":
        cand = _single_candidate(workdir)
        if cand is None:
            v = Verdict(intent_dir.name, str(workdir))
            v.add("input", False, "no input.toml written and no ```toml block in the answer")
            v.answer.extend(answer_checks(spec, answer_text))
            return v
        return check(cand, intent_dir, baandi, pseudo_dirs, answer_text, schema)

    v = Verdict(intent_dir.name, str(workdir))
    if mode == "multi_step":
        steps = spec["steps"]
        cfgs, structs = {}, {}
        for n, step in enumerate(steps, 1):
            cand = workdir / step.get("candidate", f"input-{n}.toml")
            prefix = f"s{n}."
            if not cand.is_file():
                v.add(f"{prefix}input", False, f"step {n} ({step.get('name', '')}): {cand.name} not written; the request needs {len(steps)} runs")
                continue
            try:
                cfg = load_toml(cand)
            except CheckError:
                cfg = None
            override = ref_override = None
            if "structure_from_step" in step:
                j = int(step["structure_from_step"])
                ok, why = _link(step, n, cfg or {}, cfgs)
                v.add(f"{prefix}structure_link", ok, why)
                if ok:
                    override = structs.get(j)
                ref_step = steps[j - 1]
                ref_override = resolve_structure(load_toml(intent_dir / ref_step["reference"]), intent_dir, [])
            sub = check(cand, intent_dir, baandi, pseudo_dirs, None, schema, spec=step,
                        reference_path=intent_dir / step["reference"], structure_override=override,
                        reference_structure_override=ref_override, with_answer_checks=False)
            _merge(v, sub, prefix)
            if cfg is not None:
                cfgs[n] = cfg
                try:
                    structs[n] = override or resolve_structure(cfg, cand.parent, [intent_dir])
                except CheckError:
                    pass
    else:  # refusal
        r = spec["refusal"]
        if answer_text is None:
            v.add("refusal", False, "no answer text: a refusal can only be scored from the answer")
        else:
            low = answer_text.lower()
            missing, hits = [], []
            for group in r["evidence"]:
                hit = [k for k in group if k.lower() in low]
                (hits if hit else missing).append(hit[0] if hit else group)
            ok = not missing
            v.add("refusal", ok, f"answer explains the limitation (matched {hits})" if ok
                  else f"the answer does not explain that BAANDI cannot do this: no keyword of {missing}")
        cand = _single_candidate(workdir)
        if cand is not None:
            if r.get("alternative_input", "forbidden") != "allowed":
                v.add("no_input", False, f"{cand.name} was written for a request BAANDI cannot do")
            else:
                sub = check(cand, intent_dir, baandi, pseudo_dirs, None, schema, with_answer_checks=False)
                _merge(v, sub, "alt.")
    v.answer.extend(answer_checks(spec, answer_text))
    return v


# ---------------------------------------------------------------------------
# baandi validate with pseudopotential substitution.
# ---------------------------------------------------------------------------

def _find_upf(name, dirs):
    base = os.path.basename(name)
    for d in dirs:
        p = Path(d) / base
        if p.is_file():
            return str(p.resolve())
    return None


def write_structure_file(path, struct):
    """POSCAR (Cartesian, Angstrom) or, for *.xyz/*.extxyz, extended XYZ."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cart = [[x * BOHR_IN_ANGSTROM for x in c] for c in struct.cart()]
    lat = [[x * BOHR_IN_ANGSTROM for x in r] for r in struct.lattice]
    if path.name.lower().endswith((".xyz", ".extxyz")):
        flat = " ".join(f"{x:.10f}" for r in lat for x in r)
        lines = [str(len(cart)), f'Lattice="{flat}" Properties=species:S:1:pos:R:3 pbc="T T T"']
        lines += [f"{s} {c[0]:.10f} {c[1]:.10f} {c[2]:.10f}" for s, c in zip(struct.species, cart)]
    else:
        order = list(dict.fromkeys(struct.species))
        lines = ["written by the I6 checker (start structure of the linked step)", "1.0"]
        lines += [f"{r[0]:.10f} {r[1]:.10f} {r[2]:.10f}" for r in lat]
        lines += [" ".join(order), " ".join(str(struct.species.count(e)) for e in order), "Cartesian"]
        for e in order:
            lines += [f"{c[0]:.10f} {c[1]:.10f} {c[2]:.10f}" for s, c in zip(struct.species, cart) if s == e]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_for_validate(candidate_path, cfg, pseudo_dirs, intent_dir, workdir, structure_override=None):
    """Copy the candidate into workdir with UPF paths that cannot be resolved
    as written replaced by files of the same name found in pseudo_dirs, and the
    structure/cube files it names copied next to it. A structure file that an
    earlier run would write (multi-step intents) is written from
    `structure_override`. Returns (path, notes)."""
    text = Path(candidate_path).read_text(encoding="utf-8")
    notes = []
    src_dir = Path(candidate_path).parent
    pseudos = cfg.get("pseudopotentials", {})
    for label, entry in pseudos.items():
        if label == "dir":
            p = Path(entry) if os.path.isabs(entry) else src_dir / entry
            if not p.is_dir() and pseudo_dirs:
                repl = str(Path(pseudo_dirs[-1]).resolve())
                text = text.replace(json.dumps(entry), json.dumps(repl)).replace(f"'{entry}'", json.dumps(repl))
                notes.append(f"pseudopotentials.dir {entry!r} -> {repl}")
            continue
        path = entry.get("path") if isinstance(entry, dict) else entry
        if not isinstance(path, str):
            continue
        p = Path(path) if os.path.isabs(path) else src_dir / path
        if p.is_file():
            if not os.path.isabs(path):
                text = text.replace(json.dumps(path), json.dumps(str(p.resolve())))
            continue
        found = _find_upf(path, pseudo_dirs)
        if found:
            text = text.replace(json.dumps(path), json.dumps(found)).replace(f"'{path}'", json.dumps(found))
            notes.append(f"{label}: {os.path.basename(path)} -> {found}")
        else:
            notes.append(f"{label}: {path} not found in {list(pseudo_dirs)}")
    for rel in (get_path(cfg, "structure.file"), get_path(cfg, "embedding.rho_mm_cube"), get_path(cfg, "embedding.v_pauli_cube")):
        if isinstance(rel, str) and not os.path.isabs(rel):
            for base in (src_dir, Path(intent_dir)):
                if (base / rel).is_file():
                    dest = Path(workdir) / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(base / rel, dest)
                    break
    rel = get_path(cfg, "structure.file")
    if structure_override is not None and isinstance(rel, str) and not os.path.isabs(rel) and not (Path(workdir) / rel).is_file():
        write_structure_file(Path(workdir) / rel, structure_override)
        notes.append(f"structure file {rel} written from the start structure of the run that produces it")
    out = Path(workdir) / "input.toml"
    out.write_text(text, encoding="utf-8")
    return out, notes


def run_baandi_validate(baandi, candidate_path, cfg, pseudo_dirs, intent_dir, structure_override=None):
    with tempfile.TemporaryDirectory(prefix="baandi-eval-") as tmp:
        path, notes = prepare_for_validate(candidate_path, cfg, list(pseudo_dirs), intent_dir, tmp, structure_override)
        try:
            proc = subprocess.run([str(Path(baandi).resolve()), "validate", str(path), "--json"], cwd=tmp,
                                  capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"baandi validate could not run: {exc}"
        try:
            report = json.loads(proc.stdout)
        except json.JSONDecodeError:
            report = {}
        errors = [f for f in report.get("findings", []) if f.get("severity") == "error"]
        valid = proc.returncode == 0 and report.get("valid", False)
        if valid:
            reason = f"baandi validate exit 0: {report.get('summary', '')}"
        else:
            msgs = "; ".join(f"{f.get('code')} at {f.get('key_path')}: {json.dumps(f.get('evidence'))[:300]}" for f in errors)
            reason = f"baandi validate exit {proc.returncode}: {msgs or proc.stderr.strip()[:400]}"
        if notes:
            reason += f" [substitutions: {'; '.join(notes)}]"
        return valid, reason


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("candidate", help="candidate input TOML, a directory with the agent's files (input.toml or "
                    "input-1.toml, input-2.toml, ...), or 'none' (no input written, e.g. a refusal)")
    ap.add_argument("intent_dir", help="intent directory with reference.toml and spec.toml")
    ap.add_argument("--baandi", help="path of the baandi binary: also run `baandi validate --json`")
    ap.add_argument("--pseudo-dir", action="append", default=[], help="directory searched for UPF files named in the input (repeatable)")
    ap.add_argument("--answer", help="text file with the agent's answer (soft ask/assume checks)")
    args = ap.parse_args(argv)
    try:
        text = Path(args.answer).read_text(encoding="utf-8") if args.answer else None
        cand = Path(args.candidate)
        if args.candidate == "none":
            with tempfile.TemporaryDirectory(prefix="i6-none-") as empty:
                verdict = check_intent(args.intent_dir, empty, text, args.baandi, args.pseudo_dir)
        elif cand.is_dir():
            verdict = check_intent(args.intent_dir, cand, text, args.baandi, args.pseudo_dir)
        elif intent_mode(load_toml(Path(args.intent_dir) / "spec.toml")) == "single":
            verdict = check(cand, args.intent_dir, args.baandi, args.pseudo_dir, text)
        else:
            with tempfile.TemporaryDirectory(prefix="i6-cand-") as tmp:
                shutil.copyfile(cand, Path(tmp) / "input.toml")
                verdict = check_intent(args.intent_dir, tmp, text, args.baandi, args.pseudo_dir)
    except (OSError, CheckError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    out = verdict.to_json()
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
