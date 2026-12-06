"""Deterministic seven-tool offline runtime used in Pillar-2 benchmarks."""

import ast
import datetime
import math


def luhn(s):
    digits = [int(c) for c in str(s) if c.isdigit()][::-1]
    if not digits:
        return False
    total = 0
    for i, x in enumerate(digits):
        if i % 2 == 1:
            x *= 2
            if x > 9:
                x -= 9
        total += x
    return total % 10 == 0


def valid_ipv4(s):
    parts = str(s).strip().split(".")
    return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 and str(int(p)) == p for p in parts)


def valid_iso(s):
    try:
        datetime.date.fromisoformat(str(s).strip())
        return True
    except Exception:
        return False


def leapcount(a, b):
    is_leap = lambda y: (y % 4 == 0 and y % 100 != 0) or y % 400 == 0
    return sum(1 for y in range(int(a), int(b) + 1) if is_leap(y))


FACT = {"mi_km": 1.609344, "floz_ml": 29.5735295625, "stone_kg": 6.35029318, "gib": 1024**3}

_UNIT_ALIAS = {
    "f": "f", "fahrenheit": "f", "degf": "f", "degrees fahrenheit": "f",
    "c": "c", "celsius": "c", "degc": "c", "degrees celsius": "c",
    "mi": "mi", "mile": "mi", "miles": "mi",
    "km": "km", "kilometre": "km", "kilometres": "km", "kilometer": "km", "kilometers": "km",
    "gib": "gib", "bytes": "bytes", "b": "bytes", "byte": "bytes",
    "ml": "ml", "millilitre": "ml", "millilitres": "ml", "milliliter": "ml", "milliliters": "ml",
    "floz": "floz", "fl oz": "floz", "fl_oz": "floz", "ounce": "floz", "ounces": "floz",
    "us fluid ounce": "floz", "us fluid ounces": "floz", "us_fl_oz": "floz",
    "stone": "stone", "stones": "stone", "stone_lb": "stone",
    "kg": "kg", "kilogram": "kg", "kilograms": "kg",
}


def convert(value=None, from_unit="", to_unit="", pounds=0):
    if value is None or isinstance(value, bool):
        raise ValueError("convert requires numeric 'value'")
    try:
        v = float(value)
        lb = float(pounds or 0)
    except Exception as exc:
        raise ValueError(f"convert 'value' and 'pounds' must be pure numbers: {exc}")
    u = _UNIT_ALIAS.get((from_unit or "").strip().lower(), (from_unit or "").strip().lower())
    t = _UNIT_ALIAS.get((to_unit or "").strip().lower(), (to_unit or "").strip().lower())
    if u == "f" and t == "c":
        return (v - 32) * 5 / 9
    if u == "mi" and t == "km":
        return v * FACT["mi_km"]
    if u == "gib" and t == "bytes":
        return v * FACT["gib"]
    if u == "ml" and t == "floz":
        return v / FACT["floz_ml"]
    if u == "stone" and t == "kg":
        return (v * 14 + lb) * 0.45359237
    raise ValueError(f"unsupported conversion {from_unit}->{to_unit}; allowed: f->c, mi->km, gib->bytes, ml->floz, stone->kg")


def finance(kind="", principal=None, rate_pct=0, years=0, compounds_per_year=1, extra=0, old_value=None, new_value=None):
    if kind == "percent_change":
        old_v = old_value if old_value is not None else principal
        new_v = new_value if new_value is not None else extra
        if old_v is None or new_v is None or not float(old_v):
            raise ValueError("percent_change requires non-zero old_value and new_value")
        return (float(new_v) - float(old_v)) / float(old_v) * 100.0
    if principal is None:
        raise ValueError("finance requires numeric 'principal'")
    p = float(principal)
    r = float(rate_pct or 0) / 100.0
    y = float(years or 0)
    n = float(compounds_per_year or 1)
    if kind in ("compound", "compound_interest"):
        return p * (1 + r / n) ** (n * y)
    if kind in ("compound_minus_simple", "difference"):
        return p * (1 + r / n) ** (n * y) - p * (1 + r * y)
    if kind == "discount_tax":
        return p * (1 - r) * (1 + float(extra) / 100.0)
    if kind == "compound_then":
        return p * (1 + r) * (1 + float(extra) / 100.0)
    raise ValueError(f"unsupported finance kind '{kind}'")


def date_op(op="", a="", b="", n=0):
    if op == "days_between":
        return (datetime.date.fromisoformat(str(b).strip()) - datetime.date.fromisoformat(str(a).strip())).days
    if op == "weekday":
        return datetime.date.fromisoformat(str(a).strip()).strftime("%A").lower()
    if op == "add_days":
        return (datetime.date.fromisoformat(str(a).strip()) + datetime.timedelta(days=int(n))).isoformat()
    if op == "leapcount":
        return leapcount(a, b)
    raise ValueError(f"unsupported date_op '{op}'")


def base_op(op="", a=None, b=None, m=None):
    if op == "modpow":
        if a is None or b is None or m is None:
            raise ValueError("modpow requires integer args a, b, m")
        return pow(int(a), int(b), int(m))
    if op == "gcd":
        if a is None or b is None:
            raise ValueError("gcd requires integer args a, b")
        return math.gcd(int(a), int(b))
    if op == "hex_to_dec":
        return int(str(a).strip(), 16)
    if op == "bin_to_dec":
        return int(str(a).strip(), 2)
    raise ValueError(f"unsupported base_op '{op}'")


def check(kind="", value=""):
    if kind == "luhn":
        return bool(luhn(str(value)))
    if kind == "ipv4":
        return bool(valid_ipv4(str(value)))
    if kind == "iso":
        return bool(valid_iso(str(value)))
    raise ValueError(f"unsupported check kind '{kind}'")


def prec(op="", vals=None, count=1):
    if vals is None or not isinstance(vals, (list, tuple)) or len(vals) == 0:
        raise ValueError("prec requires non-empty JSON array 'vals'")
    fvals = [float(v) for v in vals]
    if op == "as_double":
        return float(fvals[0])
    if op == "add":
        if len(fvals) < 2:
            raise ValueError("prec(op='add') requires >=2 numbers in vals")
        return fvals[0] + fvals[1]
    if op == "mul":
        if len(fvals) < 2:
            raise ValueError("prec(op='mul') requires >=2 numbers in vals")
        return fvals[0] * fvals[1]
    if op == "div":
        if len(fvals) < 2:
            raise ValueError("prec(op='div') requires >=2 numbers in vals")
        return fvals[0] / fvals[1]
    if op == "sum_repeat":
        cnt = int(count or 1)
        if cnt < 1 or cnt > 1000:
            raise ValueError(f"prec sum_repeat count={cnt} out of range [1, 1000]")
        return sum(fvals * cnt)
    raise ValueError(f"unsupported prec op '{op}'")


def calc(expr=""):
    s = str(expr or "").strip()
    if not s:
        raise ValueError("calc requires non-empty 'expr'")
    if "^" in s:
        raise ValueError("use ** for exponentiation instead of ^ in Python expr")
    tree = ast.parse(s, mode="eval")
    allowed = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
        ast.UAdd, ast.USub,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"disallowed AST node {type(node).__name__} in calc expr")
    return eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, {})


TOOLS = {
    "convert": convert,
    "finance": finance,
    "date_op": date_op,
    "base_op": base_op,
    "check": check,
    "prec": prec,
    "calc": calc,
}
