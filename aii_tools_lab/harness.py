"""Two-stage router + isolated slot-card harness and 64-item benchmark suite."""

import datetime
import inspect
import json
import math
import re

from .grounding import grounding_check
from .tools import TOOLS, leapcount, luhn, valid_ipv4, valid_iso

ROUTER_SYS = (
    "Classify which ONE Python tool solves the problem. "
    "Reply ONLY with JSON: {\"tool\": \"<name>\"}."
)

ROUTER_PROMPT_TMPL = """Choose exactly ONE tool from:
- calc: arithmetic (+, -, *, /, // integer-div, ** powers/squared, parentheses; NO modulo)
- convert: unit and temperature conversion (degrees Fahrenheit/Celsius, miles/km, GiB/bytes, ml/floz, stone+pounds/kg)
- finance: compound interest, compound vs simple difference, discount+tax, percent change, sequential % up/down
- date_op: days between two dates, age in days, weekday name, add N days to a date, count leap years between years
- base_op: modular power (a^b modulo m), gcd(a,b), hex-to-decimal, binary-to-decimal
- check: boolean yes/no validity question ('is ... a valid Luhn/IPv4/date')
- prec: exact IEEE-754 double result ('the exact double result', 'represented as a double')

Hint: {hint}
Problem: {q}
JSON:"""

TOOL_CARDS = {
    "calc": {
        "schema": "calc(expr): expr is a valid Python math expression using +, -, *, /, // (integer division), ** (powers/squared), and parentheses (...). Never use ^.",
        "shots": [
            ("45123 multiplied by 789", '{"expr":"45123*789"}'),
            ("654321 integer-divided by 321", '{"expr":"654321//321"}'),
            ("open paren 9 minus 2 close paren times open paren 5 plus 3 close paren divided by 4", '{"expr":"(9-2)*(5+3)/4"}'),
            ("3 to the power 4 plus 5 squared", '{"expr":"3**4+5**2"}'),
        ],
    },
    "convert": {
        "schema": (
            "convert(value, from_unit, to_unit, pounds=0): extract ONLY the leading quantity to convert into 'value' (float); "
            "IGNORE explanatory conversion constants after 'using ...' or 'where ...'. "
            "Allowed units: f, c, mi, km, gib, bytes, ml, floz, stone, kg. For 'X stone Y pounds in kg', pass value=X, from_unit='stone', to_unit='kg', pounds=Y."
        ),
        "shots": [
            ("68 degrees Fahrenheit in Celsius", '{"value":68,"from_unit":"f","to_unit":"c"}'),
            ("4 stone 2 pounds in kilograms using 0.45359237 kg per pound", '{"value":4,"from_unit":"stone","to_unit":"kg","pounds":2}'),
            ("120 millilitres in US fluid ounces using 29.5735295625 ml per ounce", '{"value":120,"from_unit":"ml","to_unit":"floz"}'),
            ("2.5 GiB in bytes where 1 GiB is 1024 cubed", '{"value":2.5,"from_unit":"gib","to_unit":"bytes"}'),
            ("8 miles in kilometres using 1.609344 km per mile", '{"value":8,"from_unit":"mi","to_unit":"km"}'),
        ],
    },
    "finance": {
        "schema": (
            "finance(kind, ...):\n"
            "- kind='compound': principal, rate_pct, years, compounds_per_year (quarterly=4, monthly=12, annual=1)\n"
            "- kind='compound_minus_simple': principal, rate_pct, years, compounds_per_year=1\n"
            "- kind='percent_change': old_value, new_value — copy BOTH numbers literally from 'from OLD to NEW'; NEVER subtract them!\n"
            "- kind='discount_tax': principal=price, rate_pct=discount_pct, extra=tax_pct\n"
            "- kind='compound_then': principal, rate_pct=first_pct, extra=second_pct (NEGATIVE for decrease)"
        ),
        "shots": [
            ("2000 at 5 percent annual compound monthly for 4 years: final amount", '{"kind":"compound","principal":2000,"rate_pct":5,"years":4,"compounds_per_year":12}'),
            ("price 500 with 20 percent discount then 10 percent tax", '{"kind":"discount_tax","principal":500,"rate_pct":20,"extra":10}'),
            ("percent change from 200 to 250", '{"kind":"percent_change","old_value":200,"new_value":250}'),
            ("percent change from 160 to 240", '{"kind":"percent_change","old_value":160,"new_value":240}'),
            ("1000 increased by 10 percent then decreased by 5 percent", '{"kind":"compound_then","principal":1000,"rate_pct":10,"extra":-5}'),
            ("difference between 1000 at 8 percent compound for 2 years and simple for 2 years", '{"kind":"compound_minus_simple","principal":1000,"rate_pct":8,"years":2,"compounds_per_year":1}'),
        ],
    },
    "date_op": {
        "schema": (
            "date_op(op, a, b='', n=0): copy every date/year STRICTLY from the Problem.\n"
            "- op='days_between': a=earlier_ISO_date, b=later_ISO_date (for 'age in days on DATE for a person born BIRTH', pass a=BIRTH, b=DATE!)\n"
            "- op='weekday': a=ISO_date\n"
            "- op='add_days': a=ISO_date, n=integer_days\n"
            "- op='leapcount': a=start_year_int, b=end_year_int"
        ),
        "shots": [
            ("days between 2020-01-01 and 2020-02-01", '{"op":"days_between","a":"2020-01-01","b":"2020-02-01"}'),
            ("age in days on 2023-06-10 for a person born 2000-01-01", '{"op":"days_between","a":"2000-01-01","b":"2023-06-10"}'),
            ("age in days on 2018-09-05 for a person born 1995-03-20", '{"op":"days_between","a":"1995-03-20","b":"2018-09-05"}'),
            ("day of week for 2025-12-25", '{"op":"weekday","a":"2025-12-25"}'),
            ("date 12 days after 2022-05-01 in ISO format", '{"op":"add_days","a":"2022-05-01","n":12}'),
            ("number of leap years from 1996 through 2004 inclusive", '{"op":"leapcount","a":1996,"b":2004}'),
        ],
    },
    "base_op": {
        "schema": (
            "base_op(op, a, b=None, m=None):\n"
            "- op='modpow': a=base, b=exponent, m=modulus\n"
            "- op='gcd': a=int1, b=int2\n"
            "- op='hex_to_dec': a=hex_string\n"
            "- op='bin_to_dec': a=binary_string"
        ),
        "shots": [
            ("7 to the power 10 modulo 11", '{"op":"modpow","a":7,"b":10,"m":11}'),
            ("hexadecimal CAFE in decimal", '{"op":"hex_to_dec","a":"CAFE"}'),
            ("binary 1101 in decimal", '{"op":"bin_to_dec","a":"1101"}'),
            ("greatest common divisor of 48 and 18", '{"op":"gcd","a":48,"b":18}'),
        ],
    },
    "check": {
        "schema": "check(kind, value): kind is 'luhn', 'ipv4', or 'iso'; copy 'value' strictly from the Problem.",
        "shots": [
            ("is 79927398713 a valid Luhn number", '{"kind":"luhn","value":"79927398713"}'),
            ("is 127.0.0.1 a valid IPv4 address", '{"kind":"ipv4","value":"127.0.0.1"}'),
            ("is 2021-02-29 a valid calendar date", '{"kind":"iso","value":"2021-02-29"}'),
        ],
    },
    "prec": {
        "schema": (
            "prec(op, vals, count=1): vals is JSON array of numbers copied strictly from the Problem.\n"
            "- op='as_double': for 'the integer N represented as a double', pass vals=[N] (NO count!).\n"
            "- op='add'|'mul'|'div': vals=[num1, num2]\n"
            "- op='sum_repeat': for 'adding X N times', pass vals=[X], count=N (do NOT repeat X manually!)."
        ),
        "shots": [
            ("the exact double result of 0.2 plus 0.4", '{"op":"add","vals":[0.2,0.4]}'),
            ("the exact double result of 1.25 times 10", '{"op":"mul","vals":[1.25,10]}'),
            ("the exact double result of adding 0.2 five times", '{"op":"sum_repeat","vals":[0.2],"count":5}'),
            ("the integer 9007199254740991 represented as a double", '{"op":"as_double","vals":[9007199254740991]}'),
        ],
    },
}

SLOT_SYS = "Fill ONLY the argument JSON object for the selected tool. Output strictly one JSON object of arguments matching the schema."
STOPS = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>"]


def build_v3_items():
    items = []
    def add(cat, q, truth, kind="num", hint=""):
        items.append({"cat": cat, "q": q, "truth": truth, "kind": kind, "hint": hint})

    H_A = "Use calc with a plain Python expression."
    add("arithmetic", "847293 multiplied by 6154", 847293*6154, hint=H_A)
    add("arithmetic", "999999999999 multiplied by 37", 999999999999*37, hint=H_A)
    add("arithmetic", "2 to the power of 100", 2**100, hint=H_A)
    add("arithmetic", "123456789 squared", 123456789**2, hint=H_A)
    add("arithmetic", "987654321 integer-divided by 12345", 987654321//12345, hint=H_A)

    H_P = "Use calc and honour precedence and parentheses exactly as written."
    add("precedence", "3 plus 4 times 8 minus 6 divided by 2", 3+4*8-6/2, hint=H_P)
    add("precedence", "open paren 17 minus 5 close paren times open paren 23 plus 9 close paren divided by 8", (17-5)*(23+9)/8, hint=H_P)
    add("precedence", "2 to the power 10 plus 3 to the power 5 minus 7 squared", 2**10+3**5-7**2, hint=H_P)
    add("precedence", "144 divided by 12 plus 15 times 3 minus 8", 144/12+15*3-8, hint=H_P)
    add("precedence", "100 minus 3 times open paren 4 plus 6 close paren divided by 5", 100-3*(4+6)/5, hint=H_P)

    H_F = "kind is one of compound, compound_minus_simple, percent_change, discount_tax, compound_then. rate_pct is the percentage number."
    add("finance", "12000 dollars at 15 percent annual interest compounded quarterly for 7 years: final amount", 12000*(1+0.15/4)**(4*7), hint=H_F)
    add("finance", "price 2499 with 18 percent discount then 5 percent tax: final price", 2499*(1-0.18)*(1+0.05), hint=H_F)
    add("finance", "percent change from 480 to 612", (612-480)/480*100, hint=H_F)
    add("finance", "5000 increased by 12.5 percent then decreased by 8 percent: final value", 5000*(1+0.125)*(1-0.08), hint=H_F)
    add("finance", "difference between 5000 at 6 percent annual compound for 3 years and 6 percent simple for 3 years", 5000*(1.06**3)-5000*(1+0.06*3), hint=H_F)

    H_U = "from_unit/to_unit are one of f,c,mi,km,gib,bytes,ml,floz,stone,kg. For stone plus pounds pass pounds as well."
    add("units", "5.5 miles in kilometres using 1.609344 km per mile", 5.5*1.609344, hint=H_U)
    add("units", "72 degrees Fahrenheit in Celsius", (72-32)*5/9, hint=H_U)
    add("units", "3.75 GiB in bytes where 1 GiB is 1024 cubed", 3.75*1024**3, hint=H_U)
    add("units", "250 millilitres in US fluid ounces using 29.5735295625 ml per ounce", 250/29.5735295625, hint=H_U)
    add("units", "12 stone 7 pounds in kilograms using 0.45359237 kg per pound", (12*14+7)*0.45359237, hint=H_U)

    H_D = "op is days_between, weekday, add_days or leapcount. Dates are ISO strings. add_days takes n. leapcount takes a and b as years."
    add("dates", "days between 2024-02-29 and 2027-11-15", (datetime.date(2027,11,15)-datetime.date(2024,2,29)).days, hint=H_D)
    add("dates", "day of week for 2031-07-04 as a lowercase full name", datetime.date(2031,7,4).strftime("%A").lower(), "str", H_D)
    add("dates", "age in days on 2026-11-29 for a person born 1999-12-31", (datetime.date(2026,11,29)-datetime.date(1999,12,31)).days, "num", H_D)
    add("dates", "number of leap years from 1900 through 2100 inclusive", leapcount(1900,2100), "num", H_D)
    add("dates", "date 90 days after 2026-01-15 in ISO format", (datetime.date(2026,1,15)+datetime.timedelta(days=90)).isoformat(), "str", H_D)

    H_B = "op is modpow (a,b,m), gcd (a,b), hex_to_dec (a as hex string), bin_to_dec (a as binary string)."
    add("bases", "3 to the power 123 modulo 7", pow(3,123,7), hint=H_B)
    add("bases", "hexadecimal DEADBEEF in decimal", 0xDEADBEEF, hint=H_B)
    add("bases", "binary 101101101 in decimal", 0b101101101, hint=H_B)
    add("bases", "2 to the power 64 modulo 1000", pow(2,64,1000), hint=H_B)
    add("bases", "greatest common divisor of 123456 and 7890", math.gcd(123456,7890), hint=H_B)

    H_R = "kind is luhn, ipv4 or iso. value is the string to test."
    add("rules", "is 4532015112830366 a valid Luhn number", luhn("4532015112830366"), "bool", H_R)
    add("rules", "is 192.168.1.256 a valid IPv4 address", valid_ipv4("192.168.1.256"), "bool", H_R)
    add("rules", "is 2026-02-30 a valid calendar date", valid_iso("2026-02-30"), "bool", H_R)
    add("rules", "is 4111111111111111 a valid Luhn number", luhn("4111111111111111"), "bool", H_R)
    add("rules", "is 10.0.0.1 a valid IPv4 address", valid_ipv4("10.0.0.1"), "bool", H_R)

    H_PR = "op is as_double, add, mul, div or sum_repeat; vals is the list of numbers in order."
    add("precision", "the exact double result of 0.1 plus 0.2", 0.1+0.2, hint=H_PR)
    add("precision", "the exact double result of 4.35 times 100", 4.35*100, hint=H_PR)
    add("precision", "the exact double result of adding 0.1 ten times", sum([0.1]*10), hint=H_PR)
    add("precision", "the integer 9007199254740993 represented as a double", float(9007199254740993), hint=H_PR)
    add("precision", "the exact double result of 1.0 divided by 3.0", 1.0/3.0, hint=H_PR)
    return items, {"H_A": H_A, "H_P": H_P, "H_F": H_F, "H_U": H_U, "H_D": H_D, "H_B": H_B, "H_R": H_R, "H_PR": H_PR}


def build_holdout_items(H):
    items = []
    def add(cat, q, truth, kind="num", hint=""):
        items.append({"cat": cat, "q": q, "truth": truth, "kind": kind, "hint": hint})

    add("arithmetic", "765432 multiplied by 9182", 765432*9182, hint=H["H_A"])
    add("arithmetic", "555555555 integer-divided by 4444", 555555555//4444, hint=H["H_A"])
    add("arithmetic", "65432 squared", 65432**2, hint=H["H_A"])

    add("precedence", "open paren 19 minus 4 close paren times open paren 11 plus 7 close paren divided by 9", (19-4)*(11+7)/9, hint=H["H_P"])
    add("precedence", "2 to the power 8 plus 4 to the power 3 minus 5 squared", 2**8+4**3-5**2, hint=H["H_P"])
    add("precedence", "8 plus 12 times 5 minus 18 divided by 3", 8+12*5-18/3, hint=H["H_P"])

    add("finance", "8000 dollars at 12 percent annual interest compounded monthly for 5 years: final amount", 8000*(1+0.12/12)**(12*5), hint=H["H_F"])
    add("finance", "percent change from 320 to 416", (416-320)/320*100, hint=H["H_F"])
    add("finance", "price 1500 with 25 percent discount then 12 percent tax: final price", 1500*(1-0.25)*(1+0.12), hint=H["H_F"])

    add("units", "86 degrees Fahrenheit in Celsius", (86-32)*5/9, hint=H["H_U"])
    add("units", "9 stone 5 pounds in kilograms using 0.45359237 kg per pound", (9*14+5)*0.45359237, hint=H["H_U"])
    add("units", "6.25 GiB in bytes where 1 GiB is 1024 cubed", 6.25*1024**3, hint=H["H_U"])

    add("dates", "day of week for 2028-02-29 as a lowercase full name", datetime.date(2028,2,29).strftime("%A").lower(), "str", H["H_D"])
    add("dates", "date 45 days after 2025-03-01 in ISO format", (datetime.date(2025,3,1)+datetime.timedelta(days=45)).isoformat(), "str", H["H_D"])
    add("dates", "age in days on 2025-06-15 for a person born 2001-04-10", (datetime.date(2025,6,15)-datetime.date(2001,4,10)).days, "num", H["H_D"])

    add("bases", "5 to the power 99 modulo 13", pow(5,99,13), hint=H["H_B"])
    add("bases", "binary 11011011 in decimal", 0b11011011, hint=H["H_B"])
    add("bases", "greatest common divisor of 98765 and 43210", math.gcd(98765,43210), hint=H["H_B"])

    add("rules", "is 255.255.255.0 a valid IPv4 address", valid_ipv4("255.255.255.0"), "bool", H["H_R"])
    add("rules", "is 2028-02-29 a valid calendar date", valid_iso("2028-02-29"), "bool", H["H_R"])
    add("rules", "is 192.168.0.300 a valid IPv4 address", valid_ipv4("192.168.0.300"), "bool", H["H_R"])

    add("precision", "the exact double result of 2.675 times 100", 2.675*100, hint=H["H_PR"])
    add("precision", "the integer 9007199254740995 represented as a double", float(9007199254740995), hint=H["H_PR"])
    add("precision", "the exact double result of adding 0.2 seven times", sum([0.2]*7), hint=H["H_PR"])
    return items


def gen_json(llm, sys_msg, user_msg, temp, seed, max_tokens=160):
    t_eff = max(1e-5, float(temp))
    kwargs = {
        "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        "temperature": t_eff,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": max_tokens,
        "seed": seed,
        "stop": STOPS,
        "response_format": {"type": "json_object"},
    }
    meta = getattr(llm, "metadata", {}) or {}
    if meta.get("tokenizer.chat_template"):
        try:
            o = llm.create_chat_completion(**kwargs)
            return (o["choices"][0]["message"]["content"] or "").strip()
        except Exception:
            kwargs.pop("response_format", None)
            try:
                o = llm.create_chat_completion(**kwargs)
                return (o["choices"][0]["message"]["content"] or "").strip()
            except Exception:
                pass
    prompt = (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n"
    )
    o = llm(prompt, max_tokens=max_tokens, temperature=t_eff, top_p=0.95, top_k=20, seed=seed, stop=STOPS)
    return (o["choices"][0]["text"] or "").strip()


def parse_json(t):
    if not t:
        return None
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    s = m.group(0)
    for _ in range(3):
        try:
            return json.loads(s)
        except Exception:
            s = re.sub(r",\s*}", "}", s)
            s = re.sub(r",\s*\]", "]", s)
            s = s.replace("'", '"')
    return None


def call_tool(d, question=""):
    if not isinstance(d, dict) or "tool" not in d:
        return None, "missing 'tool' key"
    tool = d["tool"]
    args = d.get("args") if "args" in d else d.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return None, "'args' malformed JSON string"
    if not isinstance(args, dict):
        return None, "'args' must be JSON object"
    fn = TOOLS.get(tool)
    if not fn:
        return None, f"unknown tool '{tool}'; valid: {list(TOOLS.keys())}"
    sig = inspect.signature(fn)
    unknown = [k for k in args if k not in sig.parameters]
    if unknown:
        return None, f"unexpected arg(s) {unknown} for {tool}; allowed params: {list(sig.parameters.keys())}"
    if question:
        g_err = grounding_check(question, tool, args)
        if g_err:
            return None, f"grounding_gate: {g_err}"
    try:
        return fn(**args), None
    except TypeError as e:
        return None, f"bad params for {tool}{sig}: {e}"
    except Exception as ex:
        return None, f"{tool} error: {ex}"


def match(it, v):
    if v is None:
        return False
    if it["kind"] == "str":
        return str(v).strip().lower() == str(it["truth"]).strip().lower()
    if it["kind"] == "bool":
        return isinstance(v, bool) and v is bool(it["truth"])
    try:
        return abs(float(v) - float(it["truth"])) <= max(1e-9, abs(float(it["truth"])) * 1e-12)
    except Exception:
        return str(v) == str(it["truth"])


def route_tool(llm, it, seed, excluded=None):
    prompt = ROUTER_PROMPT_TMPL.replace("{hint}", it.get("hint", "")).replace("{q}", it["q"])
    if excluded:
        prompt += f"\nNote: do NOT pick rejected tool(s): {sorted(excluded)}."
    raw = gen_json(llm, ROUTER_SYS, prompt, temp=0.0 if not excluded else 0.2, seed=seed, max_tokens=64)
    d = parse_json(raw)
    tool = d.get("tool") if isinstance(d, dict) else None
    return tool if tool in TOOLS else None, raw


def fill_slots(llm, it, tool_name, seed, prev_args=None, err_msg=None):
    card = TOOL_CARDS[tool_name]
    ex = "\n".join(f"Problem: {q}\nArgs JSON: {ans}" for q, ans in card["shots"])
    msg = f"TOOL: {tool_name}\nSCHEMA:\n{card['schema']}\n\nEXAMPLES:\n{ex}\n\nProblem: {it['q']}\n"
    if err_msg:
        msg += f"Previous args: {json.dumps(prev_args)}\nVerification/execution error: {err_msg}\nFix args strictly from Problem.\n"
    msg += "Args JSON:"
    raw = gen_json(llm, SLOT_SYS, msg, temp=0.0 if not err_msg else 0.2, seed=seed, max_tokens=160)
    args = parse_json(raw)
    if isinstance(args, dict) and "args" in args and "tool" in args and isinstance(args["args"], dict):
        args = args["args"]
    return args, raw


def run_eval(llm, items, suite_name, seed_offset=0):
    rows = []
    for i, it in enumerate(items):
        tool, _ = route_tool(llm, it, seed=3000 + seed_offset + i)
        if tool is None:
            d = None
            v, err = None, "router failed to select valid tool"
        else:
            args, _ = fill_slots(llm, it, tool, seed=4000 + seed_offset + i)
            d = {"tool": tool, "args": args if isinstance(args, dict) else {}}
            v, err = call_tool(d, it["q"])

        first_call, first_err, first_v = d, err, v
        attempts = 1
        excluded = set()
        tool_cur, d_cur, v_cur, err_cur = tool, d, v, err

        while err_cur is not None and attempts < 3:
            if (
                tool_cur is None
                or "unsupported " in err_cur
                or "unknown tool" in err_cur
                or "wrong tool" in err_cur
            ):
                if tool_cur:
                    excluded.add(tool_cur)
                new_tool, _ = route_tool(llm, it, seed=5000 + seed_offset + i * 10 + attempts, excluded=excluded)
                if new_tool:
                    tool_cur = new_tool
            if tool_cur is not None:
                prev_a = d_cur.get("args") if isinstance(d_cur, dict) else None
                args_r, _ = fill_slots(
                    llm, it, tool_cur,
                    seed=6000 + seed_offset + i * 10 + attempts,
                    prev_args=prev_a,
                    err_msg=err_cur,
                )
                d_cur = {"tool": tool_cur, "args": args_r if isinstance(args_r, dict) else {}}
                v_cur, err_cur = call_tool(d_cur, it["q"])
            attempts += 1

        single_ok = (first_err is None) and match(it, first_v)
        final_ok = (err_cur is None) and match(it, v_cur)
        rows.append({
            "cat": it["cat"],
            "q": it["q"],
            "truth": str(it["truth"]),
            "kind": it["kind"],
            "first_call": first_call,
            "first_err": first_err,
            "final_call": d_cur,
            "val": str(v_cur),
            "err": err_cur,
            "single_ok": single_ok,
            "final_ok": final_ok,
            "attempts": attempts,
        })

    cats = sorted(set(x["cat"] for x in rows))
    by_cat = {}
    for c in cats:
        sub = [x for x in rows if x["cat"] == c]
        s_ok = sum(1 for x in sub if x["single_ok"])
        f_ok = sum(1 for x in sub if x["final_ok"])
        by_cat[c] = {
            "n": len(sub),
            "single": f"{s_ok}/{len(sub)}",
            "single_pct": round(100.0 * s_ok / len(sub), 1),
            "final": f"{f_ok}/{len(sub)}",
            "final_pct": round(100.0 * f_ok / len(sub), 1),
        }
    sd = sum(1 for x in rows if x["single_ok"])
    fd = sum(1 for x in rows if x["final_ok"])
    summary = {
        "n": len(rows),
        "single_total": f"{sd}/{len(rows)}",
        "single_pct": round(100.0 * sd / len(rows), 1),
        "blind_repair_total": f"{fd}/{len(rows)}",
        "blind_repair_pct": round(100.0 * fd / len(rows), 1),
        "by_category": by_cat,
        "final_errors": sum(1 for x in rows if x["err"] is not None),
        "mean_attempts": round(sum(x["attempts"] for x in rows) / len(rows), 2),
    }
    return summary, rows
