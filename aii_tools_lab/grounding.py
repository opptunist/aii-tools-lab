"""Zero-oracle source-span grounding gate for Pillar-2 tool calls."""

import ast
import re

_ISO_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?![A-Za-z0-9_.])")


def grounding_check(question, tool, args):
    """Verify tool choice and arguments against spans present in `question`."""
    q_low = (question or "").lower()
    q_dates = _ISO_RE.findall(question or "")
    q_num_strs = _NUM_RE.findall(question or "")
    q_nums = {float(x) for x in q_num_strs}

    if tool == "date_op":
        op = str(args.get("op", ""))
        if op in ("days_between", "weekday", "add_days"):
            if not q_dates:
                return f"wrong tool 'date_op' ({op}): problem has no ISO YYYY-MM-DD dates; re-route tool"
            for key in ("a",) + (("b",) if op == "days_between" else ()):
                val = str(args.get(key, "")).strip()
                if val and val not in q_dates:
                    return f"ungrounded date '{val}' for '{key}'; allowed dates in problem: {q_dates}"
    elif tool == "check":
        if "valid" not in q_low:
            return "wrong tool 'check': problem does not ask a validity ('is ... valid') question; re-route tool"
        val = str(args.get("value", "")).strip()
        if val and val not in (question or ""):
            return f"ungrounded value '{val}' not present in problem text"
    elif tool == "convert":
        try:
            v = float(args.get("value"))
        except Exception:
            return None
        if q_nums and v not in q_nums:
            return f"ungrounded convert value {v}; pick quantity directly from numbers in problem"
    elif tool == "finance":
        kind = str(args.get("kind", ""))
        if not any(w in q_low for w in ("percent", "%", "interest", "discount", "tax", "compound", "simple", "price")):
            return "wrong tool 'finance': problem is not a financial or percentage question; re-route tool"
        if kind == "percent_change":
            for k in ("old_value", "new_value", "principal", "extra"):
                if k in args and args[k] is not None:
                    try:
                        fv = float(args[k])
                    except Exception:
                        continue
                    if q_nums and fv not in q_nums:
                        return f"ungrounded '{k}={fv}' not in problem numbers {sorted(q_nums)}; pass original numbers"
        else:
            for k in ("principal", "rate_pct", "years", "extra"):
                if k in args and args[k] is not None:
                    try:
                        fv = abs(float(args[k]))
                    except Exception:
                        continue
                    if fv != 0 and q_nums and fv not in q_nums:
                        return f"ungrounded '{k}={args[k]}' not in problem numbers {sorted(q_nums)}"
    elif tool == "base_op":
        op = str(args.get("op", ""))
        if op == "modpow":
            if "mod" not in q_low:
                return "wrong tool 'base_op' (modpow): problem has no modulo; use calc for plain powers"
            for k in ("a", "b", "m"):
                if k in args and args[k] is not None:
                    try:
                        fv = float(args[k])
                    except Exception:
                        continue
                    if q_nums and fv not in q_nums:
                        return f"ungrounded '{k}={fv}' not in problem numbers"
        elif op in ("hex_to_dec", "bin_to_dec"):
            val = str(args.get("a", "")).strip()
            if val and val.lower() not in q_low:
                return f"wrong tool or ungrounded '{val}' not found in problem text"
    elif tool == "prec":
        vals = args.get("vals")
        if isinstance(vals, list):
            for v in vals:
                try:
                    fv = float(v)
                except Exception:
                    continue
                if q_nums and fv not in q_nums:
                    return f"ungrounded prec value {v} not in problem numbers {q_num_strs}"
        if args.get("count") is not None:
            try:
                cnt = int(args["count"])
            except Exception:
                return "prec count must be integer"
            if cnt < 1 or cnt > 1000:
                return f"ungrounded prec count={cnt}; use op='as_double' without count"
    elif tool == "calc":
        expr = str(args.get("expr", "")).strip()
        if re.search(r"[A-Za-z_]", expr):
            return f"wrong tool 'calc': expr '{expr}' contains non-math words; re-route tool"
        try:
            ast.parse(expr.replace("^", "**"), mode="eval")
        except Exception as exc:
            return f"wrong tool 'calc': invalid arithmetic expr '{expr}' ({exc}); re-route tool"
    return None
