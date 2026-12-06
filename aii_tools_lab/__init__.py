"""aii_tools_lab — Two-stage tool routing, isolated single-tool slot cards, and span grounding."""

from .grounding import grounding_check
from .harness import (
    ROUTER_PROMPT_TMPL,
    ROUTER_SYS,
    SLOT_SYS,
    TOOL_CARDS,
    build_holdout_items,
    build_v3_items,
    call_tool,
    match,
    parse_json,
    run_eval,
)
from .tools import TOOLS, base_op, calc, check, convert, date_op, finance, prec

__all__ = [
    "TOOLS",
    "base_op",
    "calc",
    "check",
    "convert",
    "date_op",
    "finance",
    "prec",
    "grounding_check",
    "ROUTER_SYS",
    "ROUTER_PROMPT_TMPL",
    "SLOT_SYS",
    "TOOL_CARDS",
    "build_v3_items",
    "build_holdout_items",
    "call_tool",
    "match",
    "parse_json",
    "run_eval",
]
__version__ = "1.0.0"
