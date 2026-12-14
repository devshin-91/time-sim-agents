"""Constrained program-of-thought (POT) and compact-slot decoding for vLLM.

This module is self-contained (standard library only) so it can be copied into
``time-sim-agents/src/`` next to ``neurosym_agents.py`` and ``entropy_probe.py``.

It provides four things:

1. ``POT_PYTHON_LARK`` / ``POT_PYTHON_GBNF``: a Python-subset grammar that keeps
   the language closed over safe numerical code while making ``import``, ``def``,
   ``lambda``, ``print``, ``math.*``, dunder access and non-``append`` attribute
   access underivable.  Both strings are generated from one grammar IR, so the
   llguidance (Lark) and xgrammar (GBNF) views describe the same language.
2. ``S1B_COMPACT_SLOT_REGEX`` / ``S1B_COMPACT_SLOT_LARK`` and ``parse_compact_slot``:
   the six-line compact Bayesian slot format, with a free-form OBS_SUMMARY and
   machine-checked numeric slots.
3. ``masked_decision_metrics`` / ``summarize_mask_diagnostics``: mask-aware
   extensions of ``entropy_probe.py``'s ``c_int``, ``H_dec``, ``ECE_int`` and
   ``AUROC_int`` that expose how much probability mass a grammar mask removed at
   the DECISION token.
4. ``ConstrainedPOTRunner``: a two-stage (free thought -> constrained emission),
   draft-conditioned (DCCD) or constrained-only runner with a bounded repair
   loop, authoritative sandbox RESULT, and ``u_exec`` timing records.

The grammar is a *token/construct* constraint, not a proof of Python semantics:
the sandbox AST policy, the scalar contract and the repair loop remain part of
the guarantee.  See REPORT.md for the measured limits.
"""

from __future__ import annotations

import ast
import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Protocol, Sequence

__all__ = [
    "POT_PYTHON_LARK",
    "POT_PYTHON_GBNF",
    "POT_PYTHON_EBNF",
    "S1B_COMPACT_SLOT_REGEX",
    "S1B_COMPACT_SLOT_REGEX_VLLM",
    "S1B_COMPACT_SLOT_LARK",
    "CompactSlot",
    "SlotParseError",
    "parse_compact_slot",
    "validate_compact_slot",
    "PotViolation",
    "PotPolicyError",
    "PotScalarError",
    "audit_pot_code",
    "validate_result",
    "FailureKind",
    "classify_failure",
    "build_repair_prompt",
    "TokenLogprob",
    "masked_decision_metrics",
    "summarize_mask_diagnostics",
    "MaskDiagnosisThresholds",
    "diagnose_mask_distortion",
    "projection_metrics",
    "ExecTiming",
    "UExecGates",
    "evaluate_u_exec_gates",
    "ConstrainedDecodingSpec",
    "build_extra_body",
    "ConstrainedPOTConfig",
    "ConstrainedPOTRunner",
    "POTRunResult",
    "extract_pot_code",
]


# ======================================================================================
# 1. Grammar IR: one definition, rendered to Lark (llguidance) and GBNF (xgrammar)
# ======================================================================================


@dataclass(frozen=True)
class Ref:
    name: str
    tight_right: bool = False


@dataclass(frozen=True)
class Lit:
    text: str
    tight_right: bool = False


@dataclass(frozen=True)
class Chars:
    chars: str


@dataclass(frozen=True)
class NegChars:
    chars: str


@dataclass(frozen=True)
class Raw:
    """Concatenate items with no whitespace glue (a lexical token)."""

    items: tuple[Any, ...]


@dataclass(frozen=True)
class Seq:
    """Concatenate items with dialect-appropriate optional whitespace glue."""

    items: tuple[Any, ...]


@dataclass(frozen=True)
class Alt:
    items: tuple[Any, ...]


@dataclass(frozen=True)
class Opt:
    item: Any


@dataclass(frozen=True)
class Star:
    item: Any


@dataclass(frozen=True)
class Plus:
    item: Any


@dataclass(frozen=True)
class Rule:
    name: str
    expr: Any


def _lit(s: str) -> Lit:
    return Lit(s)


def _kw(s: str) -> Lit:
    return Lit(s)


def _ref(s: str, tight: bool = False) -> Ref:
    return Ref(s, tight_right=tight)


def _alt(*xs: Any) -> Alt:
    return Alt(tuple(xs))


def _seq(*xs: Any) -> Seq:
    return Seq(tuple(xs))


def _raw(*xs: Any) -> Raw:
    return Raw(tuple(xs))


def _opt(x: Any) -> Opt:
    return Opt(x)


def _star(x: Any) -> Star:
    return Star(x)


def _plus(x: Any) -> Plus:
    return Plus(x)


_IDENT_START = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_IDENT_CONT = _IDENT_START | set("0123456789_")
_NO_GLUE_AFTER = {"nl", "ws", "comment"}


def _can_start_ident(e: Any, defs: Mapping[str, Any] | None = None, _seen: frozenset[str] = frozenset()) -> bool:
    if isinstance(e, Lit):
        return bool(e.text) and (e.text[0].isalnum() or e.text[0] == "_")
    if isinstance(e, Chars):
        return any(c.isalnum() or c == "_" for c in e.chars)
    if isinstance(e, NegChars):
        return True
    if isinstance(e, Ref):
        if e.name in _NO_GLUE_AFTER:
            return False
        if defs and e.name in defs and e.name not in _seen:
            return _can_start_ident(defs[e.name], defs, _seen | {e.name})
        return True
    if isinstance(e, Raw):
        return _can_start_ident(e.items[0], defs, _seen) if e.items else False
    if isinstance(e, Seq):
        return _can_start_ident(e.items[0], defs, _seen) if e.items else False
    if isinstance(e, Alt):
        return any(_can_start_ident(x, defs, _seen) for x in e.items)
    if isinstance(e, (Opt, Star, Plus)):
        return _can_start_ident(e.item, defs, _seen)
    return False


def _can_end_ident(e: Any, defs: Mapping[str, Any] | None = None, _seen: frozenset[str] = frozenset()) -> bool:
    if isinstance(e, Lit):
        return bool(e.text) and (e.text[-1].isalnum() or e.text[-1] == "_")
    if isinstance(e, Chars):
        return any(c.isalnum() or c == "_" for c in e.chars)
    if isinstance(e, NegChars):
        return True
    if isinstance(e, Ref):
        if e.name in _NO_GLUE_AFTER:
            return False
        if defs and e.name in defs and e.name not in _seen:
            return _can_end_ident(defs[e.name], defs, _seen | {e.name})
        return True
    if isinstance(e, Raw):
        return _can_end_ident(e.items[-1], defs, _seen) if e.items else False
    if isinstance(e, Seq):
        return _can_end_ident(e.items[-1], defs, _seen) if e.items else False
    if isinstance(e, Alt):
        return any(_can_end_ident(x, defs, _seen) for x in e.items)
    if isinstance(e, (Opt, Star, Plus)):
        return _can_end_ident(e.item, defs, _seen)
    return False


def _tight_right(e: Any) -> bool:
    if isinstance(e, (Ref, Lit)):
        return e.tight_right
    return False


def _class_body(chars: str) -> str:
    out: list[str] = []
    for ch in sorted(set(chars)):
        if ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif ch in "\\]^":
            out.append("\\" + ch)
        elif ch == "-":
            out.append("\\-")
        else:
            out.append(ch)
    return "".join(out)


def _render(e: Any, dialect: str, defs: Mapping[str, Any], top: bool = False) -> str:
    if isinstance(e, Ref):
        return e.name
    if isinstance(e, Lit):
        return json.dumps(e.text, ensure_ascii=False)
    if isinstance(e, Chars):
        body = _class_body(e.chars)
        return f"[{body}]" if dialect == "gbnf" else f"/[{body}]/"
    if isinstance(e, NegChars):
        body = _class_body(e.chars)
        return f"[^{body}]" if dialect == "gbnf" else f"/[^{body}]/"
    if isinstance(e, Raw):
        return " ".join(_render(x, dialect, defs) for x in e.items)
    if isinstance(e, Seq):
        parts: list[str] = []
        items = e.items
        for i, item in enumerate(items):
            parts.append(_render(item, dialect, defs))
            if i + 1 < len(items) and not _tight_right(item):
                required = _can_end_ident(item, defs) and _can_start_ident(items[i + 1], defs)
                if dialect == "gbnf":
                    parts.append("_ws1" if required else "_ws")
                else:
                    parts.append("ws" if required else "ws?")
        return " ".join(parts)
    if isinstance(e, Alt):
        if len(e.items) == 1:
            return _render(e.items[0], dialect, defs)
        body = " | ".join(_render(x, dialect, defs) for x in e.items)
        return body if top else f"({body})"
    if isinstance(e, Opt):
        return f"({_render(e.item, dialect, defs)})?"
    if isinstance(e, Star):
        return f"({_render(e.item, dialect, defs)})*"
    if isinstance(e, Plus):
        return f"({_render(e.item, dialect, defs)})+"
    raise TypeError(f"unknown grammar node: {type(e).__name__}")


def render_lark(rules: Sequence[Rule]) -> str:
    defs = {r.name: r.expr for r in rules}
    return "\n".join(f"{r.name}: {_render(r.expr, 'lark', defs, top=True)}" for r in rules)


def render_gbnf(rules: Sequence[Rule]) -> str:
    defs = {r.name: r.expr for r in rules}
    lines = ["root ::= start"]
    lines += [f"{r.name} ::= {_render(r.expr, 'gbnf', defs, top=True)}" for r in rules]
    lines += ["_ws ::= [ \\t]*", "_ws1 ::= [ \\t]+"]
    return "\n".join(lines)


# ======================================================================================
# 2. NAME DFA: identifiers minus a finite forbidden set (keywords, dangerous names)
# ======================================================================================

_SAFE = -1

_HARD_FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "math", "numpy", "np", "os", "sys", "json", "random", "subprocess", "socket",
        "builtins", "importlib", "pathlib", "shutil", "pickle", "ctypes",
        "print", "open", "eval", "exec", "compile", "getattr", "setattr", "delattr",
        "globals", "locals", "vars", "input", "breakpoint", "exit", "quit", "help",
        "dir", "type", "object", "super", "memoryview", "classmethod", "staticmethod",
        "property",
    }
)


def _trie(words: Iterable[str]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for word in words:
        node = root
        for ch in word:
            node = node.setdefault(ch, {})
        node["$"] = True
    return root


def _assign_ids(root: dict[str, Any]) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = []
    stack = [root]
    while stack:
        node = stack.pop()
        nodes.append(node)
        for ch, child in node.items():
            if ch != "$":
                stack.append(child)
    return nodes


def _name_dfa_rules(forbidden: Iterable[str]) -> list[Rule]:
    root = _trie(forbidden)
    nodes = _assign_ids(root)
    id_of = {id(n): i for i, n in enumerate(nodes)}
    rules: list[Rule] = []
    for idx, node in enumerate(nodes):
        alphabet = (
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
            if idx == 0
            else "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
        )
        groups: dict[int, list[str]] = {}
        for ch in alphabet:
            child = node.get(ch)
            tid = _SAFE if child is None else id_of[id(child)]
            groups.setdefault(tid, []).append(ch)
        alts = []
        for tid, chars in groups.items():
            target = _ref("nmsafe") if tid == _SAFE else _ref(f"nm{tid}")
            alts.append(_raw(Chars("".join(chars)), target))
        # Every non-root state that is not itself a forbidden word may end the
        # identifier here (e.g. "a" is a prefix of "and" but is a valid name).
        if idx != 0 and not node.get("$"):
            alts.append(_ref("nmend"))
        rules.append(Rule(f"nm{idx}", _alt(*alts)))
    rules.append(Rule("nmend", _seq()))
    rules.append(Rule("nmsafe", _opt(_ref("ident_rest"))))
    rules.append(Rule("ident_rest", _plus(Chars(_IDENT_CONT))))
    rules.append(Rule("name", _ref("nm0")))
    return rules


def _forbidden_identifiers() -> frozenset[str]:
    # ``keyword`` is imported lazily so the module stays import-safe on old runtimes.
    import keyword

    return frozenset(keyword.kwlist) | _HARD_FORBIDDEN_NAMES


# ======================================================================================
# 3. POT grammar
# ======================================================================================


def _digit() -> Chars:
    return Chars("0123456789")


def _number() -> Any:
    exp = _raw(Chars("eE"), _opt(_alt(_lit("+"), _lit("-"))), _plus(_digit()))
    int_part = _alt(_lit("0"), _raw(Chars("123456789"), _star(_digit())))
    frac = _raw(_lit("."), _star(_digit()))
    return _alt(
        _raw(int_part, _opt(frac), _opt(exp)),
        _raw(_lit("."), _plus(_digit()), _opt(exp)),
    )


def _base_rules() -> list[Rule]:
    return [
        Rule("ws", _plus(Chars(" \t"))),
        Rule("nl", _raw(_opt(_lit("\r")), _lit("\n"))),
        Rule("comment", _raw(_lit("#"), _star(NegChars("\n")))),
        Rule("string", _raw(_lit('"'), _star(NegChars('"\\\n')), _lit('"'))),
        Rule("number", _number()),
        Rule("augop", _alt(_lit("+="), _lit("-="), _lit("*="), _lit("/="), _lit("//="), _lit("%="))),
        Rule("dict_item", _seq(_ref("string"), _lit(":"), _ref("expr"))),
        # Word separators (or/and/in/if) carry their leading whitespace inside the
        # repeated item: an empty repetition must not force a space.
        Rule("comp_for", _seq(_kw("for"), _ref("target"), _kw("in"), _ref("or_expr"), _star(_seq(_ref("ws"), _kw("if"), _ref("or_expr"))))),
        Rule("genexpr", _seq(_ref("expr"), _plus(_ref("comp_for")))),
        Rule("arglist", _alt(_seq(_ref("expr"), _star(_seq(_lit(","), _ref("expr")))), _ref("genexpr"))),
        Rule("target", _seq(_ref("name"), _star(_seq(_lit(","), _ref("name"))))),
        Rule("small_stmt", _alt(_ref("assign"), _ref("augassign"), _ref("expr_stmt"), _ref("pass_stmt"))),
        Rule("pass_stmt", _lit("pass")),
        Rule("assign", _seq(_ref("target"), _lit("="), _ref("expr"))),
        Rule("augassign", _seq(_ref("name"), _ref("augop"), _ref("expr"))),
        Rule("expr_stmt", _ref("expr")),
        # expressions (conditional expression is right-associative, as in Python;
        # written as an Alt rather than an Opt to avoid a nullable recursive tail)
        Rule("expr", _alt(
            _ref("or_expr"),
            _seq(_ref("or_expr"), _kw("if"), _ref("or_expr"), _kw("else"), _ref("expr")),
        )),
        Rule("or_expr", _seq(_ref("and_expr"), _star(_seq(_ref("ws"), _kw("or"), _ref("and_expr"))))),
        Rule("and_expr", _seq(_ref("not_expr"), _star(_seq(_ref("ws"), _kw("and"), _ref("not_expr"))))),
        Rule("not_expr", _alt(_seq(_kw("not"), _ref("not_expr")), _ref("comparison"))),
        Rule("comparison", _seq(_ref("arith"), _star(_ref("cmp_tail")))),
        Rule("cmp_tail", _alt(
            _seq(_opt(_ref("ws")), _alt(_lit("<"), _lit(">"), _lit("<="), _lit(">="), _lit("=="), _lit("!=")), _ref("arith")),
            _seq(_ref("ws"), _kw("in"), _ref("arith")),
            _seq(_ref("ws"), _kw("not"), _ref("ws"), _kw("in"), _ref("arith")),
        )),
        Rule("arith", _seq(_ref("term"), _star(_seq(_alt(_lit("+"), _lit("-")), _ref("term"))))),
        Rule("term", _seq(_ref("factor"), _star(_seq(_alt(_lit("*"), _lit("/"), _lit("//"), _lit("%")), _ref("factor"))))),
        Rule("factor", _alt(_seq(_alt(_lit("+"), _lit("-")), _ref("factor")), _ref("power"))),
        Rule("power", _seq(_ref("atom"), _opt(_seq(_lit("**"), _ref("factor"))))),
        Rule("atom", _alt(
            _ref("number"),
            _ref("string"),
            _lit("True"),
            _lit("False"),
            _lit("None"),
            _seq(_ref("name"), _lit("("), _opt(_ref("arglist")), _lit(")")),
            _seq(_ref("name"), _lit("."), _lit("append"), _lit("("), _opt(_ref("arglist")), _lit(")")),
            _seq(_ref("name"), _lit("["), _ref("expr"), _lit("]"), _opt(_seq(_lit("["), _ref("expr"), _lit("]")))),
            _ref("name"),
            _seq(_lit("("), _ref("expr"), _lit(")")),
            _seq(_lit("["), _opt(_seq(_ref("expr"), _star(_seq(_lit(","), _ref("expr"))))), _lit("]")),
            _seq(_lit("["), _ref("expr"), _plus(_ref("comp_for")), _lit("]")),
            _seq(_lit("{"), _opt(_seq(_ref("dict_item"), _star(_seq(_lit(","), _ref("dict_item"))))), _lit("}")),
        )),
    ]


def _depth_rules(max_depth: int) -> list[Rule]:
    rules: list[Rule] = [Rule("start", _star(_alt(_ref("stmt0"), _ref("blank"))))]
    rules.append(Rule("blank", _raw(_opt(_ref("ws")), _opt(_ref("comment")), _ref("nl"))))
    for d in range(max_depth + 1):
        body: list[Any] = [_ref(f"simple{d}")]
        if d < max_depth:
            body += [_ref(f"if{d}"), _ref(f"for{d}"), _ref(f"while{d}")]
        body_alt = _alt(*body)
        if d == 0:
            rules.append(Rule("stmt0", body_alt))
        else:
            rules.append(Rule(f"stmt{d}", _seq(Lit("    " * d, tight_right=True), body_alt)))
        rules.append(Rule(f"simple{d}", _seq(_ref("small_stmt"), Ref("nl", tight_right=True))))
        if d < max_depth:
            block = Ref(f"block{d + 1}", tight_right=True)
            rules.append(Rule(
                f"if{d}",
                _seq(
                    _kw("if"), _ref("expr"), _lit(":"), Ref("nl", tight_right=True), block,
                    _star(_seq(_kw("elif"), _ref("expr"), _lit(":"), Ref("nl", tight_right=True), block)),
                    _opt(_seq(_kw("else"), _lit(":"), Ref("nl", tight_right=True), block)),
                ),
            ))
            rules.append(Rule(
                f"for{d}",
                _seq(_kw("for"), _ref("target"), _kw("in"), _ref("expr"), _lit(":"), Ref("nl", tight_right=True), block),
            ))
            rules.append(Rule(
                f"while{d}",
                _seq(_kw("while"), _ref("expr"), _lit(":"), Ref("nl", tight_right=True), block),
            ))
            rules.append(Rule(f"block{d + 1}", _plus(_alt(_ref(f"stmt{d + 1}"), _ref("blank")))))
    return rules


def build_pot_rules(max_depth: int = 6, forbidden_names: Iterable[str] | None = None) -> list[Rule]:
    forbidden = _forbidden_identifiers() if forbidden_names is None else frozenset(forbidden_names)
    return _depth_rules(max_depth) + _base_rules() + _name_dfa_rules(forbidden)


POT_MAX_DEPTH = 6
POT_PYTHON_LARK: str = render_lark(build_pot_rules(POT_MAX_DEPTH))
POT_PYTHON_GBNF: str = render_gbnf(build_pot_rules(POT_MAX_DEPTH))
# Name requested by the task brief; the grammar is EBNF rendered in Lark syntax.
POT_PYTHON_EBNF: str = POT_PYTHON_LARK


# ======================================================================================
# 4. S1b compact slot: free summary line + machine-checked numeric slots
# ======================================================================================

_FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"

S1B_COMPACT_SLOT_REGEX: str = (
    r"^OBS_SUMMARY: (?P<obs_summary>[^\n]{10,240})\n"
    r"POSTERIOR_MODE: z=(?P<z>" + _FLOAT + r") r=(?P<r>" + _FLOAT + r")\n"
    r"QUERY_CHECK: x_query=(?P<x_query>" + _FLOAT + r") h_at_mode=(?P<h_at_mode>" + _FLOAT + r")\n"
    r"P_GOOD: (?P<p_good>" + _FLOAT + r")\n"
    r"CONFIDENCE: (?P<confidence>" + _FLOAT + r")\n"
    r"DECISION: (?P<decision>accept|reject)$"
)

def _plain_regex(pattern: str) -> str:
    """Same language with plain groups and no ^/$ anchors (vLLM constrains the whole output)."""
    return re.sub(r"\(\?:", "(", re.sub(r"\(\?P<\w+>", "(", pattern))[1:-1]


# vLLM/xgrammar regex engines support a smaller feature set than Python's re:
# no named groups, no non-capturing groups, and often no ^/$ anchors.
S1B_COMPACT_SLOT_REGEX_VLLM: str = _plain_regex(S1B_COMPACT_SLOT_REGEX)


# Structure-only placebo: same labels and line order, unconstrained bodies.
# Used to separate the line-format tax from the numeric-slot masking effect.
S1B_LABELS_ONLY_REGEX: str = (
    r"^OBS_SUMMARY: (?P<obs_summary>[^\n]*)\n"
    r"POSTERIOR_MODE: (?P<posterior_mode>[^\n]*)\n"
    r"QUERY_CHECK: (?P<query_check>[^\n]*)\n"
    r"P_GOOD: (?P<p_good>[^\n]*)\n"
    r"CONFIDENCE: (?P<confidence>[^\n]*)\n"
    r"DECISION: (?P<decision>[^\n]*)$"
)
S1B_LABELS_ONLY_REGEX_VLLM: str = _plain_regex(S1B_LABELS_ONLY_REGEX)


def _s1b_rules() -> list[Rule]:
    return [
        Rule("start", _raw(
            _lit("OBS_SUMMARY: "), _ref("summary"), _ref("nl"),
            _lit("POSTERIOR_MODE: z="), _ref("signed_number"), _lit(" r="), _ref("signed_number"), _ref("nl"),
            _lit("QUERY_CHECK: x_query="), _ref("signed_number"), _lit(" h_at_mode="), _ref("signed_number"), _ref("nl"),
            _lit("P_GOOD: "), _ref("signed_number"), _ref("nl"),
            _lit("CONFIDENCE: "), _ref("signed_number"), _ref("nl"),
            _lit("DECISION: "), _alt(_lit("accept"), _lit("reject")),
        )),
        Rule("summary", _plus(NegChars("\n"))),
        Rule("nl", _lit("\n")),
        Rule("signed_number", _raw(_opt(_alt(_lit("+"), _lit("-"))), _number())),
    ]


S1B_COMPACT_SLOT_LARK: str = render_lark(_s1b_rules())


@dataclass(frozen=True)
class CompactSlot:
    obs_summary: str
    z: float
    r: float
    x_query: float
    h_at_mode: float
    p_good: float
    confidence: float
    decision: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "obs_summary": self.obs_summary,
            "z": self.z,
            "r": self.r,
            "x_query": self.x_query,
            "h_at_mode": self.h_at_mode,
            "p_good": self.p_good,
            "confidence": self.confidence,
            "decision": self.decision,
        }


class SlotParseError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


_SLOT_RE = re.compile(S1B_COMPACT_SLOT_REGEX)


def parse_compact_slot(text: str) -> CompactSlot:
    """Strictly parse the six-line slot format; raises SlotParseError with a field code."""
    m = _SLOT_RE.match(text.strip("\n"))
    if not m:
        raise SlotParseError("BAD_SLOT_SHAPE", "text does not match the six-line compact slot regex")
    g = m.groupdict()
    try:
        slot = CompactSlot(
            obs_summary=g["obs_summary"],
            z=float(g["z"]),
            r=float(g["r"]),
            x_query=float(g["x_query"]),
            h_at_mode=float(g["h_at_mode"]),
            p_good=float(g["p_good"]),
            confidence=float(g["confidence"]),
            decision=g["decision"],
        )
    except (TypeError, ValueError) as exc:
        raise SlotParseError("BAD_NUMBER", str(exc)) from exc
    return slot


def validate_compact_slot(slot: CompactSlot, *, tol: float = 1e-6) -> list[str]:
    """Range and consistency checks a regex/CFG cannot express.  Returns violation codes."""
    bad: list[str] = []
    if not (math.isfinite(slot.z) and -1.0 - tol <= slot.z <= 1.0 + tol):
        bad.append("Z_OUT_OF_RANGE")
    if not any(abs(slot.r - v) <= tol for v in (1.5, 3.0)):
        bad.append("R_NOT_IN_GRID")
    if not math.isfinite(slot.x_query):
        bad.append("X_QUERY_NOT_FINITE")
    if not (math.isfinite(slot.h_at_mode) and slot.h_at_mode >= -tol):
        bad.append("H_NEGATIVE")
    if not (math.isfinite(slot.p_good) and -tol <= slot.p_good <= 1.0 + tol):
        bad.append("P_GOOD_OUT_OF_RANGE")
    if not (math.isfinite(slot.confidence) and -tol <= slot.confidence <= 1.0 + tol):
        bad.append("CONFIDENCE_OUT_OF_RANGE")
    expected = "accept" if slot.p_good >= 0.5 else "reject"
    if slot.decision != expected:
        bad.append("DECISION_INCONSISTENT")
    return bad


# ======================================================================================
# 5. Sandbox policy: AST mirror of the grammar + scalar contract (defence in depth)
# ======================================================================================


@dataclass(frozen=True)
class PotLimits:
    max_source_chars: int = 8000
    max_ast_nodes: int = 2000
    max_string_chars: int = 100


@dataclass(frozen=True)
class PotViolation:
    code: str
    detail: str
    lineno: int | None = None


class PotPolicyError(ValueError):
    def __init__(self, violations: Sequence[PotViolation]) -> None:
        self.violations = list(violations)
        first = self.violations[0] if self.violations else PotViolation("POLICY", "unknown")
        super().__init__(f"{first.code}: {first.detail}")


class PotScalarError(ValueError):
    code = "BAD_SCALAR"


_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.For, ast.While, ast.If, ast.Pass,
    ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or,
    ast.Lt, ast.Gt, ast.LtE, ast.GtE, ast.Eq, ast.NotEq, ast.In, ast.NotIn,
    ast.Call, ast.Attribute, ast.keyword,
    ast.List, ast.Dict, ast.Tuple, ast.Subscript,
    ast.ListComp, ast.GeneratorExp, ast.comprehension,
)

_ALLOWED_ATTRS: frozenset[str] = frozenset({"append"})

_PROTECTED_BINDS: frozenset[str] = frozenset(
    {"OBS", "QUERY_X", "Z_GRID", "R_GRID", "h", "exp", "log", "sqrt", "pi"}
)

_RESULT_KEYS: tuple[str, ...] = ("posterior", "p_good", "decision", "confidence")


def _violation(code: str, detail: str, node: ast.AST | None = None) -> PotViolation:
    return PotViolation(code, detail, getattr(node, "lineno", None) if node is not None else None)


def _last_result_assign(tree: ast.Module) -> ast.Assign | None:
    last: ast.Assign | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "RESULT" for t in node.targets
        ):
            last = node
    return last


def audit_pot_code(source: str, limits: PotLimits | None = None) -> ast.Module:
    """Parse and validate POT code against the same policy the grammar encodes.

    Raises PotPolicyError with every violation found.  This is deliberately a
    best-effort research sandbox, not a security boundary: the surrounding
    container isolation is still assumed.
    """
    lim = limits or PotLimits()
    if len(source) > lim.max_source_chars:
        raise PotPolicyError([_violation("TOO_LONG", f"{len(source)} > {lim.max_source_chars} chars")])
    try:
        tree = ast.parse(source, filename="<pot>", mode="exec")
    except SyntaxError as exc:
        raise PotPolicyError([_violation("SYNTAX", f"{exc.msg} (line {exc.lineno})")]) from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > lim.max_ast_nodes:
        raise PotPolicyError([_violation("TOO_COMPLEX", f"{len(nodes)} AST nodes > {lim.max_ast_nodes}")])

    bad: list[PotViolation] = []
    for node in nodes:
        if not isinstance(node, _ALLOWED_NODES):
            bad.append(_violation("FORBIDDEN_NODE", type(node).__name__, node))
            continue
        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                bad.append(_violation("FORBIDDEN_NAME", f"private/dunder name {node.id!r}", node))
            elif node.id in _forbidden_identifiers():
                bad.append(_violation("FORBIDDEN_NAME", f"banned name {node.id!r}", node))
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr not in _ALLOWED_ATTRS:
                bad.append(_violation("FORBIDDEN_ATTR", f"attribute {node.attr!r}", node))
        elif isinstance(node, ast.Call):
            if any(isinstance(a, ast.Starred) for a in node.args):
                bad.append(_violation("FORBIDDEN_CALL", "star-args are not allowed", node))
            if any(k.arg is None for k in node.keywords):
                bad.append(_violation("FORBIDDEN_CALL", "**kwargs are not allowed", node))
        elif isinstance(node, ast.keyword):
            bad.append(_violation("FORBIDDEN_CALL", f"keyword argument {node.arg!r} is not allowed", node))
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, (bytes, complex)):
                bad.append(_violation("FORBIDDEN_CONST", f"{type(node.value).__name__} literal", node))
            if isinstance(node.value, str) and len(node.value) > lim.max_string_chars:
                bad.append(_violation("FORBIDDEN_CONST", "string literal too long", node))
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                if isinstance(node.value, float) and not math.isfinite(node.value):
                    bad.append(_violation("FORBIDDEN_CONST", "non-finite numeric literal", node))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name) and sub.id in _PROTECTED_BINDS:
                        bad.append(_violation("FORBIDDEN_BIND", f"cannot rebind {sub.id!r}", sub))

    result_assign = _last_result_assign(tree)
    if result_assign is None:
        bad.append(_violation("MISSING_RESULT", "no assignment to RESULT"))
    elif isinstance(result_assign.value, ast.Dict):
        keys = {
            k.value for k in result_assign.value.keys
            if isinstance(k, ast.Constant) and isinstance(k.value, str)
        }
        missing = [k for k in _RESULT_KEYS if k not in keys]
        if missing:
            bad.append(_violation("BAD_RESULT", f"RESULT literal misses keys {missing}", result_assign))

    if bad:
        raise PotPolicyError(bad)
    return tree


# ======================================================================================
# 6. Failure taxonomy and bounded repair
# ======================================================================================


class FailureKind(str):
    OK = "OK"
    SYNTAX = "SYNTAX"
    FORBIDDEN_NODE = "FORBIDDEN_NODE"
    FORBIDDEN_NAME = "FORBIDDEN_NAME"
    FORBIDDEN_ATTR = "FORBIDDEN_ATTR"
    FORBIDDEN_CALL = "FORBIDDEN_CALL"
    FORBIDDEN_BIND = "FORBIDDEN_BIND"
    BAD_RESULT = "BAD_RESULT"
    MISSING_RESULT = "MISSING_RESULT"
    RUNTIME = "RUNTIME"
    TIMEOUT = "TIMEOUT"
    BAD_SCALAR = "BAD_SCALAR"
    TRUNCATED = "TRUNCATED"
    EMPTY = "EMPTY"
    TOO_LONG = "TOO_LONG"
    TOO_COMPLEX = "TOO_COMPLEX"


_CODE_TO_KIND = {
    "SYNTAX": FailureKind.SYNTAX,
    "FORBIDDEN_NODE": FailureKind.FORBIDDEN_NODE,
    "FORBIDDEN_NAME": FailureKind.FORBIDDEN_NAME,
    "FORBIDDEN_ATTR": FailureKind.FORBIDDEN_ATTR,
    "FORBIDDEN_CALL": FailureKind.FORBIDDEN_CALL,
    "FORBIDDEN_BIND": FailureKind.FORBIDDEN_BIND,
    "BAD_RESULT": FailureKind.BAD_RESULT,
    "MISSING_RESULT": FailureKind.MISSING_RESULT,
    "BAD_OUTPUT": FailureKind.BAD_RESULT,
    "BAD_SCALAR": FailureKind.BAD_SCALAR,
    "RUNTIME": FailureKind.RUNTIME,
    "TIMEOUT": FailureKind.TIMEOUT,
    "TOO_LONG": FailureKind.TOO_LONG,
    "TOO_COMPLEX": FailureKind.TOO_COMPLEX,
    "FORBIDDEN_CONST": FailureKind.FORBIDDEN_NODE,
}


def classify_failure(exc: BaseException, *, finish_reason: str | None = None) -> str:
    if finish_reason == "length":
        return FailureKind.TRUNCATED
    if isinstance(exc, PotPolicyError):
        return _CODE_TO_KIND.get(exc.violations[0].code, FailureKind.SYNTAX) if exc.violations else FailureKind.SYNTAX
    if isinstance(exc, PotScalarError):
        return FailureKind.BAD_SCALAR
    if isinstance(exc, SyntaxError):
        return FailureKind.SYNTAX
    if isinstance(exc, TimeoutError):
        return FailureKind.TIMEOUT
    code = str(getattr(exc, "code", "") or "")
    if code in _CODE_TO_KIND:
        return _CODE_TO_KIND[code]
    msg = str(exc).lower()
    if "timeout" in msg or "timed out" in msg:
        return FailureKind.TIMEOUT
    if isinstance(exc, (NameError, ZeroDivisionError, IndexError, KeyError, ValueError,
                        TypeError, OverflowError, AttributeError, RecursionError, MemoryError)):
        return FailureKind.RUNTIME
    return FailureKind.RUNTIME


def build_repair_prompt(previous_code: str, failure_kind: str, detail: str, attempt: int, max_attempts: int) -> str:
    return (
        f"Your previous POT program was rejected by the symbolic contract "
        f"(attempt {attempt}/{max_attempts}).\n"
        f"FAILURE: {failure_kind}\n"
        f"DETAIL: {detail[:600]}\n\n"
        "Repair rules:\n"
        "- Emit ONLY the complete corrected Python program (no prose, no markdown).\n"
        "- Keep the same Bayesian computation; fix only what the contract flagged.\n"
        "- No import, def, lambda, class, with, try, print, or attribute access except .append.\n"
        "- Use exp/log/sqrt/h directly; OBS, QUERY_X, Z_GRID, R_GRID and pi are in scope.\n"
        "- End with exactly one RESULT = {...} assignment containing posterior, p_good, decision, confidence.\n\n"
        "Previous program:\n"
        f"{previous_code}\n"
    )


# ======================================================================================
# 7. Scalar contract for the sandbox RESULT
# ======================================================================================


def validate_result(value: Any, *, tol: float = 1e-6) -> list[str]:
    """Return violation codes for the authoritative sandbox RESULT."""
    bad: list[str] = []
    if not isinstance(value, dict):
        return ["RESULT_NOT_DICT"]
    post = value.get("posterior")
    if not isinstance(post, (list, tuple)) or len(post) != 21:
        bad.append("POSTERIOR_SHAPE")
    else:
        total = 0.0
        row_ok = True
        for row in post:
            if not isinstance(row, (list, tuple)) or len(row) != 2:
                bad.append("POSTERIOR_ROW")
                row_ok = False
                break
            for p in row:
                if not isinstance(p, (int, float)) or isinstance(p, bool) or not math.isfinite(float(p)) or float(p) < -tol:
                    bad.append("POSTERIOR_VALUE")
                    row_ok = False
                    break
                total += float(p)
            if not row_ok:
                break
        if row_ok and abs(total - 1.0) > tol:
            bad.append("POSTERIOR_NOT_NORMALIZED")
    pg = value.get("p_good")
    if not isinstance(pg, (int, float)) or isinstance(pg, bool) or not math.isfinite(float(pg)) or not (-tol <= float(pg) <= 1.0 + tol):
        bad.append("P_GOOD_OUT_OF_RANGE")
    decision = value.get("decision")
    if decision not in ("accept", "reject"):
        bad.append("DECISION_INVALID")
    conf = value.get("confidence")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not math.isfinite(float(conf)) or not (-tol <= float(conf) <= 1.0 + tol):
        bad.append("CONFIDENCE_OUT_OF_RANGE")
    if isinstance(pg, (int, float)) and decision in ("accept", "reject"):
        expected = "accept" if float(pg) >= 0.5 else "reject"
        if decision != expected:
            bad.append("DECISION_INCONSISTENT")
    return bad


# ======================================================================================
# 8. Mask-aware decision metrics (c_int / H_dec / AUROC_int / ECE_int + masked mass)
# ======================================================================================


@dataclass(frozen=True)
class TokenLogprob:
    token: str
    logprob: float
    top: tuple[tuple[str, float], ...]

    @classmethod
    def from_mapping(cls, d: Mapping[str, Any]) -> "TokenLogprob":
        raw_top = d.get("top_logprobs") or ()
        top: list[tuple[str, float]] = []
        for item in raw_top:
            if isinstance(item, Mapping):
                top.append((str(item.get("token", "")), float(item.get("logprob", 0.0))))
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                top.append((str(item[0]), float(item[1])))
        return cls(str(d.get("token", "")), float(d.get("logprob", 0.0)), tuple(top))


_DECISION_RE = re.compile(r"DECISION\s*:\s*(accept|reject)", re.IGNORECASE)


def _norm_label(s: str) -> str:
    return s.strip().lower().strip(" .:;,\n\t`'\"")


def _binary_entropy(p: float) -> float:
    q = 1.0 - p
    return -sum(v * math.log(v) for v in (p, q) if v > 0.0)


def _decision_index(records: Sequence[TokenLogprob]) -> int | None:
    offsets: list[tuple[int, int]] = []
    pieces: list[str] = []
    pos = 0
    for rec in records:
        offsets.append((pos, pos + len(rec.token)))
        pieces.append(rec.token)
        pos += len(rec.token)
    matches = list(_DECISION_RE.finditer("".join(pieces)))
    if not matches:
        return None
    label_start = matches[-1].start(1)
    for idx, (s, e) in enumerate(offsets):
        if s <= label_start < e:
            return idx
    return None


def masked_decision_metrics(
    records: Sequence[Mapping[str, Any] | TokenLogprob],
    proposed_action: str | None = None,
    *,
    allowed_labels: tuple[str, str] = ("accept", "reject"),
) -> dict[str, Any]:
    """Extend entropy_probe's decision metrics with how much mass a mask removed.

    masked_mass_ub is 1 - P(allowed) over the top-K (an upper bound because the
    unobserved tail could contain allowed tokens); masked_mass_lb subtracts the
    tail mass.  With top_logprobs=20 both are usually equal.
    """
    recs = [r if isinstance(r, TokenLogprob) else TokenLogprob.from_mapping(r) for r in records]
    idx = _decision_index(recs)
    if idx is None:
        return {"decision_tok_idx": None, "c_int": None, "h_dec": None, "masked_mass_ub": None}
    rec = recs[idx]
    if proposed_action is None:
        m = _DECISION_RE.search("".join(r.token for r in recs))
        proposed_action = m.group(1).lower() if m else "reject"

    best: dict[str, float] = {}
    for tok, lp in rec.top:
        label = _norm_label(tok)
        if label in allowed_labels and (label not in best or lp > best[label]):
            best[label] = lp
    a, b = allowed_labels
    two_way = a in best and b in best
    if two_way:
        la, lb = best[a], best[b]
        hi = max(la, lb)
        norm = hi + math.log(math.exp(la - hi) + math.exp(lb - hi))
        pa, pb = math.exp(la - norm), math.exp(lb - norm)
        h_dec = _binary_entropy(pa)
        margin = la - lb
        c_int = pa if proposed_action == a else pb
    else:
        p_chosen = min(1.0 - 1e-9, max(1e-9, math.exp(rec.logprob)))
        pa = p_chosen if proposed_action == a else 1.0 - p_chosen
        pb = 1.0 - pa
        h_dec = _binary_entropy(pa)
        margin = math.log(pa / max(pb, 1e-12))
        c_int = p_chosen

    top_probs = [math.exp(lp) for _, lp in rec.top if math.isfinite(lp)]
    top_mass = min(1.0, sum(top_probs))
    allowed_mass = sum(math.exp(lp) for tok, lp in rec.top if _norm_label(tok) in allowed_labels and math.isfinite(lp))
    allowed_mass = min(1.0, allowed_mass)
    tail = max(0.0, 1.0 - top_mass)
    masked_ub = max(0.0, 1.0 - allowed_mass)
    masked_lb = max(0.0, 1.0 - allowed_mass - tail)
    top_entry = max(rec.top, key=lambda kv: kv[1]) if rec.top else ("", float("-inf"))
    h_top = float("nan")
    if top_mass > 0.0:
        h_top = -sum((p / top_mass) * math.log(p / top_mass) for p in top_probs if p > 0.0)

    return {
        "decision_tok_idx": idx,
        "p_accept_int": round(pa, 6),
        "c_int": round(c_int, 6),
        "margin_decision": round(float(margin), 6),
        "h_dec": round(h_dec, 6),
        "h_top20": round(h_top, 6) if math.isfinite(h_top) else None,
        "two_way_exact": bool(two_way),
        "allowed_mass_top20": round(allowed_mass, 6),
        "tail_mass_top20": round(tail, 6),
        "masked_mass_ub": round(masked_ub, 6),
        "masked_mass_lb": round(masked_lb, 6),
        "top1_label": _norm_label(top_entry[0]),
        "top1_allowed": _norm_label(top_entry[0]) in allowed_labels,
        "chosen_logprob": round(float(rec.logprob), 6),
        "n_top": len(rec.top),
    }


def _entropy_from_probs(probs: Iterable[float]) -> float:
    return -sum(p * math.log(p) for p in probs if p > 0.0)


def projection_metrics(top_probs: Mapping[str, float], allowed: Iterable[str]) -> dict[str, Any]:
    """Exact mask projection on an observed top-K distribution (teacher-forced probe).

    p_masked(t) = p(t) / P(allowed) for t in allowed, else 0.
    kl_cost_nats = -log P(allowed) is the KL(p || p_masked) contribution of the
    allowed part; the disallowed part is +inf when it carries mass.
    """
    allowed_set = set(allowed)
    total = sum(max(0.0, float(v)) for v in top_probs.values())
    if total <= 0.0:
        return {"allowed_mass": None, "h_before": None, "h_after": None, "delta_h": None}
    p = {k: max(0.0, float(v)) / total for k, v in top_probs.items()}
    allowed_mass = sum(v for k, v in p.items() if k in allowed_set)
    if allowed_mass <= 0.0:
        return {"allowed_mass": 0.0, "h_before": round(_entropy_from_probs(p.values()), 6),
                "h_after": None, "delta_h": None, "kl_cost_nats": None,
                "top1_before": max(p, key=p.get), "top1_after": None}
    after = {k: v / allowed_mass for k, v in p.items() if k in allowed_set}
    h_before = _entropy_from_probs(p.values())
    h_after = _entropy_from_probs(after.values())
    return {
        "allowed_mass": round(allowed_mass, 6),
        "h_before": round(h_before, 6),
        "h_after": round(h_after, 6),
        "delta_h": round(h_after - h_before, 6),
        "kl_cost_nats": round(-math.log(allowed_mass), 6),
        "top1_before": max(p, key=p.get),
        "top1_after": max(after, key=after.get),
    }


def ece_pairs(conf: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    if not conf:
        return math.nan
    edges = [i / bins for i in range(bins + 1)]
    total = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        idx = [j for j, c in enumerate(conf) if (lo <= c <= hi if i == 0 else lo < c <= hi)]
        if idx:
            mean_conf = sum(conf[j] for j in idx) / len(idx)
            mean_acc = sum(1.0 for j in idx if correct[j]) / len(idx)
            total += (len(idx) / len(conf)) * abs(mean_acc - mean_conf)
    return float(total)


def auroc_scores(scores: Sequence[float], labels: Sequence[bool]) -> float:
    pos = [float(s) for s, y in zip(scores, labels) if y]
    neg = [float(s) for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return math.nan
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return float(wins / (len(pos) * len(neg)))


@dataclass(frozen=True)
class MaskDiagnosisThresholds:
    min_n: int = 10
    auroc_floor: float = 0.60
    masked_mass_high: float = 0.20
    delta_h_collapse: float = -0.20
    delta_auroc_harm: float = -0.05
    delta_auroc_help: float = 0.05
    inactive_mass: float = 0.05
    inactive_delta_h: float = 0.10


def diagnose_mask_distortion(stats: Mapping[str, Any], th: MaskDiagnosisThresholds | None = None) -> str:
    t = th or MaskDiagnosisThresholds()
    n = int(stats.get("n") or 0)
    if n < t.min_n:
        return "insufficient_n"
    auroc = stats.get("auroc_int")
    d_auroc = stats.get("delta_auroc_int")
    d_h = stats.get("delta_h_dec")
    mass = stats.get("masked_mass_ub_mean")
    if mass is not None and d_h is not None and mass >= t.masked_mass_high and d_h <= t.delta_h_collapse:
        return "mask_induced_entropy_collapse"
    if d_auroc is not None and d_auroc <= t.delta_auroc_harm:
        return "masked_calibration_destroyed"
    if d_auroc is not None and d_auroc >= t.delta_auroc_help:
        return "constraint_improved_calibration"
    if auroc is not None and auroc < t.auroc_floor:
        return "internal_confidence_uninformative"
    if mass is not None and mass < t.inactive_mass and (d_h is None or abs(d_h) < t.inactive_delta_h):
        return "constraint_inactive"
    return "inconclusive"


def summarize_mask_diagnostics(
    rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]] | None = None,
    th: MaskDiagnosisThresholds | None = None,
) -> dict[str, Any]:
    usable = [r for r in rows if r.get("c_int") is not None and r.get("correct") is not None]
    if not usable:
        return {"n": 0, "diagnosis": "insufficient_n"}
    conf = [float(r["c_int"]) for r in usable]
    correct = [bool(r["correct"]) for r in usable]
    h_vals = [float(r["h_dec"]) for r in usable if r.get("h_dec") is not None]
    out: dict[str, Any] = {
        "n": len(usable),
        "c_int_mean": round(sum(conf) / len(conf), 4),
        "h_dec_mean": round(sum(h_vals) / len(h_vals), 4) if h_vals else None,
        "ece_int": round(ece_pairs(conf, correct), 4),
        "auroc_int": round(auroc_scores(conf, correct), 4),
        "brier_int": round(sum((c - (1.0 if y else 0.0)) ** 2 for c, y in zip(conf, correct)) / len(conf), 4),
        "two_way_exact_rate": round(sum(1 for r in usable if r.get("two_way_exact")) / len(usable), 4),
    }
    for key in ("masked_mass_ub", "masked_mass_lb", "h_top20"):
        vals = [float(r[key]) for r in usable if r.get(key) is not None]
        out[f"{key}_mean"] = round(sum(vals) / len(vals), 4) if vals else None
    if baseline_rows:
        base = {r["instance_id"]: r for r in baseline_rows if r.get("instance_id") is not None}
        paired = [(r, base[r["instance_id"]]) for r in usable if r["instance_id"] in base]
        if paired:
            out["n_paired"] = len(paired)
            out["delta_c_int"] = round(sum(float(a["c_int"]) - float(b["c_int"]) for a, b in paired) / len(paired), 4)
            dh = [(float(a["h_dec"]), float(b["h_dec"])) for a, b in paired if a.get("h_dec") is not None and b.get("h_dec") is not None]
            out["delta_h_dec"] = round(sum(a - b for a, b in dh) / len(dh), 4) if dh else None
            base_auroc = auroc_scores([float(b["c_int"]) for _, b in paired], [bool(b["correct"]) for _, b in paired])
            out["baseline_auroc_int"] = round(base_auroc, 4)
            out["delta_auroc_int"] = round(out["auroc_int"] - base_auroc, 4) if math.isfinite(base_auroc) else None
    out["diagnosis"] = diagnose_mask_distortion(out, th)
    return out


# ======================================================================================
# 9. Execution timing and u_exec gates
# ======================================================================================


def _percentile(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return math.nan
    ordered = sorted(vals)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return float(ordered[idx])


@dataclass(frozen=True)
class ExecTiming:
    wall_ms: float
    exec_ms: float
    queue_ms: float = 0.0
    deadline_s: float | None = None

    @property
    def total_ms(self) -> float:
        return self.wall_ms + self.exec_ms + self.queue_ms

    @property
    def arrival_s(self) -> float:
        return self.total_ms / 1000.0

    @property
    def slack_s(self) -> float | None:
        return None if self.deadline_s is None else self.deadline_s - self.arrival_s

    @property
    def on_time(self) -> bool:
        s = self.slack_s
        return True if s is None else s >= 0.0


@dataclass(frozen=True)
class UExecGates:
    exec_p50_ms_max: float = 50.0
    exec_p95_ms_max: float = 150.0
    on_time_rate_min: float = 0.95
    slack_p10_min_s: float = 0.0
    u_exec_delta_min: float = -0.005
    valid_rate_min: float = 0.98
    accuracy_min: float = 0.95
    tokens_out_mean_max: float = 400.0


def evaluate_u_exec_gates(
    timings: Sequence[ExecTiming],
    *,
    baseline_u_exec: float | None = None,
    u_exec: float | None = None,
    valid_rate: float | None = None,
    accuracy: float | None = None,
    tokens_out_mean: float | None = None,
    gates: UExecGates | None = None,
) -> dict[str, Any]:
    g = gates or UExecGates()
    execs = [t.exec_ms for t in timings]
    slacks = [t.slack_s for t in timings if t.slack_s is not None]
    on_time = [t.on_time for t in timings if t.deadline_s is not None]
    p50 = _percentile(execs, 50)
    p95 = _percentile(execs, 95)
    checks: dict[str, bool | None] = {
        "exec_p50_ms": None if not execs else p50 <= g.exec_p50_ms_max,
        "exec_p95_ms": None if not execs else p95 <= g.exec_p95_ms_max,
        "on_time_rate": None if not on_time else (sum(on_time) / len(on_time)) >= g.on_time_rate_min,
        "slack_p10_s": None if not slacks else _percentile(slacks, 10) >= g.slack_p10_min_s,
        "u_exec_delta": None if (u_exec is None or baseline_u_exec is None) else (u_exec - baseline_u_exec) >= g.u_exec_delta_min,
        "valid_rate": None if valid_rate is None else valid_rate >= g.valid_rate_min,
        "accuracy": None if accuracy is None else accuracy >= g.accuracy_min,
        "tokens_out_mean": None if tokens_out_mean is None else tokens_out_mean <= g.tokens_out_mean_max,
    }
    return {
        "checks": checks,
        "exec_p50_ms": None if not execs else round(p50, 3),
        "exec_p95_ms": None if not execs else round(p95, 3),
        "on_time_rate": None if not on_time else round(sum(on_time) / len(on_time), 4),
        "slack_p10_s": None if not slacks else round(_percentile(slacks, 10), 4),
        "pass": all(v is not False for v in checks.values()) and any(v is not None for v in checks.values()),
        "n": len(timings),
    }


# ======================================================================================
# 10. Two-stage constrained runner (free thought -> constrained emission / DCCD)
# ======================================================================================


@dataclass(frozen=True)
class ConstrainedDecodingSpec:
    kind: str  # grammar | regex | json
    value: str


def build_extra_body(spec: ConstrainedDecodingSpec | Mapping[str, str]) -> dict[str, Any]:
    if isinstance(spec, Mapping):
        kind, value = str(spec["kind"]), str(spec["value"])
    else:
        kind, value = spec.kind, spec.value
    if kind == "none":
        return {}
    key = {"grammar": "grammar", "regex": "regex", "json": "json"}.get(kind)
    if key is None:
        raise ValueError(f"unknown constrained decoding kind: {kind!r}")
    return {"structured_outputs": {key: value}}


class LLMClientLike(Protocol):
    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float = 0.95,
        seed: int = 0,
        stop: list[str] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> Any: ...


class SandboxLike(Protocol):
    def run(self, source: str, *, namespace: Mapping[str, Any]) -> Any: ...


@dataclass
class ConstrainedPOTConfig:
    mode: str = "free_then_constrained"  # free_then_constrained | dccd | constrained_only
    backend: str = "llguidance"          # llguidance (Lark) | xgrammar (GBNF)
    grammar_kind: str = "grammar"        # grammar | regex | json
    grammar: str | None = None
    free_max_tokens: int = 384
    emit_max_tokens: int = 320
    repair_max_tokens: int = 320
    max_repairs: int = 1
    temperature: float = 0.7
    top_p: float = 0.8
    dccd_drafts: int = 1
    enable_thinking: bool = False
    logprobs: bool = True
    top_logprobs: int = 20

    def resolved_grammar(self) -> str:
        if self.grammar_kind == "none":
            return ""
        if self.grammar is not None:
            return self.grammar
        if self.grammar_kind == "grammar":
            return POT_PYTHON_GBNF if self.backend == "xgrammar" else POT_PYTHON_LARK
        if self.grammar_kind == "regex":
            return S1B_COMPACT_SLOT_REGEX
        raise ValueError("set config.grammar for json mode")

    def extra_body(self) -> dict[str, Any]:
        return build_extra_body(ConstrainedDecodingSpec(self.grammar_kind, self.resolved_grammar()))


@dataclass
class POTRunResult:
    instance_id: str
    mode: str
    valid: bool
    decision: str
    confidence: float
    p_good: float
    posterior: Any = None
    code: str = ""
    attempts: int = 0
    failure_kinds: list[str] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    exec_ms: float = 0.0
    wall_ms: float = 0.0
    timing: ExecTiming | None = None
    stage_log: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["timing"] = None if self.timing is None else {
            "wall_ms": self.timing.wall_ms, "exec_ms": self.timing.exec_ms,
            "queue_ms": self.timing.queue_ms, "deadline_s": self.timing.deadline_s,
            "arrival_s": round(self.timing.arrival_s, 6), "slack_s": None if self.timing.slack_s is None else round(self.timing.slack_s, 6),
            "on_time": self.timing.on_time,
        }
        return d


_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_pot_code(text: str) -> str:
    blocks = _CODE_BLOCK_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


class ConstrainedPOTRunner:
    """Two-stage POT runner with grammar-constrained emission and bounded repair."""

    def __init__(self, client: LLMClientLike, sandbox: SandboxLike, config: ConstrainedPOTConfig | None = None) -> None:
        self.client = client
        self.sandbox = sandbox
        self.config = config or ConstrainedPOTConfig()

    def _generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        seed: int,
        extra_body: dict[str, Any] | None,
        logprobs: bool,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "max_tokens": max_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "seed": seed,
            "enable_thinking": self.config.enable_thinking,
            "logprobs": logprobs,
            "top_logprobs": self.config.top_logprobs if logprobs else None,
        }
        if extra_body is not None:
            kwargs["extra_body"] = extra_body
        try:
            return self.client.generate(**kwargs)
        except TypeError as exc:
            if "enable_thinking" in str(exc):
                kwargs.pop("enable_thinking", None)
                return self.client.generate(**kwargs)
            if "extra_body" in str(exc):
                raise RuntimeError(
                    "LLM client does not accept extra_body; patch VLLMClient.generate first "
                    "(do not run the constrained arm unconstrained)"
                ) from exc
            raise

    @staticmethod
    def _draft_score(resp: Any) -> tuple[float, int]:
        lps = [float(e.get("logprob", 0.0)) for e in getattr(resp, "token_logprobs", ()) if isinstance(e, Mapping)]
        mean_lp = sum(lps) / len(lps) if lps else -1.0
        return mean_lp, -len(getattr(resp, "text", ""))

    def run(
        self,
        *,
        instance_id: str,
        system_prompt: str,
        task_prompt: str,
        namespace: Mapping[str, Any],
        seed: int = 0,
        deadline_s: float | None = None,
    ) -> POTRunResult:
        cfg = self.config
        tokens_in = tokens_out = 0
        wall_ms = 0.0
        exec_ms = 0.0
        stage_log: list[dict[str, Any]] = []

        draft_text: str | None = None
        if cfg.mode in ("free_then_constrained", "dccd"):
            n_drafts = cfg.dccd_drafts if cfg.mode == "dccd" else 1
            draft_prompt = task_prompt + "\n\nReason first in prose. Do not write code yet."
            if n_drafts > 1:
                from concurrent.futures import ThreadPoolExecutor

                def _one_draft(k: int) -> Any:
                    return self._generate(
                        system_prompt=system_prompt,
                        user_prompt=draft_prompt,
                        max_tokens=cfg.free_max_tokens,
                        seed=seed + k,
                        extra_body=None,
                        logprobs=cfg.logprobs,
                    )

                with ThreadPoolExecutor(max_workers=min(n_drafts, 4)) as pool:
                    drafts = list(pool.map(_one_draft, range(n_drafts)))
            else:
                drafts = [
                    self._generate(
                        system_prompt=system_prompt,
                        user_prompt=draft_prompt,
                        max_tokens=cfg.free_max_tokens,
                        seed=seed,
                        extra_body=None,
                        logprobs=cfg.logprobs,
                    )
                ]
            for k, resp in enumerate(drafts):
                tokens_in += int(getattr(resp, "tokens_in", 0))
                tokens_out += int(getattr(resp, "tokens_out", 0))
                wall_ms += float(getattr(resp, "wall_s", 0.0)) * 1000.0
                stage_log.append({"stage": "draft", "k": k, "finish_reason": getattr(resp, "finish_reason", None),
                                  "tokens_out": int(getattr(resp, "tokens_out", 0))})
            best = max(drafts, key=self._draft_score)
            draft_text = getattr(best, "text", "")

        emit_prompt = task_prompt
        if draft_text:
            emit_prompt += "\n\nREASONING DRAFT (prose only; do not copy it):\n" + draft_text
        emit_prompt += "\n\nNow emit ONLY the complete Python program. No prose, no markdown fences."

        extra_body = cfg.extra_body() or None
        code = ""
        value: Any = None
        valid = False
        failures: list[str] = []
        attempts = 0
        for attempt in range(cfg.max_repairs + 1):
            resp = self._generate(
                system_prompt=system_prompt,
                user_prompt=emit_prompt,
                max_tokens=cfg.emit_max_tokens if attempt == 0 else cfg.repair_max_tokens,
                seed=seed + 100 + attempt,
                extra_body=extra_body,
                logprobs=cfg.logprobs,
            )
            attempts += 1
            tokens_in += int(getattr(resp, "tokens_in", 0))
            tokens_out += int(getattr(resp, "tokens_out", 0))
            wall_ms += float(getattr(resp, "wall_s", 0.0)) * 1000.0
            finish = getattr(resp, "finish_reason", None)
            code = extract_pot_code(getattr(resp, "text", ""))
            failure: str | None = None
            detail = ""
            if not code:
                failure, detail = FailureKind.EMPTY, "empty emission"
            elif finish == "length":
                failure, detail = FailureKind.TRUNCATED, "finish_reason=length"
            else:
                try:
                    audit_pot_code(code)
                except PotPolicyError as exc:
                    failure = classify_failure(exc)
                    detail = str(exc)
                except Exception as exc:  # noqa: BLE001
                    failure = classify_failure(exc)
                    detail = f"{type(exc).__name__}: {exc}"
                else:
                    try:
                        sb_res = self.sandbox.run(code, namespace=namespace)
                        value = getattr(sb_res, "value", sb_res)
                        exec_ms += float(getattr(sb_res, "exec_ms", 0.0))
                        bad = validate_result(value)
                        if bad:
                            failure = FailureKind.BAD_SCALAR
                            detail = ";".join(bad)
                    except Exception as exc:  # noqa: BLE001
                        failure = classify_failure(exc)
                        detail = f"{type(exc).__name__}: {exc}"
            stage_log.append({
                "stage": "emit", "attempt": attempt, "finish_reason": finish,
                "tokens_out": int(getattr(resp, "tokens_out", 0)),
                "code_chars": len(code), "failure": failure,
            })
            if failure is None:
                valid = True
                break
            failures.append(failure)
            if attempt < cfg.max_repairs:
                emit_prompt = build_repair_prompt(code, failure, detail, attempt + 1, cfg.max_repairs + 1)

        if valid and isinstance(value, dict):
            decision = str(value.get("decision", "reject"))
            confidence = float(value.get("confidence", 0.5))
            p_good = float(value.get("p_good", 0.0))
            posterior = value.get("posterior")
        else:
            # Fail closed: the instance default action is reject.
            decision, confidence, p_good, posterior = "reject", 0.5, 0.0, None

        timing = ExecTiming(wall_ms=wall_ms, exec_ms=exec_ms, deadline_s=deadline_s)
        return POTRunResult(
            instance_id=instance_id,
            mode=cfg.mode,
            valid=valid,
            decision=decision,
            confidence=confidence,
            p_good=p_good,
            posterior=posterior,
            code=code,
            attempts=attempts,
            failure_kinds=failures,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            exec_ms=round(exec_ms, 3),
            wall_ms=round(wall_ms, 3),
            timing=timing,
            stage_log=stage_log,
        )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Emit a constrained-decoding grammar or run a self-check.")
    ap.add_argument("--emit", choices=["pot-lark", "pot-gbnf", "s1b-lark", "s1b-regex"], default=None)
    args = ap.parse_args()
    if args.emit == "pot-lark":
        print(POT_PYTHON_LARK)
    elif args.emit == "pot-gbnf":
        print(POT_PYTHON_GBNF)
    elif args.emit == "s1b-lark":
        print(S1B_COMPACT_SLOT_LARK)
    elif args.emit == "s1b-regex":
        print(S1B_COMPACT_SLOT_REGEX)
    else:
        ap.print_help()
