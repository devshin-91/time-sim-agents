"""A small character-level CFG recognizer over constrained_pot's grammar IR.

This is test evidence, not runtime code.  It exists because lark 1.3.1's
Earley implementation fails to complete some nullable repetitions in the POT
grammar; the IR itself is a plain CFG, so an independent recognizer is the
honest way to check the language.  It is not production-grade and is not used
by vLLM.

The matcher is memoized top-down over (nonterminal, position).  The grammar is
non-left-recursive (repetitions are expanded right-recursively), so the
in-progress empty set is a correct guard.  It is a recognizer, not a parser.

Supports: Ref, Lit, Chars, NegChars, Raw, Seq, Alt, Opt, Star, Plus.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import constrained_pot as cp
from constrained_pot import Alt, Chars, Lit, NegChars, Opt, Plus, Raw, Ref, Rule, Seq, Star


@dataclass(frozen=True)
class NT:
    name: str


@dataclass(frozen=True)
class Term:
    text: str


@dataclass(frozen=True)
class CharSet:
    chars: str
    negate: bool = False


def _expand(rules: list[Rule]) -> tuple[list[tuple[str, tuple]], dict[str, list[int]]]:
    prods: list[tuple[str, tuple]] = []
    by_lhs: dict[str, list[int]] = defaultdict(list)
    counter = 0

    def fresh() -> str:
        nonlocal counter
        counter += 1
        return f"__h{counter}"

    def add(lhs: str, rhs: list) -> None:
        by_lhs[lhs].append(len(prods))
        prods.append((lhs, tuple(rhs)))

    # Mirrors the whitespace glue that render_lark/render_gbnf insert between
    # items of a Seq.  ``_ws`` is [ \t]*, ``_ws1`` is [ \t]+.
    add("__wsopt", [])
    add("__wsopt", [NT("ws"), NT("__wsopt")])
    defs = {r.name: r.expr for r in rules}

    def expand(e) -> list:
        if isinstance(e, Ref):
            return [NT(e.name)]
        if isinstance(e, Lit):
            return [Term(e.text)]
        if isinstance(e, Chars):
            return [CharSet(e.chars)]
        if isinstance(e, NegChars):
            return [CharSet(e.chars, negate=True)]
        if isinstance(e, Raw):
            out: list = []
            for item in e.items:
                out.extend(expand(item))
            return out
        if isinstance(e, Seq):
            out = []
            for i, item in enumerate(e.items):
                out.extend(expand(item))
                if i + 1 < len(e.items) and not cp._tight_right(item):
                    required = cp._can_end_ident(item, defs) and cp._can_start_ident(e.items[i + 1], defs)
                    out.append(NT("ws") if required else NT("__wsopt"))
            return out
        if isinstance(e, Alt):
            h = fresh()
            for item in e.items:
                add(h, expand(item))
            return [NT(h)]
        if isinstance(e, Opt):
            h = fresh()
            add(h, expand(e.item))
            add(h, [])
            return [NT(h)]
        if isinstance(e, Star):
            h = fresh()
            add(h, [])
            add(h, expand(e.item) + [NT(h)])
            return [NT(h)]
        if isinstance(e, Plus):
            h, s = fresh(), fresh()
            add(s, [])
            add(s, expand(e.item) + [NT(s)])
            add(h, expand(e.item) + [NT(s)])
            return [NT(h)]
        raise TypeError(f"unsupported grammar node: {type(e).__name__}")

    for rule in rules:
        add(rule.name, expand(rule.expr))
    return prods, by_lhs


def recognizes(rules: list[Rule], text: str, start: str = "start") -> bool:
    prods, by_lhs = _expand(rules)
    memo: dict[tuple[str, int], set[int]] = {}

    def match_nt(name: str, pos: int) -> set[int]:
        key = (name, pos)
        if key in memo:
            return memo[key]
        memo[key] = set()  # in-progress guard for (non-left-recursive) cycles
        out: set[int] = set()
        for pid in by_lhs[name]:
            ends: set[int] = {pos}
            for sym in prods[pid][1]:
                nxt: set[int] = set()
                for q in ends:
                    if isinstance(sym, NT):
                        nxt |= match_nt(sym.name, q)
                    elif q < len(text):
                        if isinstance(sym, Term) and text.startswith(sym.text, q):
                            nxt.add(q + len(sym.text))
                        elif isinstance(sym, CharSet):
                            inside = text[q] in sym.chars
                            if inside != sym.negate:
                                nxt.add(q + 1)
                ends = nxt
                if not ends:
                    break
            out |= ends
        memo[key] = out
        return out

    return len(text) in match_nt(start, 0)
