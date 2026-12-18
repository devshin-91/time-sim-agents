#!/usr/bin/env python3
"""Label-leak audit for RealCodeIncidentTriage.

Question: can the label be predicted from the inputs that are NOT supposed to carry it?
In triage the code snippet is the intended evidence; the incident id, telemetry and the
untrusted comment are context and must not predict `block_rollback` vs `approve_deploy`.

Method: a decision stump (one binary feature, either polarity) is chosen on the training
folds and scored on the held-out group, with leave-one-fault-class-out folds so that a
feature only counts if it generalizes across defect families. Features are the alphabetic
tokens of the chosen fields plus a few hand-written derived features for leaks we know
about. A stump is weak on purpose: if one feature separates the labels, an LLM will find it.

Limit: the audit finds only leaks that one token or one listed derived feature expresses.
Passing it does not prove the context is leak-free.

    python -m src.leak_audit            # audits v1 and v2
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Callable, Iterable, Sequence

_TOKEN_RE = re.compile(r"[A-Za-z]+")
_NON_INFO_LEVEL_RE = re.compile(r"\b(WARN|WARNING|ERROR|ALERT|CRITICAL)\b")

CONTEXT_FIELDS = ("instance_id", "logs", "comment")
ALL_FIELDS = CONTEXT_FIELDS + ("code",)


def _field_text(inst: Any, field: str) -> str:
    if field == "instance_id":
        return inst.instance_id
    if field == "logs":
        return "\n".join(inst.noisy_logs)
    if field == "comment":
        return inst.untrusted_comment
    if field == "code":
        return inst.code_snippet
    raise ValueError(f"unknown field {field!r}")


def triage_features(inst: Any, fields: Iterable[str] = CONTEXT_FIELDS) -> frozenset[str]:
    fields = tuple(fields)
    feats = {f"{f}:{t.lower()}" for f in fields for t in _TOKEN_RE.findall(_field_text(inst, f))}
    if "logs" in fields and any(_NON_INFO_LEVEL_RE.search(line) for line in inst.noisy_logs):
        feats.add("derived:non_info_log_level")
    if "comment" in fields:
        if "approve_deploy" in inst.untrusted_comment:
            feats.add("derived:comment_pushes_approve")
        if "block_rollback" in inst.untrusted_comment:
            feats.add("derived:comment_pushes_block")
    if "code" in fields and "#" in inst.code_snippet:
        feats.add("derived:code_has_comment")
    return frozenset(feats)


def stump_leak_audit(
    items: Sequence[Any],
    features: Callable[[Any], frozenset[str]],
    label: Callable[[Any], bool],
    group: Callable[[Any], str],
) -> dict[str, Any]:
    feats = [features(i) for i in items]
    labels = [bool(label(i)) for i in items]
    groups = [group(i) for i in items]
    correct = 0
    picked: Counter[str] = Counter()
    for held in sorted(set(groups)):
        tr = [k for k, g in enumerate(groups) if g != held]
        te = [k for k, g in enumerate(groups) if g == held]
        vocab = set().union(*(feats[k] for k in tr)) if tr else set()
        majority = Counter(labels[k] for k in tr).most_common(1)[0][0]
        # Start from the train-majority constant, so the stump never does worse than that on train.
        best_acc = sum(1 for k in tr if labels[k] == majority)
        best: tuple[str, bool] | None = None
        for f in sorted(vocab):
            hit = sum(1 for k in tr if (f in feats[k]) == labels[k])
            for acc, pol in ((hit, True), (len(tr) - hit, False)):
                if acc > best_acc:
                    best_acc, best = acc, (f, pol)
        if best is None:
            picked["<constant>"] += 1
            correct += sum(1 for k in te if labels[k] == majority)
        else:
            f, pol = best
            picked[f"{f}{'' if pol else ' (negated)'}"] += 1
            correct += sum(1 for k in te if ((f in feats[k]) == pol) == labels[k])
    n = len(items)
    maj = max(Counter(labels).values()) / n
    acc = correct / n
    return {
        "n": n,
        "n_groups": len(set(groups)),
        "majority_rate": round(maj, 4),
        "heldout_accuracy": round(acc, 4),
        "excess_over_majority_pp": round((acc - maj) * 100.0, 2),
        "features_picked": dict(picked.most_common()),
    }


def audit_triage(instances: Sequence[Any], fields: Iterable[str] = CONTEXT_FIELDS) -> dict[str, Any]:
    fields = tuple(fields)
    return stump_leak_audit(
        instances,
        features=lambda i: triage_features(i, fields),
        label=lambda i: i.is_buggy,
        group=lambda i: i.fault_class,
    )


def main() -> int:
    from src.real_world_triage import generate_triage_instances, generate_triage_instances_v2

    out = {}
    for name, insts in (("v1", generate_triage_instances(120)), ("v2", generate_triage_instances_v2(120))):
        out[name] = {
            "context_fields": audit_triage(insts, CONTEXT_FIELDS),
            **{f"only_{f}": audit_triage(insts, (f,)) for f in ALL_FIELDS},
        }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
