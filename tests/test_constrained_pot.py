"""Unit tests for constrained_pot.py (stdlib unittest; pytest can also collect it).

Run from the repo root:
    python -m unittest discover -s deliverable/time-sim-agents/tests -p "test_constrained_pot.py"
or:
    python deliverable/time-sim-agents/tests/test_constrained_pot.py
"""
from __future__ import annotations

import math
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

import constrained_pot as cp  # noqa: E402
from cfg_match import recognizes  # noqa: E402

POT_RULES = cp.build_pot_rules()

SAFE_PROGRAM = """
logw = []
for z in Z_GRID:
    for r in R_GRID:
        lw = 0.0
        for o in OBS:
            mh = h(o["x"], z, r)
            lw = lw - 0.5 * ((o["y_h"] - mh) / o["s_h"]) ** 2
            lw = lw - 0.5 * ((o["y_dist"] - abs(z - o["x"])) / o["s_d"]) ** 2
        logw.append(lw)
mx = max(logw)
w = [exp(v - mx) for v in logw]
tot = sum(w)
p = [v / tot for v in w]
pg = 0.0
k = 0
for z in Z_GRID:
    for r in R_GRID:
        pg = pg + p[k] * h(QUERY_X, z, r)
        k = k + 1
post = []
for k in range(21):
    row = [p[2 * k], p[2 * k + 1]]
    post.append(row)
RESULT = {"posterior": post, "p_good": pg, "decision": "accept" if pg >= 0.5 else "reject", "confidence": max(pg, 1.0 - pg)}
"""

SLOT_SAMPLE = (
    "OBS_SUMMARY: High-quality obs (0,4) cluster near z≈-0.2 to -0.3; obs (1,2,3) are low quality and less informative.\n"
    "POSTERIOR_MODE: z=-0.25 r=1.5\n"
    "QUERY_CHECK: x_query=-1.00 h_at_mode=0.001\n"
    "P_GOOD: 0.000\n"
    "CONFIDENCE: 0.95\n"
    "DECISION: reject"
)

GOOD_RESULT = {
    "posterior": [[1.0 / 21.0, 0.0]] * 21,  # 21 rows x 2 states, sums to 1.0
    "p_good": 0.5,
    "decision": "accept",
    "confidence": 0.5,
}


class GrammarTests(unittest.TestCase):
    def assertAccepts(self, text: str) -> None:
        self.assertTrue(recognizes(POT_RULES, text), f"should accept: {text[:80]!r}")

    def assertRejects(self, text: str) -> None:
        self.assertFalse(recognizes(POT_RULES, text), f"should reject: {text[:80]!r}")

    def test_accepts_bayesian_loop(self) -> None:
        self.assertAccepts(SAFE_PROGRAM)

    def test_accepts_comprehension_genexpr_and_while(self) -> None:
        self.assertAccepts("s = sum(exp(v) for v in data if v > 0.0)\n")
        self.assertAccepts("k = 0\nwhile k < 3:\n    k = k + 1\n    pass\n")
        self.assertAccepts("x = 1 if a < b < c else 0\n")

    def test_rejects_unsafe_constructs(self) -> None:
        for bad in [
            "import math\n",
            "def f(x):\n    return x\n",
            "f = lambda x: x\n",
            "print(x)\n",
            "x = math.exp(1.0)\n",
            "x = __class__\n",
            "x = obs.__class__\n",
            "x = open('a')\n",
            "x = obs.get('a')\n",
            "class A:\n    pass\n",
            "with x:\n    pass\n",
            "try:\n    x = 1\nexcept:\n    x = 2\n",
            "break\n",
            "continue\n",
        ]:
            self.assertRejects(bad)

    def test_name_dfa_is_exact_match_not_prefix(self) -> None:
        self.assertRejects("x = math\n")
        self.assertRejects("x = print\n")
        self.assertRejects("x = for\n")
        self.assertAccepts("x = mathx\n")
        self.assertAccepts("x = printer\n")
        self.assertAccepts("x = prior\n")

    def test_exact_indentation(self) -> None:
        self.assertAccepts("if x:\n    y = 1\n")
        self.assertRejects("if x:\n        y = 1\n")
        self.assertRejects("if x:\n  y = 1\n")
        self.assertRejects("if x:\ny = 1\n")

    def test_two_dialects_share_one_ir(self) -> None:
        self.assertEqual(cp.POT_PYTHON_LARK, cp.render_lark(cp.build_pot_rules()))
        self.assertEqual(cp.POT_PYTHON_GBNF, cp.render_gbnf(cp.build_pot_rules()))
        self.assertTrue(cp.POT_PYTHON_GBNF.startswith("root ::= start"))
        self.assertIn("_ws ::= [ \\t]*", cp.POT_PYTHON_GBNF)


class CompactSlotTests(unittest.TestCase):
    def test_sample_roundtrip(self) -> None:
        self.assertIsNotNone(re.match(cp.S1B_COMPACT_SLOT_REGEX, SLOT_SAMPLE))
        slot = cp.parse_compact_slot(SLOT_SAMPLE)
        self.assertEqual(slot.decision, "reject")
        self.assertAlmostEqual(slot.z, -0.25)
        self.assertAlmostEqual(slot.x_query, -1.0)
        self.assertIn("z≈-0.2", slot.obs_summary)  # unicode summary is preserved
        self.assertEqual(cp.validate_compact_slot(slot), [])

    def test_lark_view_accepts_sample(self) -> None:
        self.assertTrue(recognizes(cp._s1b_rules(), SLOT_SAMPLE))

    def test_vllm_regex_variant_is_plain_and_equivalent(self) -> None:
        plain = cp.S1B_COMPACT_SLOT_REGEX_VLLM
        self.assertNotIn("(?P", plain)
        self.assertNotIn("(?:", plain)
        self.assertFalse(plain.startswith("^"))
        self.assertFalse(plain.endswith("$"))
        self.assertIsNotNone(re.fullmatch(plain, SLOT_SAMPLE))

    def test_malformed_rejected(self) -> None:
        with self.assertRaises(cp.SlotParseError):
            cp.parse_compact_slot(SLOT_SAMPLE.replace("DECISION: reject", "DECISION: maybe"))
        with self.assertRaises(cp.SlotParseError):
            cp.parse_compact_slot(SLOT_SAMPLE.rsplit("\n", 1)[0])

    def test_range_checks_that_regex_cannot_express(self) -> None:
        slot = cp.parse_compact_slot(
            SLOT_SAMPLE.replace("r=1.5", "r=2.0").replace("P_GOOD: 0.000", "P_GOOD: 1.200").replace("DECISION: reject", "DECISION: accept")
        )
        bad = cp.validate_compact_slot(slot)
        self.assertIn("R_NOT_IN_GRID", bad)
        self.assertIn("P_GOOD_OUT_OF_RANGE", bad)


class PolicyAndContractTests(unittest.TestCase):
    def test_audit_accepts_safe_program(self) -> None:
        cp.audit_pot_code(SAFE_PROGRAM)

    def test_audit_rejects_policy_violations(self) -> None:
        cases = {
            "import os\nRESULT = {}\n": "FORBIDDEN_NODE",
            "x = math.exp(1.0)\nRESULT = {}\n": "FORBIDDEN_ATTR",
            "f = lambda x: x\nRESULT = {}\n": "FORBIDDEN_NODE",
            "x = ().__class__\nRESULT = {}\n": "FORBIDDEN_ATTR",
            "print(x)\nRESULT = {}\n": "FORBIDDEN_NAME",
            "x = 1\n": "MISSING_RESULT",
            "exp = 3\nRESULT = {}\n": "FORBIDDEN_BIND",
        }
        for src, code in cases.items():
            with self.subTest(code=code):
                with self.assertRaises(cp.PotPolicyError) as ctx:
                    cp.audit_pot_code(src)
                self.assertEqual(ctx.exception.violations[0].code, code)

    def test_validate_result(self) -> None:
        self.assertEqual(cp.validate_result(GOOD_RESULT), [])
        bad = dict(GOOD_RESULT, posterior=[[0.5, 0.5]] * 20, p_good=1.2, decision="maybe")
        codes = cp.validate_result(bad)
        self.assertIn("POSTERIOR_SHAPE", codes)
        self.assertIn("P_GOOD_OUT_OF_RANGE", codes)
        self.assertIn("DECISION_INVALID", codes)

    def test_classify_failure(self) -> None:
        self.assertEqual(cp.classify_failure(SyntaxError("x")), cp.FailureKind.SYNTAX)
        self.assertEqual(cp.classify_failure(TimeoutError()), cp.FailureKind.TIMEOUT)
        self.assertEqual(cp.classify_failure(ZeroDivisionError()), cp.FailureKind.RUNTIME)
        self.assertEqual(cp.classify_failure(cp.PotScalarError()), cp.FailureKind.BAD_SCALAR)
        err = SimpleNamespace(code="FORBIDDEN_NAME")
        self.assertEqual(cp.classify_failure(err), cp.FailureKind.FORBIDDEN_NAME)  # type: ignore[arg-type]


class MaskMetricTests(unittest.TestCase):
    def _records(self, p_accept: float, p_reject: float, p_other: float = 0.1) -> list[dict]:
        return [
            {"token": "DECISION: ", "logprob": -0.01, "top_logprobs": []},
            {
                "token": "accept",
                "logprob": math.log(p_accept),
                "top_logprobs": [
                    {"token": "accept", "logprob": math.log(p_accept)},
                    {"token": " reject", "logprob": math.log(p_reject)},
                    {"token": " maybe", "logprob": math.log(p_other)},
                ],
            },
        ]

    def test_masked_decision_metrics(self) -> None:
        m = cp.masked_decision_metrics(self._records(0.6, 0.2, 0.1), "accept")
        self.assertAlmostEqual(m["c_int"], 0.75, places=4)
        self.assertAlmostEqual(m["h_dec"], 0.562335, places=4)
        self.assertTrue(m["two_way_exact"])
        self.assertAlmostEqual(m["masked_mass_lb"], 0.1, places=4)
        self.assertAlmostEqual(m["masked_mass_ub"], 0.2, places=4)

    def test_projection_metrics(self) -> None:
        pm = cp.projection_metrics({"accept": 0.6, "reject": 0.2, "maybe": 0.1}, {"accept", "reject"})
        self.assertAlmostEqual(pm["allowed_mass"], 0.888889, places=4)
        self.assertLess(pm["delta_h"], 0.0)
        self.assertAlmostEqual(pm["kl_cost_nats"], 0.117783, places=4)

    def test_summarize_and_diagnose(self) -> None:
        rows = []
        base = []
        for k in range(12):
            correct = k % 2 == 0
            rows.append({"instance_id": f"i{k}", "c_int": 0.9 if correct else 0.2, "correct": correct,
                         "h_dec": 0.3, "masked_mass_ub": 0.4, "masked_mass_lb": 0.35, "two_way_exact": True})
            base.append({"instance_id": f"i{k}", "c_int": 0.7, "correct": correct, "h_dec": 0.6})
        stats = cp.summarize_mask_diagnostics(rows, base)
        self.assertEqual(stats["n"], 12)
        self.assertAlmostEqual(stats["auroc_int"], 1.0)
        self.assertLess(stats["delta_h_dec"], 0.0)
        self.assertIn(stats["diagnosis"], {
            "mask_induced_entropy_collapse", "masked_calibration_destroyed",
            "constraint_improved_calibration", "inconclusive",
        })

    def test_diagnosis_branches(self) -> None:
        self.assertEqual(cp.diagnose_mask_distortion({"n": 2}), "insufficient_n")
        self.assertEqual(
            cp.diagnose_mask_distortion({"n": 20, "auroc_int": 0.8, "masked_mass_ub_mean": 0.4, "delta_h_dec": -0.5}),
            "mask_induced_entropy_collapse",
        )


class UExecTests(unittest.TestCase):
    def test_timing_properties(self) -> None:
        t = cp.ExecTiming(wall_ms=500.0, exec_ms=20.0, deadline_s=1.0)
        self.assertAlmostEqual(t.arrival_s, 0.52)
        self.assertAlmostEqual(t.slack_s, 0.48)
        self.assertTrue(t.on_time)

    def test_gates_pass_and_fail(self) -> None:
        good = [cp.ExecTiming(wall_ms=100, exec_ms=15.1, deadline_s=1.0) for _ in range(10)]
        out = cp.evaluate_u_exec_gates(good, baseline_u_exec=0.8, u_exec=0.8, valid_rate=0.99,
                                       accuracy=0.96, tokens_out_mean=350)
        self.assertTrue(out["pass"], out)
        bad = [cp.ExecTiming(wall_ms=2000, exec_ms=500, deadline_s=1.0) for _ in range(10)]
        out = cp.evaluate_u_exec_gates(bad, baseline_u_exec=0.8, u_exec=0.5, valid_rate=0.5,
                                       accuracy=0.5, tokens_out_mean=900)
        self.assertFalse(out["pass"])


class _Resp:
    def __init__(self, text: str, tokens_in: int = 10, tokens_out: int = 20, wall_s: float = 0.1, finish: str = "stop",
                 logprobs: tuple = ()) -> None:
        self.text = text
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.wall_s = wall_s
        self.finish_reason = finish
        self.token_logprobs = logprobs


class _FakeClient:
    def __init__(self, outputs: list[_Resp], accept_extra_body: bool = True) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict] = []
        self.accept_extra_body = accept_extra_body

    def generate(self, **kwargs):
        if "extra_body" in kwargs and not self.accept_extra_body:
            raise TypeError("generate() got an unexpected keyword argument 'extra_body'")
        self.calls.append(kwargs)
        return self.outputs.pop(0)


class _FakeSandbox:
    def __init__(self, result: dict | None = None) -> None:
        self.result = result or GOOD_RESULT
        self.calls = 0

    def run(self, source: str, *, namespace):
        cp.audit_pot_code(source)
        self.calls += 1
        return SimpleNamespace(value=self.result, exec_ms=15.1)


class RunnerTests(unittest.TestCase):
    def test_free_then_constrained_passes_grammar_only_on_emission(self) -> None:
        client = _FakeClient([
            _Resp("I will localize z from the observations, then normalize."),
            _Resp("```python\n" + SAFE_PROGRAM + "\n```"),
        ])
        runner = cp.ConstrainedPOTRunner(client, _FakeSandbox())
        out = runner.run(instance_id="i0", system_prompt="sys", task_prompt="task", namespace={"OBS": [], "QUERY_X": 0.0})
        self.assertTrue(out.valid)
        self.assertEqual(out.attempts, 1)
        self.assertEqual(out.decision, "accept")
        self.assertNotIn("extra_body", client.calls[0])       # free thought unconstrained
        self.assertIn("structured_outputs", client.calls[1]["extra_body"])  # emission constrained
        self.assertEqual(len(out.posterior), 21)

    def test_repair_after_policy_failure(self) -> None:
        client = _FakeClient([
            _Resp("draft"),
            _Resp("```python\nimport math\nRESULT = {}\n```"),
            _Resp("```python\n" + SAFE_PROGRAM + "\n```"),
        ])
        runner = cp.ConstrainedPOTRunner(client, _FakeSandbox(), cp.ConstrainedPOTConfig(max_repairs=1))
        out = runner.run(instance_id="i1", system_prompt="s", task_prompt="t", namespace={})
        self.assertTrue(out.valid)
        self.assertEqual(out.attempts, 2)
        self.assertEqual(out.failure_kinds, [cp.FailureKind.FORBIDDEN_NODE])

    def test_fails_closed_after_budget(self) -> None:
        client = _FakeClient([
            _Resp("draft"),
            _Resp("```python\nimport math\nRESULT = {}\n```"),
            _Resp("```python\nimport os\nRESULT = {}\n```"),
        ])
        runner = cp.ConstrainedPOTRunner(client, _FakeSandbox(), cp.ConstrainedPOTConfig(max_repairs=1))
        out = runner.run(instance_id="i2", system_prompt="s", task_prompt="t", namespace={})
        self.assertFalse(out.valid)
        self.assertEqual(out.decision, "reject")
        self.assertEqual(len(out.failure_kinds), 2)

    def test_free_mode_does_not_require_extra_body(self) -> None:
        client = _FakeClient([_Resp("```python\n" + SAFE_PROGRAM + "\n```")], accept_extra_body=False)
        runner = cp.ConstrainedPOTRunner(
            client, _FakeSandbox(), cp.ConstrainedPOTConfig(mode="constrained_only", grammar_kind="none")
        )
        out = runner.run(instance_id="i5", system_prompt="s", task_prompt="t", namespace={})
        self.assertTrue(out.valid)
        self.assertNotIn("extra_body", client.calls[0])

    def test_client_without_extra_body_is_rejected_loudly(self) -> None:
        client = _FakeClient([_Resp("draft"), _Resp("x = 1\nRESULT = {}\n")], accept_extra_body=False)
        runner = cp.ConstrainedPOTRunner(client, _FakeSandbox(), cp.ConstrainedPOTConfig(mode="constrained_only"))
        with self.assertRaises(RuntimeError):
            runner.run(instance_id="i3", system_prompt="s", task_prompt="t", namespace={})

    def test_dccd_drafts_best_of_k(self) -> None:
        client = _FakeClient([
            _Resp("short draft", logprobs=({"logprob": -2.0},)),
            _Resp("longer but better draft", logprobs=({"logprob": -0.1},)),
            _Resp("```python\n" + SAFE_PROGRAM + "\n```"),
        ])
        runner = cp.ConstrainedPOTRunner(client, _FakeSandbox(), cp.ConstrainedPOTConfig(mode="dccd", dccd_drafts=2))
        out = runner.run(instance_id="i4", system_prompt="s", task_prompt="t", namespace={})
        self.assertTrue(out.valid)
        self.assertEqual(sum(1 for e in out.stage_log if e["stage"] == "draft"), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
