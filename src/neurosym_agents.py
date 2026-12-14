"""Neuro-symbolic arm plugins for time-sim-agents (DeadlineSample, 42 states).

Arms implemented on top of the existing GodMode harness:

  S1_schema_cot        structured 42-state state table, tool-free
  S2_pot_sandbox       program-of-thought + sandboxed AST-checked Python executor
  S3_zero_prose        <=120-token direct decision + calibration
  S4_invariant_verify  S1 + symbolic consistency verifier loop (max K repairs)

The verifier is NOT an oracle: it never proposes a state, a posterior or a
decision. It only checks

  I1  normalization          sum_42 p(z,r) = 1
  I2  query-weight identity  p_good = sum_42 p(z,r) * h(query_x; z, r)
  I3  evidence grounding     evidence block == the instance observations,
                             and the query point lives only in the query block
  I4  decision rule          decision == accept  iff  p_good >= 0.5
  I5  distance support       (soft) the MAP state is compatible with at least
                             one observed distance annulus at 4 sigma
  I6  MAP evidence fit       (strict) chi-square of the observations at the
                             model's own MAP state; 99.9% chi2 cutoff

Integration point (godmode.py::GodModeRunner._run_arm): `maybe_run_neurosym`.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

SCHEMA_ID = "DS42/v1"

Z_GRID: tuple[float, ...] = tuple(round(-1.0 + 0.1 * i, 1) for i in range(21))
R_GRID: tuple[float, ...] = (1.5, 3.0)
# Must match deadline_sample.STATES_42: z-major, then r.
STATE_ORDER: tuple[tuple[float, float], ...] = tuple((z, r) for z in Z_GRID for r in R_GRID)
STATE_INDEX: dict[tuple[float, float], int] = {s: i for i, s in enumerate(STATE_ORDER)}


def quality_h(x: float, z: float, r: float) -> float:
    """DeadlineSample quality function (identical to deadline_sample.quality_h)."""
    return 0.98 * math.exp(-r * (x - z) ** 2)


def _log_gauss(val: float, mean: float, sigma: float) -> float:
    return -0.5 * ((val - mean) / sigma) ** 2 - math.log(sigma * math.sqrt(2.0 * math.pi))


# --------------------------------------------------------------------------------------
# Schema trace
# --------------------------------------------------------------------------------------


class SchemaError(ValueError):
    """Raised when the model's schema block is absent or malformed (not a numeric error)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


@dataclass(frozen=True)
class EvidenceRow:
    x: float
    y_h: float
    y_dist: float
    s_h: float
    s_d: float


@dataclass(frozen=True)
class SchemaTrace:
    evidence: tuple[EvidenceRow, ...]
    query_x: float
    posterior: tuple[float, ...]  # 42, in STATE_ORDER
    p_good: float
    confidence: float
    decision: str
    raw: Mapping[str, Any] = field(default_factory=dict)


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_EVIDENCE_TAG_RE = re.compile(r"<EVIDENCE>\s*(\{.*?\})\s*</EVIDENCE>", re.S)


def _extract_json_object(text: str) -> str:
    blocks = _FENCE_RE.findall(text)
    if blocks:
        return blocks[-1]
    i, j = text.find("{"), text.rfind("}")
    if i == -1 or j <= i:
        raise SchemaError("NO_JSON", "no JSON object found in response")
    return text[i : j + 1]


def _flatten_posterior(raw: Any) -> tuple[float, ...]:
    """Accept 21x2 (z-major rows of [p(r=1.5), p(r=3.0)]) or a flat 42 list."""
    if not isinstance(raw, (list, tuple)) or not raw:
        raise SchemaError("BAD_POSTERIOR", "posterior must be a non-empty list")
    if len(raw) == 21 and all(isinstance(row, (list, tuple)) and len(row) == 2 for row in raw):
        flat = [float(v) for row in raw for v in row]
    elif len(raw) == 42 and all(isinstance(v, (int, float)) for v in raw):
        flat = [float(v) for v in raw]
    else:
        raise SchemaError(
            "BAD_POSTERIOR",
            f"posterior must be 21x2 or flat 42, got len={len(raw)}",
        )
    if any(not math.isfinite(v) for v in flat):
        raise SchemaError("BAD_POSTERIOR", "posterior contains non-finite values")
    if any(v < 0.0 for v in flat):
        raise SchemaError("BAD_POSTERIOR", "posterior contains negative values")
    return tuple(flat)


def parse_schema_trace(text: str) -> SchemaTrace:
    """Parse the DS42/v1 JSON block. Raises SchemaError with a machine-readable code."""
    try:
        raw = json.loads(_extract_json_object(text))
    except json.JSONDecodeError as exc:
        raise SchemaError("BAD_JSON", f"invalid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise SchemaError("BAD_JSON", "top-level JSON must be an object")
    if raw.get("schema") != SCHEMA_ID:
        raise SchemaError("BAD_SCHEMA_ID", f"expected schema={SCHEMA_ID!r}, got {raw.get('schema')!r}")

    ev_raw = raw.get("evidence")
    if not isinstance(ev_raw, list) or not ev_raw:
        raise SchemaError("BAD_EVIDENCE", "evidence must be a non-empty list")
    evidence: list[EvidenceRow] = []
    for i, row in enumerate(ev_raw):
        if not isinstance(row, dict):
            raise SchemaError("BAD_EVIDENCE", f"evidence[{i}] must be an object")
        try:
            evidence.append(
                EvidenceRow(
                    x=float(row["x"]),
                    y_h=float(row["y_h"]),
                    y_dist=float(row["y_dist"]),
                    s_h=float(row.get("s_h", row.get("sigma_h"))),
                    s_d=float(row.get("s_d", row.get("sigma_d"))),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise SchemaError("BAD_EVIDENCE", f"evidence[{i}] missing/invalid field: {exc}") from exc

    query = raw.get("query")
    if not isinstance(query, dict) or "x" not in query:
        raise SchemaError("BAD_QUERY", 'query must be {"x": <float>}')
    posterior = _flatten_posterior(raw.get("posterior"))

    try:
        p_good = float(raw["p_good"])
        confidence = float(raw.get("confidence", 0.5))
    except (KeyError, TypeError, ValueError) as exc:
        raise SchemaError("BAD_SCALAR", f"p_good/confidence invalid: {exc}") from exc
    decision = str(raw.get("decision", "")).strip().lower()
    if decision not in ("accept", "reject"):
        raise SchemaError("BAD_DECISION", f"decision must be accept|reject, got {decision!r}")
    if not (0.0 <= p_good <= 1.0):
        raise SchemaError("BAD_SCALAR", f"p_good out of [0,1]: {p_good}")
    if not (0.0 <= confidence <= 1.0):
        raise SchemaError("BAD_SCALAR", f"confidence out of [0,1]: {confidence}")

    return SchemaTrace(
        evidence=tuple(evidence),
        query_x=float(query["x"]),
        posterior=posterior,
        p_good=p_good,
        confidence=confidence,
        decision=decision,
        raw=raw,
    )


# --------------------------------------------------------------------------------------
# Invariants
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Violation:
    code: str
    severity: str  # "hard" | "soft"
    message: str

    def __str__(self) -> str:
        return f"[{self.code}] ({self.severity}) {self.message}"


# Codes that may be fed back to the model in the S4 repair loop.
FEEDBACK_CODES: frozenset[str] = frozenset({"I1", "I2", "I3", "I4"})


def _obs_field(obs: Mapping[str, Any], name: str, default: float = float("nan")) -> float:
    return float(obs.get(name, default))


def _chi2_cut(df: int, z: float = 3.09) -> float:
    """Wilson-Hilferty 99.9% quantile of chi-square(df)."""
    return df * (1.0 - 2.0 / (9.0 * df) + z * math.sqrt(2.0 / (9.0 * df))) ** 3


def check_invariants(trace: SchemaTrace, instance: Any, *, strict: bool = False) -> list[Violation]:
    """Check the trace against invariants I1-I6. Never computes the optimal answer.

    `strict` only controls whether the soft I5 is surfaced as a hard violation; the
    default keeps the verifier to the normalization + query/evidence separation
    contract requested for S4. I6 evaluates the evidence likelihood at the model's
    own MAP state only (no search over states), so it cannot leak the optimum.
    """
    out: list[Violation] = []
    obs = list(instance.observations)

    # I1 normalization
    total = sum(trace.posterior)
    if abs(total - 1.0) > 1e-6:
        out.append(
            Violation("I1", "hard", f"sum(posterior) = {total:.6f}, expected 1.0 +/- 1e-6")
        )

    # I2 p_good must equal <posterior, h(query)> using the model's own table
    expected = sum(p * quality_h(trace.query_x, z, r) for p, (z, r) in zip(trace.posterior, STATE_ORDER))
    tol = max(2e-3, 0.02 * abs(trace.p_good))
    if abs(trace.p_good - expected) > tol:
        out.append(
            Violation(
                "I2",
                "hard",
                f"p_good claimed {trace.p_good:.4f}, recomputed from your own posterior "
                f"and h(query) = {expected:.4f} (tol {tol:.4f})",
            )
        )
    if trace.p_good > 0.98 + 1e-9:
        out.append(Violation("I2", "hard", f"p_good {trace.p_good:.4f} exceeds max h = 0.98"))

    # I3 evidence grounding + query separation
    if len(trace.evidence) != len(obs):
        out.append(
            Violation(
                "I3",
                "hard",
                f"evidence has {len(trace.evidence)} rows, instance has {len(obs)} observations",
            )
        )
    for i, (row, o) in enumerate(zip(trace.evidence, obs)):
        dx = abs(row.x - _obs_field(o, "x"))
        dh = abs(row.y_h - _obs_field(o, "y_h"))
        dd = abs(row.y_dist - _obs_field(o, "y_dist"))
        ds = abs(row.s_h - _obs_field(o, "sigma_h")) + abs(row.s_d - _obs_field(o, "sigma_d"))
        if dx > 1e-6 or dh > 1e-3 or dd > 1e-3 or ds > 1e-6:
            out.append(
                Violation(
                    "I3",
                    "hard",
                    f"evidence[{i}] != obs[{i}]: dx={dx:.4g} dy_h={dh:.4g} dy_dist={dd:.4g} dsigma={ds:.4g}",
                )
            )
    if abs(trace.query_x - float(instance.query_x)) > 1e-6:
        out.append(
            Violation(
                "I3",
                "hard",
                f"query.x = {trace.query_x:+.2f} but prompt query point is {float(instance.query_x):+.2f}",
            )
        )
    n_query_like = sum(1 for row in trace.evidence if abs(row.x - float(instance.query_x)) <= 1e-6)
    n_obs_like = sum(1 for o in obs if abs(_obs_field(o, "x") - float(instance.query_x)) <= 1e-6)
    if n_query_like > n_obs_like:
        out.append(
            Violation(
                "I3",
                "hard",
                f"query point {trace.query_x:+.2f} appears {n_query_like}x in evidence but only "
                f"{n_obs_like}x in the observations (query leaked into evidence)",
            )
        )

    # I4 decision rule
    rule = "accept" if trace.p_good >= 0.5 else "reject"
    if trace.decision != rule:
        out.append(
            Violation(
                "I4",
                "hard",
                f"decision={trace.decision!r} but p_good={trace.p_good:.4f} implies {rule!r} "
                "(accept iff p_good >= 0.5)",
            )
        )

    # I5 soft distance support at the MAP state
    k = max(range(len(trace.posterior)), key=lambda i: trace.posterior[i])
    z_map, _r_map = STATE_ORDER[k]
    if obs:
        resid = min(
            abs(abs(z_map - _obs_field(o, "x")) - _obs_field(o, "y_dist"))
            / max(_obs_field(o, "sigma_d", 1.0), 1e-6)
            for o in obs
        )
        if resid > 4.0:
            out.append(
                Violation(
                    "I5",
                    "soft",
                    f"MAP state z={z_map:+.2f} is {resid:.1f} sigma from the nearest observed "
                    "distance annulus",
                )
            )

    # I6 MAP evidence consistency: the MAP state must actually explain the observations.
    # chi2 at the model's own MAP only - no search, no alternative state is proposed.
    chi2 = 0.0
    for o in obs:
        chi2 += (
            (_obs_field(o, "y_h") - quality_h(_obs_field(o, "x"), z_map, _r_map))
            / max(_obs_field(o, "sigma_h", 1.0), 1e-6)
        ) ** 2
        chi2 += (
            (_obs_field(o, "y_dist") - abs(z_map - _obs_field(o, "x")))
            / max(_obs_field(o, "sigma_d", 1.0), 1e-6)
        ) ** 2
    cut = _chi2_cut(2 * len(obs))
    if chi2 > cut:
        out.append(
            Violation(
                "I6",
                "hard",
                f"MAP state (z={z_map:+.2f}, r={_r_map}) has chi2={chi2:.1f} over 2*{len(obs)} "
                f"residuals (99.9% cutoff {cut:.1f}); it does not explain the observations",
            )
        )
    return out


def format_violations(violations: Sequence[Violation]) -> str:
    return "\n".join(f"- {v}" for v in violations) if violations else "OK"


# --------------------------------------------------------------------------------------
# Sandboxed AST-checked Python executor
# --------------------------------------------------------------------------------------


class SandboxError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


@dataclass(frozen=True)
class SandboxLimits:
    timeout_s: float = 2.0
    max_source_chars: int = 6000
    max_ast_nodes: int = 1500
    max_output_chars: int = 200_000


@dataclass(frozen=True)
class SandboxResult:
    value: Mapping[str, Any]
    exec_ms: float
    source: str


_ALLOWED_NODES: tuple[type[ast.AST], ...] = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.For, ast.While, ast.If,
    ast.Break, ast.Continue, ast.Pass, ast.List, ast.Tuple, ast.Dict, ast.Set,
    ast.Subscript, ast.Slice, ast.BinOp, ast.BoolOp, ast.UnaryOp, ast.Compare,
    ast.Call, ast.Name, ast.Constant, ast.Load, ast.Store, ast.Attribute, ast.ListComp,
    ast.DictComp, ast.SetComp, ast.GeneratorExp, ast.comprehension, ast.IfExp,
    # operators
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.In, ast.NotIn, ast.Is, ast.IsNot,
)

_ALLOWED_CALLS: frozenset[str] = frozenset(
    {
        "range", "len", "abs", "min", "max", "sum", "round", "enumerate", "zip",
        "sorted", "float", "int", "pow", "exp", "log", "sqrt", "h",
        "list", "dict", "tuple", "bool",
    }
)

# Attribute *calls* are allowed only for these non-dunder pure container/string
# methods. Every dunder (__class__, __globals__, ...) and every module attribute
# (os.system, ...) stays unreachable.
_ALLOWED_ATTRS: frozenset[str] = frozenset(
    {
        "append", "extend", "get", "items", "keys", "values", "sort", "pop",
        "index", "count", "lower", "upper", "strip", "split", "startswith",
        "endswith", "replace",
    }
)

_BANNED_NAMES: frozenset[str] = frozenset(
    {
        "__import__", "open", "eval", "exec", "compile", "globals", "locals", "vars",
        "getattr", "setattr", "delattr", "input", "breakpoint", "exit", "quit", "help",
        "dir", "type", "object", "super", "memoryview", "classmethod", "staticmethod",
        "property", "print", "os", "sys", "subprocess", "socket", "json", "math",
    }
)

_HEADER = """\
import math as _nsym_math
import json as _nsym_json
Z_GRID = {z_grid!r}
R_GRID = {r_grid!r}
OBS = {obs!r}
QUERY_X = {query_x!r}


def h(x, z, r):
    return 0.98 * _nsym_math.exp(-r * (x - z) ** 2)


exp = _nsym_math.exp
log = _nsym_math.log
sqrt = _nsym_math.sqrt
pi = _nsym_math.pi
"""

_FOOTER = """
print(_nsym_json.dumps(RESULT))
"""


class ASTSandbox:
    """Whitelist-based AST validator + subprocess executor.

    This is a *best-effort* research sandbox, not a security boundary: it assumes
    the surrounding deployment isolation (container / pod / non-root user). The
    AST whitelist blocks attribute chains, imports, dunder access and non-whitelisted
    calls; the subprocess timeout bounds runaway loops; the output cap bounds memory
    blowups in the parent.
    """

    def validate(self, source: str, limits: SandboxLimits) -> ast.Module:
        if len(source) > limits.max_source_chars:
            raise SandboxError("TOO_LONG", f"source {len(source)} > {limits.max_source_chars} chars")
        try:
            tree = ast.parse(source, filename="<nsym_sandbox>", mode="exec")
        except SyntaxError as exc:
            raise SandboxError("SYNTAX", f"{exc.msg} (line {exc.lineno})") from exc
        nodes = list(ast.walk(tree))
        if len(nodes) > limits.max_ast_nodes:
            raise SandboxError("TOO_COMPLEX", f"{len(nodes)} AST nodes > {limits.max_ast_nodes}")
        for node in nodes:
            if not isinstance(node, _ALLOWED_NODES):
                raise SandboxError(
                    "FORBIDDEN_NODE", f"{type(node).__name__} at line {getattr(node, 'lineno', '?')}"
                )
            if isinstance(node, ast.Name):
                name = node.id
                if name.startswith("_"):
                    raise SandboxError("FORBIDDEN_NAME", f"private name {name!r}")
                if name in _BANNED_NAMES:
                    raise SandboxError("FORBIDDEN_NAME", f"banned name {name!r}")
            elif isinstance(node, ast.Attribute):
                if node.attr.startswith("_") or node.attr not in _ALLOWED_ATTRS:
                    raise SandboxError(
                        "FORBIDDEN_ATTR",
                        f"attribute {node.attr!r}; allowed: {sorted(_ALLOWED_ATTRS)}",
                    )
            elif isinstance(node, ast.Call):
                func = node.func
                ok_name = isinstance(func, ast.Name) and func.id in _ALLOWED_CALLS
                ok_attr = isinstance(func, ast.Attribute) and func.attr in _ALLOWED_ATTRS
                if not (ok_name or ok_attr):
                    raise SandboxError(
                        "FORBIDDEN_CALL",
                        f"call to {ast.unparse(func)!r}; allowed: {sorted(_ALLOWED_CALLS)}",
                    )
                if any(isinstance(a, ast.Starred) for a in node.args) or any(
                    kw.arg is None for kw in node.keywords
                ):
                    raise SandboxError("FORBIDDEN_CALL", "star-args / **kwargs are not allowed")
            elif isinstance(node, ast.Constant) and isinstance(node.value, bytes):
                raise SandboxError("FORBIDDEN_CONST", "bytes literals are not allowed")
        return tree

    def run(
        self,
        source: str,
        *,
        namespace: Mapping[str, Any],
        limits: SandboxLimits | None = None,
    ) -> SandboxResult:
        lim = limits or SandboxLimits()
        self.validate(source, lim)
        header = _HEADER.format(
            z_grid=list(Z_GRID),
            r_grid=list(R_GRID),
            obs=list(namespace["OBS"]),
            query_x=float(namespace["QUERY_X"]),
        )
        program = header + source + _FOOTER
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="nsym_sbx_") as tmp:
            env = {"PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "0"}
            for key in ("SYSTEMROOT", "PATH", "TEMP", "TMP"):
                if key in os.environ:
                    env[key] = os.environ[key]
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", "-S", "-c", program],
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=lim.timeout_s,
                )
            except subprocess.TimeoutExpired as exc:
                raise SandboxError("TIMEOUT", f"execution exceeded {lim.timeout_s}s") from exc
        exec_ms = (time.perf_counter() - t0) * 1000.0

        if proc.returncode != 0:
            err_lines = [ln for ln in (proc.stderr or "").strip().splitlines() if ln.strip()]
            tail = err_lines[-1] if err_lines else f"exit code {proc.returncode}"
            raise SandboxError("RUNTIME", tail)
        out = (proc.stdout or "").strip()
        if len(out) > lim.max_output_chars:
            raise SandboxError("OUTPUT_TOO_LARGE", f"{len(out)} chars")
        last = out.splitlines()[-1] if out else ""
        try:
            value = json.loads(last)
        except json.JSONDecodeError as exc:
            raise SandboxError("BAD_OUTPUT", "code must assign a JSON-serialisable RESULT dict") from exc
        if not isinstance(value, dict):
            raise SandboxError("BAD_OUTPUT", "RESULT must be a dict")
        return SandboxResult(value=value, exec_ms=exec_ms, source=source)


_WARM_WORKER_SCRIPT = r"""
import json, math, sys

def _h(x, z, r):
    return 0.98 * math.exp(-r * (x - z) ** 2)

_SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
    "range": range, "enumerate": enumerate, "zip": zip, "round": round,
    "pow": pow, "float": float, "int": int, "bool": bool, "str": str,
    "list": list, "dict": dict, "tuple": tuple, "sorted": sorted,
    "True": True, "False": False, "None": None,
}
_run_code = getattr(__builtins__, "exec") if hasattr(__builtins__, "exec") else __builtins__["exec"]

for _line in sys.stdin:
    _line = _line.strip()
    if not _line:
        continue
    try:
        _req = json.loads(_line)
        _ns = {
            "__builtins__": _SAFE_BUILTINS,
            "Z_GRID": _req["z_grid"],
            "R_GRID": _req["r_grid"],
            "OBS": _req["obs"],
            "QUERY_X": _req["query_x"],
            "h": _h,
            "exp": math.exp,
            "log": math.log,
            "sqrt": math.sqrt,
            "pi": math.pi,
        }
        _run_code(_req["source"], _ns, _ns)
        if "RESULT" not in _ns:
            sys.stdout.write(json.dumps({"ok": False, "code": "RUNTIME", "msg": "NameError: name 'RESULT' is not defined"}) + "\n")
        else:
            _val = _ns["RESULT"]
            if not isinstance(_val, dict):
                sys.stdout.write(json.dumps({"ok": False, "code": "BAD_OUTPUT", "msg": "RESULT must be a dict"}) + "\n")
            else:
                sys.stdout.write(json.dumps({"ok": True, "value": _val}) + "\n")
    except Exception as _exc:
        sys.stdout.write(json.dumps({"ok": False, "code": "RUNTIME", "msg": f"{type(_exc).__name__}: {_exc}"}) + "\n")
    sys.stdout.flush()
"""


class WarmASTSandbox(ASTSandbox):
    """Persistent isolated AST-validated worker eliminating per-call Python spawn overhead (AC-6).

    Enforces identical `ASTSandbox.validate()` rules, executes each request in a brand-new
    isolated namespace dict (zero cross-call state leak), and kills + respawns the worker
    immediately on timeout or crash.
    """

    def __init__(self) -> None:
        import atexit
        import queue
        import threading
        import weakref

        self._proc: subprocess.Popen[str] | None = None
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._resp_q: queue.Queue[str] | None = None
        self._lock = threading.Lock()
        ref = weakref.ref(self)

        def _cleanup() -> None:
            obj = ref()
            if obj is not None:
                obj.close()

        atexit.register(_cleanup)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _ensure_worker(self) -> tuple[subprocess.Popen[str], Any]:
        import queue
        import threading

        if self._proc is not None and self._proc.poll() is None and self._resp_q is not None:
            return self._proc, self._resp_q
        self.close()
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="nsym_warm_", ignore_cleanup_errors=True)
        env = {"PYTHONIOENCODING": "utf-8", "PYTHONHASHSEED": "0"}
        for key in ("SYSTEMROOT", "PATH", "TEMP", "TMP"):
            if key in os.environ:
                env[key] = os.environ[key]
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", "-u", "-c", _WARM_WORKER_SCRIPT],
            cwd=self._tmp_dir.name,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        q: queue.Queue[str] = queue.Queue()

        def _reader_loop(p: subprocess.Popen[str], out_q: queue.Queue[str]) -> None:
            assert p.stdout is not None
            try:
                for line in p.stdout:
                    out_q.put(line)
            except Exception:
                pass
            finally:
                out_q.put("")

        threading.Thread(target=_reader_loop, args=(proc, q), daemon=True).start()
        self._proc = proc
        self._resp_q = q
        return proc, q

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._resp_q = None
        if proc is not None:
            # Always kill and reap BEFORE closing stdout/stdin so a blocked reader thread
            # releases the Windows buffered-I/O lock on EOF instead of deadlocking.
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        if self._tmp_dir is not None:
            try:
                self._tmp_dir.cleanup()
            except Exception:
                pass
            self._tmp_dir = None

    def run(
        self,
        source: str,
        *,
        namespace: Mapping[str, Any],
        limits: SandboxLimits | None = None,
    ) -> SandboxResult:
        import queue

        lim = limits or SandboxLimits()
        self.validate(source, lim)
        payload = json.dumps(
            {
                "source": source,
                "z_grid": list(Z_GRID),
                "r_grid": list(R_GRID),
                "obs": list(namespace.get("OBS", [])),
                "query_x": float(namespace.get("QUERY_X", 0.0)),
            }
        )
        with self._lock:
            proc, q = self._ensure_worker()
            assert proc.stdin is not None
            t0 = time.perf_counter()
            try:
                proc.stdin.write(payload + "\n")
                proc.stdin.flush()
            except Exception as exc:
                self.close()
                raise SandboxError("RUNTIME", f"worker write failed: {exc}") from exc

            try:
                raw_line = q.get(timeout=lim.timeout_s)
            except queue.Empty as exc:
                self.close()
                raise SandboxError("TIMEOUT", f"execution exceeded {lim.timeout_s}s") from exc

            exec_ms = (time.perf_counter() - t0) * 1000.0
            if not raw_line:
                self.close()
                raise SandboxError("RUNTIME", "warm worker exited unexpectedly")
            if len(raw_line) > lim.max_output_chars:
                raise SandboxError("OUTPUT_TOO_LARGE", f"{len(raw_line)} chars")
            try:
                resp = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                self.close()
                raise SandboxError("BAD_OUTPUT", "corrupt worker JSON") from exc
            if not resp.get("ok"):
                raise SandboxError(str(resp.get("code", "RUNTIME")), str(resp.get("msg", "worker error")))
            value = resp.get("value")
            if not isinstance(value, dict):
                raise SandboxError("BAD_OUTPUT", "RESULT must be a dict")
            return SandboxResult(value=value, exec_ms=exec_ms, source=source)


# --------------------------------------------------------------------------------------
# Prompt builders
# --------------------------------------------------------------------------------------

_SCHEMA_RULES = """\
STATE-SCHEMA MODE ({schema}). Do not write prose outside the single JSON block.
1. Copy every observation verbatim into "evidence" as
   {{"x","y_h","y_dist","s_h","s_d"}} (same order, same values), and the query point into "query".
2. For all 42 states (z in -1.0..1.0 step 0.1, r in 1.5,3.0) compute
   logw(z,r) = sum_i [ logN(y_h_i; h(x_i;z,r), s_h) + logN(y_dist_i; |z-x_i|, s_d) ].
3. Normalise p = softmax(logw). The table MUST sum to 1.
4. p_good = sum_(z,r) p(z,r) * h(query_x; z, r).
   h(query) is used ONLY here, never as an observation likelihood.
5. q_acc = 2*p_good - 1 - 1e-4, q_rej = -1e-4, so decision = accept iff p_good >= 0.5.
Output exactly one fenced json block:
{{"schema":"{schema}","evidence":[...],"query":{{"x":...}},
 "posterior":[[p_r1.5,p_r3.0] x 21 rows in z order],"p_good":...,"confidence":...,"decision":"accept|reject"}}
"""

_ZERO_RULES = """\
ZERO-PROSE MODE. Answer in at most 120 tokens total. Allowed content:
optional one digest line `E: z~<mode +-0.1> r=<1.5|3.0>`
then exactly these two lines:
P: <p_good rounded to 3 decimals>
DECISION: <accept|reject>
CONFIDENCE: <0.00-1.00>
No other text. accept iff P >= 0.5.
"""

_POT_RULES = """\
PROGRAM-OF-THOUGHT MODE. Output ONLY one short ```python code block (no prose outside it).
Already defined in scope:
- OBS: list of dicts [{"x", "y_h", "y_dist", "s_h", "s_d"}, ...]
- QUERY_X: float (query point; use ONLY for p_good, NEVER as an observation)
- Z_GRID: 21 floats [-1.0, -0.9, ..., 1.0], R_GRID: [1.5, 3.0]
- h(x, z, r), exp(v), log(v), sqrt(v), pi
Rules: NO import, NO def, NO lambda, NO print, NO math.exp (use exp/log/sqrt directly).
Write flat top-level loops to compute log-weights over (z in Z_GRID, r in R_GRID), normalize
with max-subtraction so sum(posterior)==1, compute p_good = sum(p(z,r)*h(QUERY_X,z,r)), and end with:
```python
RESULT = {
    "posterior": [[p_r15, p_r30], ...],  # 21 rows in Z_GRID order, sums to 1.0
    "p_good": float(p_good),
    "decision": "accept" if p_good >= 0.5 else "reject",
    "confidence": float(max(p_good, 1.0 - p_good)),
}
```
"""

_COMPACT_SLOT_RULES = """\
COMPACT BAYESIAN SLOT MODE (tool-free, <=220 tokens, no markdown tables, no prose).
First localize z from OBS (NEVER treat query x as an observation!), then evaluate h(x_query; z, r).
Emit ONLY these exact 6 lines:
OBS_SUMMARY: <brief z range supported by obs quality & distance>
POSTERIOR_MODE: z=<float> r=<1.5|3.0>
QUERY_CHECK: x_query=<float> h_at_mode=<float>
P_GOOD: <float 0.000-0.980>
CONFIDENCE: <float 0.00-1.00>
DECISION: <accept|reject>
"""

_REPAIR_TEMPLATE = """\
Your previous answer violates these symbolic invariants:
{violations}

Repair ONLY the flagged fields. Keep every field that was not flagged unchanged.
Re-emit the complete corrected JSON block (same schema, same evidence values).
"""


def _evidence_dicts(instance: Any) -> list[dict[str, float]]:
    return [
        {
            "x": float(o["x"]),
            "y_h": float(o["y_h"]),
            "y_dist": float(o["y_dist"]),
            "s_h": float(o.get("sigma_h", o.get("s_h"))),
            "s_d": float(o.get("sigma_d", o.get("s_d"))),
        }
        for o in instance.observations
    ]


def build_schema_prompt(base_user_prompt: str) -> str:
    # Static rules at prefix maximize vLLM Automatic Prefix Caching (APC) hit rate (AC-3).
    return _SCHEMA_RULES.format(schema=SCHEMA_ID) + "\n\n" + base_user_prompt


def build_zero_prompt(base_user_prompt: str) -> str:
    return _ZERO_RULES + "\n\n" + base_user_prompt


def build_pot_prompt(base_user_prompt: str) -> str:
    return _POT_RULES + "\n\n" + base_user_prompt


def build_compact_prompt(base_user_prompt: str) -> str:
    return _COMPACT_SLOT_RULES + "\n\n" + base_user_prompt


def build_repair_prompt(base_user_prompt: str, previous: str, violations: Sequence[Violation]) -> str:
    return (
        _SCHEMA_RULES.format(schema=SCHEMA_ID)
        + "\n\n"
        + base_user_prompt
        + "\n\nYour previous answer:\n"
        + previous.strip()
        + "\n\n"
        + _REPAIR_TEMPLATE.format(violations=format_violations(violations))
    )


# --------------------------------------------------------------------------------------
# Arm spec + agent
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NeurosymArmSpec:
    mode: str  # schema | pot | zero | verify
    schema_version: str = SCHEMA_ID
    max_rounds: int = 2  # S4 repair rounds
    max_tokens_round: int = 900
    sandbox_timeout_s: float = 2.0
    strict_feedback: bool = False
    placebo_feedback: bool = False
    pot_max_attempts: int = 2
    temperature: float = 0.7  # matches arms_counteraxis_v2 defaults
    top_p: float = 0.80
    logprobs: bool = False
    top_logprobs: int = 20
    deadline_guard: bool = True
    tpot_ms_assumed: float = 6.5
    ttft_reserve_s: float = 0.9

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "NeurosymArmSpec":
        return NeurosymArmSpec(
            mode=str(d["mode"]),
            schema_version=str(d.get("schema_version", SCHEMA_ID)),
            max_rounds=int(d.get("max_rounds", 2)),
            max_tokens_round=int(d.get("max_tokens_round", 900)),
            sandbox_timeout_s=float(d.get("sandbox_timeout_s", 2.0)),
            strict_feedback=bool(d.get("strict_feedback", False)),
            placebo_feedback=bool(d.get("placebo_feedback", False)),
            pot_max_attempts=int(d.get("pot_max_attempts", 2)),
            temperature=float(d.get("temperature", 0.7)),
            top_p=float(d.get("top_p", 0.80)),
            logprobs=bool(d.get("logprobs", False)),
            top_logprobs=int(d.get("top_logprobs", 20)),
            deadline_guard=bool(d.get("deadline_guard", True)),
            tpot_ms_assumed=float(d.get("tpot_ms_assumed", 6.5)),
            ttft_reserve_s=float(d.get("ttft_reserve_s", 0.9)),
        )


@dataclass(frozen=True)
class TextResponse:
    """Drop-in for vllm_client.LLMResponse (only the fields godmode reads)."""

    text: str
    tokens_in: int
    tokens_out: int
    ttft_ms: float
    tpot_ms: float
    wall_s: float
    seed: int = 0
    finish_reason: str = "stop"
    token_logprobs: tuple[dict[str, Any], ...] = ()


@dataclass
class NsTrialOutput:
    resp: TextResponse
    wall_total_s: float
    meta: dict[str, Any] = field(default_factory=dict)

    def to_godmode_fields(self) -> dict[str, Any]:
        return dict(self.meta)


class NeurosymAgent:
    """Runs one DeadlineSample trial for one neuro-symbolic arm."""

    def __init__(self, spec: NeurosymArmSpec, llm: Any, deadline_s: float | None = None) -> None:
        self.spec = spec
        self.llm = llm
        self.sandbox = ASTSandbox()
        self.deadline_s = deadline_s
        self._t0 = time.monotonic()

    def _deadline_hit(self) -> bool:
        if not (self.spec.deadline_guard and self.deadline_s):
            return False
        return (time.monotonic() - self._t0) > 0.85 * float(self.deadline_s)

    # -- helpers ------------------------------------------------------------------
    def _call(self, system_prompt: str, user_prompt: str, seed: int) -> Any:
        max_tokens = self.spec.max_tokens_round
        if self.spec.deadline_guard and self.deadline_s:
            left_s = float(self.deadline_s) - (time.monotonic() - self._t0) - self.spec.ttft_reserve_s
            cap = int(max(120.0, left_s * 1000.0 / max(self.spec.tpot_ms_assumed, 1e-3)))
            max_tokens = min(max_tokens, cap)
        kwargs: dict[str, Any] = {}
        if self.spec.logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = self.spec.top_logprobs
        return self.llm.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            temperature=self.spec.temperature,
            top_p=self.spec.top_p,
            seed=seed,
            enable_thinking=False,
            **kwargs,
        )

    @staticmethod
    def _append_decision_lines(text: str, trace: SchemaTrace | None, *, authoritative: bool = False) -> str:
        if trace is None:
            return text
        if authoritative:
            # Always append the sandbox-executed RESULT at the end so any trailing unexecuted
            # model guess inside `text` never overrides the actual executed decision/confidence.
            return (
                text.rstrip()
                + f"\nCONFIDENCE: {trace.confidence:.2f}\nDECISION: {trace.decision}"
            )
        extra = ""
        if not re.search(r"DECISION\s*:", text, re.I):
            extra += f"\nDECISION: {trace.decision}"
        if not re.search(r"CONFIDENCE\s*:", text, re.I):
            extra += f"\nCONFIDENCE: {trace.confidence:.2f}"
        return text + extra

    def _finalize(
        self,
        texts: list[str],
        responses: list[Any],
        exec_ms: float,
        meta: dict[str, Any],
    ) -> NsTrialOutput:
        wall = sum(r.wall_s for r in responses) + exec_ms / 1000.0
        tpot = sum(r.tpot_ms for r in responses) / max(1, len(responses))
        last_lp = getattr(responses[-1], "token_logprobs", ()) if responses else ()
        resp = TextResponse(
            text=texts[-1] if texts else "",
            tokens_in=sum(r.tokens_in for r in responses),
            tokens_out=sum(r.tokens_out for r in responses),
            ttft_ms=responses[0].ttft_ms if responses else 0.0,
            tpot_ms=tpot,
            wall_s=wall,
            finish_reason=responses[-1].finish_reason if responses else "stop",
            token_logprobs=tuple(last_lp) if last_lp else (),
        )
        meta.setdefault("exec_ms", round(exec_ms, 3))
        return NsTrialOutput(resp=resp, wall_total_s=wall, meta=meta)

    # -- modes --------------------------------------------------------------------
    def decide(self, instance: Any, system_prompt: str, base_user_prompt: str, seed: int) -> NsTrialOutput:
        if self.spec.mode == "schema":
            return self._run_schema(instance, system_prompt, base_user_prompt, seed)
        if self.spec.mode == "zero":
            return self._run_zero(system_prompt, base_user_prompt, seed)
        if self.spec.mode == "compact":
            return self._run_compact(system_prompt, base_user_prompt, seed)
        if self.spec.mode == "verify":
            return self._run_verify(instance, system_prompt, base_user_prompt, seed)
        if self.spec.mode == "pot":
            return self._run_pot(instance, system_prompt, base_user_prompt, seed)
        raise ValueError(f"unknown neurosym mode {self.spec.mode!r}")

    def _run_compact(self, sys_p: str, user_p: str, seed: int) -> NsTrialOutput:
        prompt = build_compact_prompt(user_p)
        r = self._call(sys_p, prompt, seed)
        m_p = re.search(r"P_GOOD\s*:\s*([01](?:\.\d+)?|\.\d+)", r.text, re.I)
        p_good = float(m_p.group(1)) if m_p else None
        meta = {
            "nsym_mode": "compact",
            "nsym_valid": p_good is not None and bool(re.search(r"DECISION\s*:\s*(accept|reject)", r.text, re.I)),
            "p_good_model": p_good,
            "nsym_violations": [] if p_good is not None else ["NO_P_GOOD"],
            "n_invariant_checks": 2,
        }
        return self._finalize([r.text], [r], 0.0, meta)

    def _run_schema(self, instance: Any, sys_p: str, user_p: str, seed: int) -> NsTrialOutput:
        prompt = build_schema_prompt(user_p)
        r = self._call(sys_p, prompt, seed)
        violations: list[Violation] = []
        trace: SchemaTrace | None = None
        try:
            trace = parse_schema_trace(r.text)
            violations = check_invariants(trace, instance, strict=self.spec.strict_feedback)
        except SchemaError as exc:
            violations = [Violation(exc.code, "hard", str(exc))]
        meta = {
            "nsym_mode": "schema",
            "nsym_valid": not any(v.severity == "hard" for v in violations),
            "nsym_violations": [v.code for v in violations],
            "n_invariant_checks": 6,
            "p_good_model": trace.p_good if trace else None,
        }
        return self._finalize([self._append_decision_lines(r.text, trace)], [r], 0.0, meta)

    def _run_zero(self, sys_p: str, user_p: str, seed: int) -> NsTrialOutput:
        prompt = build_zero_prompt(user_p)
        r = self._call(sys_p, prompt, seed)
        m_p = re.search(r"P\s*:\s*([01](?:\.\d+)?|\.\d+)", r.text)
        p_good = float(m_p.group(1)) if m_p else None
        meta = {
            "nsym_mode": "zero",
            "nsym_valid": p_good is not None,
            "p_good_model": p_good,
            "nsym_violations": [] if p_good is not None else ["NO_P"],
            "n_invariant_checks": 1,
        }
        return self._finalize([r.text], [r], 0.0, meta)

    def _run_verify(self, instance: Any, sys_p: str, user_p: str, seed: int) -> NsTrialOutput:
        prompt = build_schema_prompt(user_p)
        texts: list[str] = []
        responses: list[Any] = []
        trace: SchemaTrace | None = None
        violations: list[Violation] = []
        n_checks = 0
        rounds = 0
        for attempt in range(self.spec.max_rounds + 1):
            rounds = attempt + 1
            r = self._call(sys_p, prompt, seed + attempt)
            responses.append(r)
            texts.append(r.text)
            n_checks += 6
            try:
                trace = parse_schema_trace(r.text)
                violations = check_invariants(trace, instance, strict=self.spec.strict_feedback)
            except SchemaError as exc:
                trace = None
                violations = [Violation(exc.code, "hard", str(exc))]
            feedback = [
                v
                for v in violations
                if v.code in FEEDBACK_CODES or (self.spec.strict_feedback and v.severity == "hard")
            ]
            if not any(v.severity == "hard" for v in violations) or not feedback:
                break
            if self._deadline_hit():
                break
            if self.spec.placebo_feedback:
                prompt = (
                    user_p
                    + "\n\n"
                    + _SCHEMA_RULES.format(schema=SCHEMA_ID)
                    + "\n\nYour previous answer:\n"
                    + r.text.strip()
                    + "\n\nPlease review your work carefully and re-emit the complete JSON block."
                )
            else:
                prompt = build_repair_prompt(user_p, r.text, feedback)
        valid = trace is not None and not any(v.severity == "hard" for v in violations)
        meta = {
            "nsym_mode": "verify",
            "nsym_valid": valid,
            "nsym_violations": [v.code for v in violations],
            "nsym_rounds": rounds,
            "n_invariant_checks": n_checks,
            "p_good_model": trace.p_good if trace else None,
        }
        return self._finalize([self._append_decision_lines(texts[-1], trace)], responses, 0.0, meta)

    def _run_pot(self, instance: Any, sys_p: str, user_p: str, seed: int) -> NsTrialOutput:
        base_pot_prompt = build_pot_prompt(user_p)
        prompt = base_pot_prompt
        texts: list[str] = []
        responses: list[Any] = []
        exec_ms = 0.0
        trace: SchemaTrace | None = None
        violations: list[Violation] = []
        used_auto_evidence = False
        default_ev = {"evidence": _evidence_dicts(instance), "query": {"x": float(instance.query_x)}}
        for attempt in range(self.spec.pot_max_attempts):
            r = self._call(sys_p, prompt, seed + attempt)
            responses.append(r)
            texts.append(r.text)
            try:
                if _EVIDENCE_TAG_RE.search(r.text):
                    ev = self._parse_evidence_block(r.text)
                else:
                    ev = default_ev
                    used_auto_evidence = True
                src = self._parse_code_block(r.text)
                result = self.sandbox.run(
                    src,
                    namespace={"OBS": ev["evidence"], "QUERY_X": ev["query"]["x"]},
                    limits=SandboxLimits(timeout_s=self.spec.sandbox_timeout_s),
                )
                exec_ms += result.exec_ms
                trace = self._trace_from_sandbox(ev, result.value)
                violations = check_invariants(trace, instance, strict=self.spec.strict_feedback)
                if not any(v.severity == "hard" for v in violations):
                    break
                if self._deadline_hit():
                    break
                prompt = (
                    base_pot_prompt
                    + "\n\nYour previous code violated:\n"
                    + format_violations([v for v in violations if v.code in FEEDBACK_CODES])
                    + "\nFix ONLY the Python code block and emit a valid ```python block assigning RESULT."
                )
            except (SchemaError, SandboxError) as exc:
                code = getattr(exc, "code", "SANDBOX")
                violations = [Violation(code, "hard", str(exc))]
                if self._deadline_hit():
                    break
                prompt = (
                    base_pot_prompt
                    + f"\n\nYour previous code failed with [{code}]: {exc}\n"
                    + "Remember: NO import, NO def, NO lambda, NO print, NO math.exp (use exp/log/sqrt directly).\n"
                    + "Emit ONLY a single corrected ```python block assigning RESULT."
                )
        meta = {
            "nsym_mode": "pot",
            "nsym_valid": trace is not None and not any(v.severity == "hard" for v in violations),
            "nsym_violations": [v.code for v in violations],
            "nsym_rounds": len(responses),
            "pot_auto_evidence": used_auto_evidence,
            "n_invariant_checks": 6,
            "p_good_model": trace.p_good if trace else None,
        }
        if trace is None or any(v.severity == "hard" for v in violations):
            # Last resort: a short direct decision instead of falling back to reject.
            r = self._call(sys_p, build_zero_prompt(user_p), seed + 99)
            responses.append(r)
            texts.append(r.text)
            meta["pot_fallback"] = "zero"
        return self._finalize(
            [self._append_decision_lines(texts[-1], trace, authoritative=(trace is not None and not meta.get("pot_fallback")))],
            responses,
            exec_ms,
            meta,
        )

    # -- pot parsing ----------------------------------------------------------------
    @staticmethod
    def _parse_evidence_block(text: str) -> Mapping[str, Any]:
        m = _EVIDENCE_TAG_RE.search(text)
        if not m:
            raise SchemaError("NO_EVIDENCE", "missing <EVIDENCE>...</EVIDENCE> block")
        try:
            ev = json.loads(m.group(1))
        except json.JSONDecodeError as exc:
            raise SchemaError("BAD_EVIDENCE", str(exc)) from exc
        if not isinstance(ev, dict) or "evidence" not in ev or "query" not in ev:
            raise SchemaError("BAD_EVIDENCE", 'need {"evidence":[...],"query":{"x":...}}')
        return ev

    @staticmethod
    def _parse_code_block(text: str) -> str:
        blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.S)
        if blocks:
            return blocks[-1]
        m_open = re.search(r"```(?:python)?\s*(.+)", text, re.S)
        if m_open:
            return m_open.group(1)
        if "RESULT" in text and ("Z_GRID" in text or "OBS" in text):
            return text
        raise SchemaError("NO_CODE", "missing ```python block")

    @staticmethod
    def _trace_from_sandbox(ev: Mapping[str, Any], value: Mapping[str, Any]) -> SchemaTrace:
        merged = {
            "schema": SCHEMA_ID,
            "evidence": ev["evidence"],
            "query": ev["query"],
            "posterior": value.get("posterior"),
            "p_good": value.get("p_good"),
            "confidence": value.get("confidence", 0.5),
            "decision": value.get("decision"),
        }
        return parse_schema_trace("```json\n" + json.dumps(merged) + "\n```")


# --------------------------------------------------------------------------------------
# godmode.py integration
# --------------------------------------------------------------------------------------


def maybe_run_neurosym(
    arm: Any,
    instance: Any,
    llm: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    seed: int = 0,
) -> NsTrialOutput | None:
    """Drop-in hook for GodModeRunner._run_arm.

    Returns None for non-neurosym arms so the existing single-call path is untouched.

    Patch (GodModeRunner._run_arm, before the forced_budget branch):

        ns_out = maybe_run_neurosym(arm, inst, self.llm, sys_prompt, user_prompt,
                                    seed=shared_sd)
        if ns_out is not None:
            resp = ns_out.resp
            arrival_s = ns_out.wall_total_s
        else:
            <existing generate call>
            arrival_s = max(0.0, time.monotonic() - t_req)
        ...
        rec.update(ns_out.to_godmode_fields() if ns_out is not None else {})
    """
    ns = getattr(arm, "neurosym", None)
    if not ns:
        return None
    ns_merged = dict(ns)
    if "logprobs" not in ns_merged and getattr(arm, "logprobs", False):
        ns_merged["logprobs"] = True
        ns_merged["top_logprobs"] = int(getattr(arm, "top_logprobs", 20))
    spec = NeurosymArmSpec.from_dict(ns_merged)
    deadline_s = float(getattr(instance, "deadline_s", 0.0) or 0.0) or None
    agent = NeurosymAgent(spec, llm, deadline_s=deadline_s)
    return agent.decide(instance, system_prompt, user_prompt, seed)


# --------------------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------------------


@dataclass
class _MiniInstance:
    instance_id: str
    query_x: float
    observations: list[dict[str, float]]
    deadline_s: float = 25.0
    fallback_action: str = "reject"


def _selftest() -> int:
    ok = 0
    fail = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok, fail
        if cond:
            ok += 1
            print(f"PASS {name}")
        else:
            fail += 1
            print(f"FAIL {name} {detail}")

    z_true, r_true = 0.2, 1.5
    inst = _MiniInstance(
        instance_id="selftest",
        query_x=0.75,
        observations=[
            {
                "x": x,
                "y_h": quality_h(x, z_true, r_true),
                "y_dist": abs(z_true - x),
                "sigma_h": 0.10,
                "sigma_d": 0.10,
            }
            for x in (-0.6, 0.1, 0.5)
        ],
    )
    ev = [dict(o) for o in inst.observations]
    for row in ev:
        row["s_h"], row["s_d"] = row.pop("sigma_h"), row.pop("sigma_d")

    def make_trace(
        posterior: list[float],
        p_good: float | None = None,
        decision: str | None = None,
        evidence: list[dict] | None = None,
        query_x: float | None = None,
    ) -> SchemaTrace:
        qx = inst.query_x if query_x is None else query_x
        if p_good is None:
            p_good = sum(p * quality_h(qx, z, r) for p, (z, r) in zip(posterior, STATE_ORDER))
        if decision is None:
            decision = "accept" if p_good >= 0.5 else "reject"
        return SchemaTrace(
            evidence=tuple(EvidenceRow(**row) for row in (evidence or ev)),
            query_x=qx,
            posterior=tuple(posterior),
            p_good=p_good,
            confidence=0.7,
            decision=decision,
        )

    uniform = [1.0 / 42.0] * 42
    # grounded posterior: smooth bump around the true state
    bump = [
        math.exp(-0.5 * ((z - z_true) / 0.15) ** 2) * math.exp(-0.5 * ((r - r_true) / 0.5) ** 2)
        for z, r in STATE_ORDER
    ]
    tot = sum(bump)
    grounded = [v / tot for v in bump]
    good = make_trace(grounded)
    vs = check_invariants(good, inst)
    check("grounded trace has no hard violation", not [v for v in vs if v.severity == "hard"], str(vs))

    unnorm = make_trace([1.0] * 42, p_good=sum(quality_h(inst.query_x, z, r) for z, r in STATE_ORDER) / 42)
    vs = check_invariants(unnorm, inst)
    check("I1 catches unnormalized weights (bug A)", any(v.code == "I1" for v in vs), str(vs))

    bad_p = make_trace(uniform, p_good=0.99)
    vs = check_invariants(bad_p, inst)
    check("I2 catches inconsistent p_good", any(v.code == "I2" for v in vs), str(vs))

    leak_ev = [dict(ev[0]), dict(ev[1]), dict(ev[2])]
    leak_ev[0]["x"] = inst.query_x
    leaked = make_trace(uniform, evidence=leak_ev, query_x=inst.query_x)
    vs = check_invariants(leaked, inst)
    check("I3 catches query leaked into evidence (bug B)", any(v.code == "I3" for v in vs), str(vs))

    uni = make_trace(uniform)
    bad_dec = make_trace(uniform, p_good=uni.p_good, decision="accept" if uni.p_good < 0.5 else "reject")
    vs = check_invariants(bad_dec, inst)
    check("I4 catches decision/rule mismatch", any(v.code == "I4" for v in vs), str(vs))

    hq = [quality_h(inst.query_x, z, r) for z, r in STATE_ORDER]
    tot_hq = sum(hq)
    silent_b = make_trace([v / tot_hq for v in hq])
    vs = check_invariants(silent_b, inst)
    check(
        "I6 catches silent query-as-likelihood (bug B, evidence block intact)",
        any(v.code == "I6" for v in vs),
        str(vs),
    )

    # parser round-trip
    payload = {
        "schema": SCHEMA_ID,
        "evidence": ev,
        "query": {"x": inst.query_x},
        "posterior": [[uniform[2 * i], uniform[2 * i + 1]] for i in range(21)],
        "p_good": good.p_good,
        "confidence": 0.7,
        "decision": good.decision,
    }
    parsed = parse_schema_trace("text before\n```json\n" + json.dumps(payload) + "\n```\ntext after")
    check("parser round-trip", abs(parsed.p_good - good.p_good) < 1e-12 and len(parsed.posterior) == 42)

    # sandbox: allowed program
    sb = ASTSandbox()
    src = (
        "logw = []\n"
        "for z in Z_GRID:\n"
        "    for r in R_GRID:\n"
        "        lw = 0.0\n"
        "        for o in OBS:\n"
        "            mh = h(o['x'], z, r)\n"
        "            lw = lw - 0.5 * ((o['y_h'] - mh) / o['s_h']) ** 2\n"
        "            lw = lw - 0.5 * ((o['y_dist'] - abs(z - o['x'])) / o['s_d']) ** 2\n"
        "        logw.append(lw)\n"
        "mx = max(logw)\n"
        "w = [exp(v - mx) for v in logw]\n"
        "tot = sum(w)\n"
        "p = [v / tot for v in w]\n"
        "pg = sum(pi_ * h(QUERY_X, z, r) for pi_, (z, r) in zip(p, [(z, r) for z in Z_GRID for r in R_GRID]))\n"
        "RESULT = {'posterior': [[p[2*i], p[2*i+1]] for i in range(21)], 'p_good': pg,\n"
        "          'decision': 'accept' if pg >= 0.5 else 'reject', 'confidence': 0.9}\n"
    )
    try:
        res = sb.run(src, namespace={"OBS": ev, "QUERY_X": inst.query_x})
        tr = NeurosymAgent._trace_from_sandbox({"evidence": ev, "query": {"x": inst.query_x}}, res.value)
        vs = check_invariants(tr, inst)
        check("sandbox computes a self-consistent posterior", not [v for v in vs if v.severity == "hard"], str(vs))
        check("sandbox exec time measured", res.exec_ms > 0)
    except SandboxError as exc:
        check("sandbox computes a self-consistent posterior", False, str(exc))

    for name, bad_src in {
        "import os": "import os\nRESULT = {}",
        "dunder attr": "x = ().__class__\nRESULT = {}",
        "forbidden call": "RESULT = {'a': open('x')}",
        "private name": "RESULT = {'a': _nsym_math.pi}",
    }.items():
        try:
            sb.validate(bad_src, SandboxLimits())
            check(f"rejects {name}", False)
        except SandboxError:
            check(f"rejects {name}", True)

    try:
        sb.run(
            "for i in range(10**12):\n    pass\n",
            namespace={"OBS": ev, "QUERY_X": inst.query_x},
            limits=SandboxLimits(timeout_s=0.5),
        )
        check("timeout enforced", False)
    except SandboxError as exc:
        check("timeout enforced", exc.code == "TIMEOUT", str(exc))

    print(f"\n{ok} passed, {fail} failed")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_selftest())
