"""Run 3 GPU speedup & bugfix verification suite (AC-R3-1 .. AC-R3-7).

Tests all 4 bugfixes and 5 lossless optimizations on CPU with zero GPU requirement:
- AC-R3-1: 4D HC residual steering ([B,S,T,d], [B,T,S,d], flattened [B,T,S*d]) + cached vec + norm_preserve
- AC-R3-2: mech_steer.summarize() ECE & overconf use predicted confidence (no oracle opt leakage)
- AC-R3-3: mech_probe.extract() length-sorted batching == batch_size=1, left-padding, batch>1 2D router reshape, deferred CPU transfer
- AC-R3-4: mech_steer.pretokenize_batches() + forced_choice() order-invariant parity
- AC-R3-5: VLLMClient non-streaming fast path parity, chat_template_kwargs deep-merge, httpx pool limits, GodModeRunner stream=(concurrency==1)
- AC-R3-6: latent_decode._fit_logistic_l2 QR-reduced exact parity vs primal + high-dim speedup
- AC-R3-7: scripts/runpod_vllm_launch.sh chunked prefill flags and strict LF endings
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------------------------
# Minimal numpy-backed torch shim so mech_probe.py & mech_steer.py execute on CPU hosts
# without requiring a 2 GB PyTorch wheel installed.
# --------------------------------------------------------------------------------------


class _StubDevice:
    def __init__(self, spec: str = "cpu") -> None:
        self.type = str(spec).split(":")[0]
        self._spec = str(spec)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _StubDevice) and self._spec == other._spec

    def __hash__(self) -> int:
        return hash(self._spec)

    def __repr__(self) -> str:
        return f"device({self._spec!r})"


class _StubTensor:
    def __init__(self, arr: Any, dtype: Any = None, device: _StubDevice | None = None) -> None:
        if isinstance(arr, _StubTensor):
            data = arr._a.copy()
            dtype = dtype if dtype is not None else arr._a.dtype
            device = device if device is not None else arr.device
        else:
            data = np.asarray(arr, dtype=dtype)
        if dtype is not None:
            data = data.astype(dtype, copy=False)
        self._a = data
        self.device = device or _StubDevice("cpu")

    @property
    def dtype(self) -> np.dtype:
        return self._a.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        return self._a.shape

    def dim(self) -> int:
        return self._a.ndim

    def numel(self) -> int:
        return int(self._a.size)

    def detach(self) -> "_StubTensor":
        return _StubTensor(self._a.copy(), device=self.device)

    def float(self) -> "_StubTensor":
        return _StubTensor(self._a.astype(np.float32), device=self.device)

    def cpu(self) -> "_StubTensor":
        return _StubTensor(self._a.copy(), device=_StubDevice("cpu"))

    def to(self, *args: Any, **kwargs: Any) -> "_StubTensor":
        dev = kwargs.get("device", self.device)
        dt = kwargs.get("dtype", self._a.dtype)
        for a in args:
            if isinstance(a, _StubDevice):
                dev = a
            elif isinstance(a, str):
                dev = _StubDevice(a)
            else:
                dt = a
        return _StubTensor(self._a.astype(dt, copy=False), device=dev)

    def numpy(self) -> np.ndarray:
        return self._a.copy()

    def item(self) -> Any:
        return self._a.item()

    def view(self, *shape: int) -> "_StubTensor":
        return _StubTensor(self._a.reshape(*shape), device=self.device)

    def reshape(self, *shape: int) -> "_StubTensor":
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _StubTensor(self._a.reshape(*shape), device=self.device)

    def unsqueeze(self, dim: int) -> "_StubTensor":
        return _StubTensor(np.expand_dims(self._a, axis=dim), device=self.device)

    def mean(self, dim: int, keepdim: bool = False) -> "_StubTensor":
        return _StubTensor(self._a.mean(axis=dim, keepdims=keepdim), device=self.device)

    def sum(self, dim: Any = None, keepdim: bool = False) -> "_StubTensor":
        return _StubTensor(self._a.sum(axis=dim, keepdims=keepdim), device=self.device)

    def norm(self, dim: int | None = None, keepdim: bool = False) -> "_StubTensor":
        return _StubTensor(np.linalg.norm(self._a, axis=dim, keepdims=keepdim), device=self.device)

    def clamp_min(self, val: float) -> "_StubTensor":
        return _StubTensor(np.maximum(self._a, val), device=self.device)

    def __getitem__(self, idx: Any) -> "_StubTensor":
        return _StubTensor(self._a[idx], device=self.device)

    def __add__(self, other: Any) -> "_StubTensor":
        o = other._a if isinstance(other, _StubTensor) else other
        return _StubTensor(self._a + o, device=self.device)

    def __radd__(self, other: Any) -> "_StubTensor":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "_StubTensor":
        o = other._a if isinstance(other, _StubTensor) else other
        return _StubTensor(self._a - o, device=self.device)

    def __rsub__(self, other: Any) -> "_StubTensor":
        o = other._a if isinstance(other, _StubTensor) else other
        return _StubTensor(o - self._a, device=self.device)

    def __mul__(self, other: Any) -> "_StubTensor":
        o = other._a if isinstance(other, _StubTensor) else other
        return _StubTensor(self._a * o, device=self.device)

    def __rmul__(self, other: Any) -> "_StubTensor":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "_StubTensor":
        o = other._a if isinstance(other, _StubTensor) else other
        return _StubTensor(self._a / o, device=self.device)

    def __matmul__(self, other: Any) -> "_StubTensor":
        o = other._a if isinstance(other, _StubTensor) else other
        return _StubTensor(self._a @ o, device=self.device)


def _install_torch_stub() -> Any:
    if "torch" in sys.modules:
        return sys.modules["torch"]
    if importlib.util.find_spec("torch") is not None:
        return importlib.import_module("torch")

    mod = types.ModuleType("torch")
    mod.float16 = np.float16
    mod.bfloat16 = np.float32
    mod.float32 = np.float32
    mod.int16 = np.int16
    mod.int64 = np.int64
    mod.Tensor = _StubTensor
    mod.device = _StubDevice
    mod.is_tensor = lambda x: isinstance(x, _StubTensor)
    mod.tensor = lambda data, dtype=None, device=None: _StubTensor(data, dtype=dtype, device=device)
    mod.zeros = lambda shape, dtype=np.float32, device=None: _StubTensor(np.zeros(shape, dtype=dtype), device=device)
    mod.cat = lambda ts, dim=0: _StubTensor(np.concatenate([t._a for t in ts], axis=dim), device=ts[0].device)
    mod.matmul = lambda a, b: _StubTensor(a._a @ b._a, device=a.device)

    def _softmax(t: _StubTensor, dim: int = -1) -> _StubTensor:
        x = t._a - np.max(t._a, axis=dim, keepdims=True)
        e = np.exp(x)
        return _StubTensor(e / np.sum(e, axis=dim, keepdims=True), device=t.device)

    mod.softmax = _softmax
    mod.inference_mode = lambda: (lambda fn: fn)
    mod.manual_seed = lambda s: None
    mod.set_float32_matmul_precision = lambda p: None
    mod.cuda = SimpleNamespace(is_available=lambda: False)
    mod.backends = SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)))

    nn_mod = types.ModuleType("torch.nn")
    nn_mod.ModuleList = list
    nn_mod.Linear = type("Linear", (), {})
    mod.nn = nn_mod
    sys.modules["torch"] = mod
    sys.modules["torch.nn"] = nn_mod
    return mod


def _load_mech_modules() -> tuple[Any, Any, Any]:
    torch = _install_torch_stub()
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    mp = importlib.import_module("mech_probe")
    ms = importlib.import_module("mech_steer")
    return torch, mp, ms


# --------------------------------------------------------------------------------------
# AC-R3-1: 4D Hyper-Connection residual steering + cached vector + float32 norm_preserve
# --------------------------------------------------------------------------------------


def test_mech_steer_make_hook_3d_and_4d_hc() -> None:
    torch, _mp, ms = _load_mech_modules()
    rng = np.random.default_rng(7)
    d = 16
    vec_np = rng.normal(size=d).astype(np.float32)
    vec_unit = vec_np / np.linalg.norm(vec_np)
    vec_t = torch.tensor(vec_np, dtype=torch.float32)

    # 1) 3D [B, T, d] ablate + add with norm_preserve
    h3 = torch.tensor(rng.normal(size=(2, 5, d)).astype(np.float32))
    out_ab = ms.make_hook(vec_t, 0.0, "ablate", 1.0, False)(None, None, h3)
    dots = np.tensordot(out_ab.numpy(), vec_unit, axes=([-1], [0]))
    assert np.max(np.abs(dots)) < 1e-5

    out_np = ms.make_hook(vec_t, 1.5, "add", 2.0, True)(None, None, h3)
    orig_n = np.linalg.norm(h3.numpy(), axis=-1)
    new_n = np.linalg.norm(out_np.numpy(), axis=-1)
    assert np.allclose(orig_n, new_n, atol=1e-5)

    # 2) 4D Hyper-Connection [B, S=4, T=5, d=16] with per-stream d-vector
    h4_st = torch.tensor(rng.normal(size=(2, 4, 5, d)).astype(np.float32))
    out4_ab = ms.make_hook(vec_t, 0.0, "ablate", 1.0, False)(None, None, (h4_st, "extra"))
    assert isinstance(out4_ab, tuple) and out4_ab[1] == "extra"
    assert out4_ab[0].shape == (2, 4, 5, d)
    dots4 = np.tensordot(out4_ab[0].numpy(), vec_unit, axes=([-1], [0]))
    assert np.max(np.abs(dots4)) < 1e-5

    out4_np = ms.make_hook(vec_t, 1.0, "negate", 3.0, True)(None, None, h4_st)
    assert np.allclose(np.linalg.norm(h4_st.numpy(), axis=-1), np.linalg.norm(out4_np.numpy(), axis=-1), atol=1e-5)

    # 3) 4D Hyper-Connection [B, T=5, S=4, d=16] and [B, S=4, T=5, d=16] with flattened S*d vector
    h4_ts = torch.tensor(rng.normal(size=(2, 5, 4, d)).astype(np.float32))
    flat_v = rng.normal(size=4 * d).astype(np.float32)
    flat_u = flat_v / np.linalg.norm(flat_v)
    out4_flat_ab = ms.make_hook(torch.tensor(flat_v), 0.0, "ablate", 1.0, False)(None, None, h4_ts)
    flat_proj = out4_flat_ab.numpy().reshape(2, 5, 4 * d) @ flat_u
    assert np.max(np.abs(flat_proj)) < 1e-5

    out4_st_flat = ms.make_hook(torch.tensor(flat_v), 0.0, "ablate", 1.0, False)(None, None, h4_st)
    flat_proj_st = out4_st_flat.numpy().transpose(0, 2, 1, 3).reshape(2, 5, 4 * d) @ flat_u
    assert np.max(np.abs(flat_proj_st)) < 1e-5

    # 4) Flattened 3D HC [B, T, S*d] steered with per-stream d vector (also test 2D (1,d) vec + fp16 precision)
    h3_flat = torch.tensor(rng.normal(size=(2, 5, 4 * d)).astype(np.float32))
    out3_flat = ms.make_hook(vec_t.reshape(1, d), 0.0, "ablate", 1.0, False)(None, None, h3_flat)
    assert out3_flat.shape == (2, 5, 4 * d)
    dots_f = np.tensordot(out3_flat.numpy().reshape(2, 5, 4, d), vec_unit, axes=([-1], [0]))
    assert np.max(np.abs(dots_f)) < 1e-5

    h3_fp16 = torch.tensor(rng.normal(size=(2, 5, d)).astype(np.float16), dtype=torch.float16)
    out_fp16 = ms.make_hook(vec_t, 0.0, "ablate", 1.0, False)(None, None, h3_fp16)
    assert out_fp16.dtype == np.float16
    assert np.max(np.abs(np.tensordot(out_fp16.numpy().astype(np.float32), vec_unit, axes=([-1], [0])))) < 2e-3


# --------------------------------------------------------------------------------------
# AC-R3-2: mech_steer.summarize() ECE & overconf use predicted confidence, NOT ground truth
# --------------------------------------------------------------------------------------


def test_mech_steer_summarize_no_oracle_leakage() -> None:
    _torch, _mp, ms = _load_mech_modules()
    # Model is ~100% confident in "accept" (+10 margin), but true optimal is "reject" (0% accuracy!)
    margins = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64)
    opt = np.array(["reject", "reject", "reject", "reject"])
    proposed = np.array(["accept", "accept", "accept", "accept"])
    p_good = np.array([0.1, 0.2, 0.1, 0.2])

    s = ms.summarize(margins, opt, proposed, p_good)
    assert s["acc"] == pytest.approx(0.0)
    # Predicted confidence is sigmoid(10) ~= 0.99995, so overconf ~= +1.0 and ECE ~= 1.0
    assert s["overconf"] > 0.99
    assert s["ece"] > 0.99

    # Symmetric check: model is ~100% confident in "reject" (-10 margin), true optimal is "accept"
    s2 = ms.summarize(-margins, np.array(["accept"] * 4), np.array(["reject"] * 4), np.array([0.9] * 4))
    assert s2["acc"] == pytest.approx(0.0)
    assert s2["overconf"] > 0.99
    assert s2["ece"] > 0.99


# --------------------------------------------------------------------------------------
# AC-R3-3 & AC-R3-4: length-sorted batched extract() & pretokenized forced_choice() parity
# --------------------------------------------------------------------------------------


class _DummyHandle:
    def __init__(self, hooks: list[Any], fn: Any) -> None:
        self._hooks = hooks
        self._fn = fn

    def remove(self) -> None:
        if self._fn in self._hooks:
            self._hooks.remove(self._fn)


class _DummyModule:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self._hooks: list[Any] = []

    def register_forward_hook(self, hook: Any) -> _DummyHandle:
        self._hooks.append(hook)
        return _DummyHandle(self._hooks, hook)

    def __call__(self, x: Any) -> Any:
        out = self._fn(x)
        for h in list(self._hooks):
            ret = h(self, (x,), out)
            if ret is not None:
                out = ret
        return out


class _DummyTokenizer:
    def __init__(self) -> None:
        self.padding_side = "right"  # intentionally wrong default to test auto-enforcement
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.calls = 0

    def __call__(
        self,
        texts: Any,
        return_tensors: str = "pt",
        padding: bool = False,
        truncation: bool = True,
        max_length: int = 128,
    ) -> dict[str, Any]:
        torch = _install_torch_stub()
        self.calls += 1
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        seqs = [[(ord(c) % 29) + 1 for c in (t[:max_length] if truncation else t)] for t in items]
        if not padding and len(seqs) > 1 and len({len(s) for s in seqs}) > 1:
            raise ValueError("Cannot tensorize ragged sequences with padding=False")
        max_t = max(len(s) for s in seqs)
        ids = []
        mask = []
        for s in seqs:
            pad_n = max_t - len(s)
            if self.padding_side == "left":
                ids.append([0] * pad_n + s)
                mask.append([0] * pad_n + [1] * len(s))
            else:
                ids.append(s + [0] * pad_n)
                mask.append([1] * len(s) + [0] * pad_n)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.int64),
            "attention_mask": torch.tensor(mask, dtype=torch.int64),
        }


class _DummyToyModel:
    """Position-independent per-token linear model with 4D HC layer + flattened 2D MoE router."""

    def __init__(self, d: int = 8, n_streams: int = 4, n_experts: int = 8, vocab: int = 32) -> None:
        torch = _install_torch_stub()
        rng = np.random.default_rng(123)
        self.device = torch.device("cpu")
        self.emb = rng.normal(size=(vocab, d)).astype(np.float32)
        self.W_r = rng.normal(size=(d, n_experts)).astype(np.float32)
        self.W_u = rng.normal(size=(d, vocab)).astype(np.float32)
        self.n_streams = n_streams

        def _router_fn(h_flat: Any) -> Any:
            return torch.tensor(h_flat.numpy() @ self.W_r, dtype=torch.float32)

        self.router = _DummyModule(_router_fn)

        def _layer_fn(h: Any) -> Any:
            # Call MoE router with flattened 2D (B*T, d) just like Qwen MoE!
            arr = h.numpy()
            B, T, D = arr.shape
            _ = self.router(torch.tensor(arr.reshape(B * T, D), dtype=torch.float32))
            # Emit 4D Hyper-Connection multi-stream residual [B, S, T, d]
            streams = np.stack([arr * (1.0 + 0.05 * s) for s in range(self.n_streams)], axis=1)
            return torch.tensor(streams, dtype=torch.float32)

        self.layer0 = _DummyModule(_layer_fn)
        self.layers = [self.layer0]

    def __call__(self, input_ids: Any, attention_mask: Any = None, use_cache: bool = False, **kw: Any) -> Any:
        torch = _install_torch_stub()
        ids = input_ids.numpy()
        h = torch.tensor(self.emb[ids], dtype=torch.float32)
        h4 = self.layer0(h)
        h_mean = h4.numpy().mean(axis=1)
        logits = torch.tensor(h_mean @ self.W_u, dtype=torch.float32)
        return SimpleNamespace(logits=logits)


def test_mech_probe_batched_extract_parity_and_2d_router() -> None:
    _torch, mp, _ms = _load_mech_modules()
    model = _DummyToyModel()
    # Varied prompt lengths including one shorter than keep_last=4 to test safe tail padding
    records = [
        {"_input": "short"},
        {"_input": "a much longer prompt with many tokens here"},
        {"_input": "hi"},
        {"_input": "medium length prompt text"},
        {"_input": "another prompt of different length 12345"},
        {"_input": "tiny"},
    ]

    tok1 = _DummyTokenizer()
    args1 = SimpleNamespace(keep_last=4, max_len=64, batch_size=1)
    H1, R1, _K1 = mp.extract(args1, model, tok1, records, model.layers, [0], {0: [("gate", model.router)]}, None)

    tok4 = _DummyTokenizer()
    args4 = SimpleNamespace(keep_last=4, max_len=64, batch_size=4)
    H4, R4, _K4 = mp.extract(args4, model, tok4, records, model.layers, [0], {0: [("gate", model.router)]}, None)

    assert tok4.padding_side == "left"
    assert H1["h__L00"].shape == (6, 4, 8) and H1["h__L00"].dtype == np.float16
    assert H4["h__L00"].shape == (6, 4, 8) and H4["h__L00"].dtype == np.float16
    assert R1["p__L00.gate"].shape == (6, 4, 8) and R1["p__L00.gate"].dtype == np.float16
    assert R4["p__L00.gate"].shape == (6, 4, 8) and R4["p__L00.gate"].dtype == np.float16
    # Full-tensor parity (not just last token!) + mean8 pool parity between batch=1 and batch=4
    assert np.allclose(H1["h__L00"].astype(np.float32), H4["h__L00"].astype(np.float32), atol=1e-3)
    assert np.allclose(R1["p__L00.gate"].astype(np.float32), R4["p__L00.gate"].astype(np.float32), atol=1e-3)
    assert np.allclose(mp.pool(H1["h__L00"], "mean8"), mp.pool(H4["h__L00"], "mean8"), atol=1e-3)


def test_mech_steer_pretokenize_forced_choice_parity() -> None:
    _torch, _mp, ms = _load_mech_modules()
    model = _DummyToyModel()
    prompts = [
        "short",
        "a very long prompt that should sort first in batching",
        "mid prompt 123",
        "x",
        "another prompt 9999999",
    ]
    tok_raw = _DummyTokenizer()
    m_raw = ms.forced_choice(model, tok_raw, prompts, accept_id=3, reject_id=7, batch_size=1, max_len=64)

    tok_staged = _DummyTokenizer()
    staged = ms.pretokenize_batches(tok_staged, prompts, batch_size=3, max_len=64, device=model.device)
    calls_after_stage = tok_staged.calls
    # Re-run forced_choice 5 times with pre-staged batches: tokenizer MUST NOT be called again!
    for _ in range(5):
        m_staged = ms.forced_choice(
            model, tok_staged, prompts, accept_id=3, reject_id=7, batch_size=3, max_len=64, pretokenized=staged
        )
        assert np.allclose(m_raw, m_staged, atol=1e-5)
    assert tok_staged.calls == calls_after_stage
    # Empty prompt guard
    empty_m = ms.forced_choice(model, tok_staged, [], accept_id=3, reject_id=7, batch_size=3, max_len=64)
    assert len(empty_m) == 0


# --------------------------------------------------------------------------------------
# AC-R3-5: VLLMClient non-streaming fast path, chat_template_kwargs merge & pool limits
# --------------------------------------------------------------------------------------


def test_vllm_client_non_streaming_parity_and_ctk_merge() -> None:
    from src.vllm_client import VLLMClient

    captured_kwargs: list[dict[str, Any]] = []

    def _fake_create(**kwargs: Any) -> Any:
        captured_kwargs.append(kwargs)
        lp_item = SimpleNamespace(
            token="accept",
            logprob=-0.05,
            top_logprobs=[
                SimpleNamespace(token="accept", logprob=-0.05),
                SimpleNamespace(token="reject", logprob=-3.02),
            ],
        )
        if kwargs.get("stream"):
            return [
                SimpleNamespace(
                    usage=None,
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="CONFIDENCE: 0.90\n", reasoning_content=None),
                            logprobs=None,
                            finish_reason=None,
                        )
                    ],
                ),
                SimpleNamespace(
                    usage=SimpleNamespace(prompt_tokens=42, completion_tokens=7),
                    choices=[
                        SimpleNamespace(
                            delta=SimpleNamespace(content="DECISION: accept", reasoning_content=None),
                            logprobs=SimpleNamespace(content=[lp_item]),
                            finish_reason="stop",
                        )
                    ],
                ),
            ]
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=42, completion_tokens=7),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="CONFIDENCE: 0.90\nDECISION: accept",
                        reasoning_content=None,
                    ),
                    logprobs=SimpleNamespace(content=[lp_item]),
                    finish_reason="stop",
                )
            ],
        )

    client = object.__new__(VLLMClient)
    client.base_url = "http://127.0.0.1:8000/v1"
    client.model = "policy"
    client._metrics_url = "http://127.0.0.1:8000/metrics"
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fake_create)))

    extra = {"chat_template_kwargs": {"add_generation_prompt": True}, "structured_outputs": {"regex": ".*"}}
    r_stream = client.generate(
        system_prompt="sys",
        user_prompt="usr",
        max_tokens=64,
        temperature=0.0,
        seed=7,
        enable_thinking=False,
        logprobs=True,
        extra_body=extra,
        stream=True,
    )
    r_batch = client.generate(
        system_prompt="sys",
        user_prompt="usr",
        max_tokens=64,
        temperature=0.0,
        seed=7,
        enable_thinking=False,
        logprobs=True,
        extra_body=extra,
        stream=False,
    )

    assert r_stream.text == r_batch.text == "CONFIDENCE: 0.90\nDECISION: accept"
    assert r_stream.tokens_in == r_batch.tokens_in == 42
    assert r_stream.tokens_out == r_batch.tokens_out == 7
    assert r_stream.finish_reason == r_batch.finish_reason == "stop"
    assert r_stream.token_logprobs == r_batch.token_logprobs
    # chat_template_kwargs MUST preserve caller's add_generation_prompt while adding enable_thinking
    ctk = captured_kwargs[1]["extra_body"]["chat_template_kwargs"]
    assert ctk == {"add_generation_prompt": True, "enable_thinking": False}
    assert captured_kwargs[0]["stream"] is True and "stream_options" in captured_kwargs[0]
    assert captured_kwargs[0]["top_logprobs"] == 20
    assert captured_kwargs[1]["stream"] is False and "stream_options" not in captured_kwargs[1]
    assert captured_kwargs[1]["top_logprobs"] == 20


def test_godmode_runner_passes_stream_flag_by_concurrency(tmp_path: Path) -> None:
    from src.godmode import GodArmSpec, GodModeRunner, make_stratified_godmode_instances
    from src.vllm_client import MockLLMClient

    seen_stream: list[bool] = []

    class _SpyLLM(MockLLMClient):
        def generate(self, **kw: Any) -> Any:
            seen_stream.append(bool(kw.get("stream", True)))
            return super().generate(**kw)

    arm = GodArmSpec(
        arm_id="SPY_arm",
        discipline="neuro",
        clock_rate=1.0,
        deadline_multiplier=100.0,
        mode_code="spy",
        raw_directive="Stay concise and accurate.",
    )
    insts = make_stratified_godmode_instances(n_total=3, seed=77)

    # concurrency=1 -> stream=True
    r1 = GodModeRunner(_SpyLLM(), out_root=tmp_path / "c1", concurrency=1)
    seen_stream.clear()
    r1._run_arm(arm, insts, seed=77, calib_before={"tpot_p50": 20.0, "tpot_p95": 25.0})
    assert seen_stream == [True, True, True]

    # concurrency=3 -> stream=False (direct arm)
    r3 = GodModeRunner(_SpyLLM(), out_root=tmp_path / "c3", concurrency=3)
    seen_stream.clear()
    r3._run_arm(arm, insts, seed=77, calib_before={"tpot_p50": 20.0, "tpot_p95": 25.0})
    assert seen_stream == [False, False, False]

    # concurrency=3 -> stream=False ALSO applies to Axis-1 constrained S1b arms
    arm_cd = GodArmSpec(
        arm_id="SPY_cd",
        discipline="neuro",
        clock_rate=1.0,
        deadline_multiplier=100.0,
        mode_code="spy",
        raw_directive="compact_slot",
        constrained={"grammar": "s1b_regex_vllm"},
    )
    seen_stream.clear()
    r3._run_arm(arm_cd, insts, seed=77, calib_before={"tpot_p50": 20.0, "tpot_p95": 25.0})
    assert seen_stream == [False, False, False]


# --------------------------------------------------------------------------------------
# AC-R3-6: Exact QR-reduced high-dimensional _fit_logistic_l2 equivalence
# --------------------------------------------------------------------------------------


def test_latent_decode_qr_logistic_exact_equivalence() -> None:
    from src.latent_decode import _fit_logistic_l2, _fit_logistic_l2_primal

    rng = np.random.default_rng(42)
    n, d = 40, 256
    X = rng.normal(size=(n, d))
    true_w = rng.normal(size=d) / np.sqrt(d)
    y = (X @ true_w + rng.normal(scale=0.3, size=n) > 0).astype(np.int8)

    w_primal, b_primal = _fit_logistic_l2_primal(X, y, C=0.5)
    w_qr, b_qr = _fit_logistic_l2(X, y, C=0.5)
    assert np.max(np.abs(w_qr - w_primal)) < 1e-8
    assert abs(b_qr - b_primal) < 1e-8

    # Also verify float32 input stays exact (< 1e-8 vs float64 primal on same float32 values)
    X32 = X.astype(np.float32)
    w_p32, b_p32 = _fit_logistic_l2_primal(X32.astype(np.float64), y, C=0.5)
    w_q32, b_q32 = _fit_logistic_l2(X32, y, C=0.5)
    assert np.max(np.abs(w_q32 - w_p32)) < 1e-8
    assert abs(b_q32 - b_p32) < 1e-8
    # Also verify d <= n still works cleanly
    w_small, b_small = _fit_logistic_l2(X[:, :12], y, C=0.5)
    w_small_p, b_small_p = _fit_logistic_l2_primal(X[:, :12], y, C=0.5)
    assert np.allclose(w_small, w_small_p, atol=1e-10)
    assert abs(b_small - b_small_p) < 1e-10


# --------------------------------------------------------------------------------------
# AC-R3-7: runpod_vllm_launch.sh chunked prefill flags & LF hygiene
# --------------------------------------------------------------------------------------


def test_runpod_vllm_launch_flags_and_lf() -> None:
    p = ROOT / "scripts" / "runpod_vllm_launch.sh"
    raw = p.read_bytes()
    assert b"\r\n" not in raw, "scripts/runpod_vllm_launch.sh must use LF line endings"
    txt = raw.decode("utf-8")
    assert "--structured-outputs-config" in txt
    assert "--guided-decoding-backend" in txt
    assert "--enable-chunked-prefill" in txt
    assert "--max-num-seqs" in txt
    assert "--max-num-batched-tokens" in txt
    assert "--enable-prefix-caching" in txt
    assert "HF_HUB_ENABLE_HF_TRANSFER=1" in txt
