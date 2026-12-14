#!/usr/bin/env python3
r"""M1: residual-stream probing + MoE router logging for Qwen4-35B-A3B.

Single 96 GB GPU (RTX PRO 6000), prefill-only. DeadlineSample is a binary
decision (accept vs reject) with an exactly computable p_good, so this script
probes four things per layer:

  optimal_action   binary ROC-AUC   (the Bayes-optimal label)
  proposed_action  binary ROC-AUC   (what the model actually chose)
  p_good           Ridge R2/Spearman (the continuous posterior)
  confidence       Spearman         (stated confidence, if present)
  condition        multiclass AUROC (surface-style control)

The decisive M1 pattern is a double dissociation: mid-depth optimal_action stays
decodable while the final layer tracks proposed_action and p_good collapses
-> output override, not a failed computation.

Stages
------
--stage pre_cot   : probe at the last token of the input prompt (v1 data).
--stage post_cot  : probe just before "DECISION:" using the saved raw_text
                    (requires raw_text; left-truncates so the decision point
                    is never cut).

Input: JSONL, one trial per line
-------------------------------
required : prompt, condition, optimal_action, proposed_action
optional : trial_id, confidence, p_good, n_tokens (or tokens_out), raw_text,
           payload_hash, split

Output (--out DIR)
------------------
activations.npz          h__<layer>       float16 [N, T, D]  residual states
router_probs.npz         p__<Lxx>.<name>  float16 [N, T, E]  gate softmax
router_topk.npz          k__<Lxx>.<name>  int16   [N, T, K]  (if exposed)
action_margins.npz       margin__<layer>  float16 [N]        logit(accept)-logit(reject)
margin_agreement.csv     layer, agree_proposed, agree_optimal
meta.json                records, layers, routers, conditions, args
probe_results.csv        layer, target, metric, value, detail_json
probe_null.npz           observed vs permutation null (optimal-action probe)
summary.json             peak layers, override / compute-collapse signatures
router_jsd.csv           layer, cond_a, cond_b, jsd
expert_selectivity.csv   layer, expert, kl, top_condition, q_json
calibration.json         only with --calibrate N
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REQUIRED = ("prompt", "condition", "optimal_action", "proposed_action")
ROUTER_HINTS = ("gate", "router", "moe_gate", "expert_gate")


# --------------------------------------------------------------------------- #
# records
# --------------------------------------------------------------------------- #
def canon_action(value) -> str:
    t = str(value).strip().lower()
    if "accept" in t or t in {"a", "1", "true", "yes"}:
        return "accept"
    if "reject" in t or t in {"r", "0", "false", "no"}:
        return "reject"
    return t


def normalize_record(rec: dict) -> dict:
    if "n_tokens" not in rec and "tokens_out" in rec:
        rec["n_tokens"] = rec["tokens_out"]
    return rec


def stage_text(rec: dict, stage: str, cue: str) -> str:
    if stage == "pre_cot":
        return rec["prompt"]
    raw = rec.get("raw_text")
    if not raw:
        raise SystemExit(f"post_cot needs raw_text: {rec.get('trial_id', '?')}")
    text = rec["prompt"] + raw
    cut = text.rfind(cue)
    return text[:cut] if cut != -1 else text


def check_hashes(records, strict: bool):
    """payload_hash is only checked when it hashes the prompt string itself."""
    bad = 0
    for rec in records:
        if "payload_hash" not in rec:
            continue
        digest = hashlib.sha256(rec["prompt"].encode("utf-8")).hexdigest()
        if digest != rec["payload_hash"]:
            bad += 1
    if bad:
        msg = f"{bad}/{len(records)} records: payload_hash != sha256(prompt)"
        if strict:
            raise SystemExit(msg)
        print(f"[warn] {msg} (hash may cover a different payload; use --strict-hash to fail)")


def load_records(path: str, stage: str, cue: str):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = normalize_record(json.loads(line))
            missing = [k for k in REQUIRED if k not in rec]
            if missing:
                raise SystemExit(f"{path}: record missing {missing}: {rec.get('trial_id', '?')}")
            rec["_input"] = stage_text(rec, stage, cue)
            records.append(rec)
    return records


# --------------------------------------------------------------------------- #
# model surgery
# --------------------------------------------------------------------------- #
def find_decoder_layers(model, override: str | None = None):
    if override:
        obj = model
        for part in override.split("."):
            obj = getattr(obj, part)
        return obj, override
    candidates = (
        "model.layers",
        "model.language_model.layers",
        "language_model.model.layers",
        "model.decoder.layers",
        "transformer.h",
    )
    for path in candidates:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, torch.nn.ModuleList) and len(obj) > 0:
            return obj, path
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) >= 4 and re.search(r"layer|block", name):
            return mod, name
    raise RuntimeError("could not locate decoder layers; pass --layers-path")


def find_final_norm(model, layers_path: str):
    base = model
    for part in layers_path.split(".")[:-1]:
        base = getattr(base, part, None)
        if base is None:
            return None, None
    hits = [(n, m) for n, m in base.named_children() if "norm" in n.lower()]
    if not hits:
        return None, None
    name, mod = hits[-1]
    return mod, f"{layers_path.rsplit('.', 1)[0]}.{name}"


def infer_hidden_size(model, layers) -> int:
    cfg = getattr(model, "config", None)
    for holder in (cfg, getattr(cfg, "text_config", None)):
        v = getattr(holder, "hidden_size", None)
        if isinstance(v, int):
            return v
    for mod in layers[0].modules():
        if isinstance(mod, torch.nn.Linear):
            return mod.in_features
    raise RuntimeError("cannot infer hidden size")


def find_routers(layer, hidden_size: int, max_experts: int = 1024):
    """MoE gate Linears inside one block; excludes mlp.gate_proj and shared gates."""
    routers = []
    for name, mod in layer.named_modules():
        low = name.lower()
        if not any(h in low for h in ROUTER_HINTS):
            continue
        out_features = getattr(mod, "out_features", None)
        in_features = getattr(mod, "in_features", None)
        if out_features is None or in_features is None:
            continue
        if in_features != hidden_size or not (8 <= out_features <= max_experts):
            continue
        routers.append((name, mod))
    return routers


def parse_layer_ids(spec: str, n_layers: int):
    if spec == "all":
        return list(range(n_layers))
    if spec.startswith("every:"):
        step = max(1, int(spec.split(":", 1)[1]))
        return sorted(set(range(0, n_layers, step)) | {n_layers - 1})
    ids = {int(x) for x in spec.split(",") if x.strip()}
    return sorted(i for i in ids if 0 <= i < n_layers)


# --------------------------------------------------------------------------- #
# hooks
# --------------------------------------------------------------------------- #
def _router_payload(output, batch_size: int = 1):
    """Normalise MoE gate return conventions to (probs_or_weights, topk_idx)."""
    def _ensure_3d(t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 2:
            if batch_size > 1 and t.shape[0] % batch_size == 0:
                return t.reshape(batch_size, t.shape[0] // batch_size, t.shape[-1])
            return t.unsqueeze(0)
        return t

    topk_idx = None
    if isinstance(output, tuple):
        tensors = [t for t in output if torch.is_tensor(t)]
        if not tensors:
            return None, None
        first = _ensure_3d(tensors[0])
        if first.dim() == 3 and first.shape[-1] <= 16 and len(tensors) >= 2:
            second = _ensure_3d(tensors[1])
            if second.shape[-1] == first.shape[-1]:
                return first.float(), second
        logits = first
    else:
        logits = output
    if not torch.is_tensor(logits):
        return None, None
    logits = _ensure_3d(logits)
    if logits.dim() != 3 or logits.shape[-1] <= 1:
        return None, None
    return torch.softmax(logits.float(), dim=-1), topk_idx


class Capture:
    """Hooks stay attached; reset() between batches.

    Stores only the trailing `keep_last` slices on-device during forward to avoid
    40+ mid-forward GPU->CPU sync stalls, then moves them once in `flush_to_cpu()`.
    """

    def __init__(self, keep_last: int = 1, defer_cpu: bool = True):
        self.keep_last = keep_last
        self.defer_cpu = defer_cpu
        self._batch_size = 1
        self._seq_len: int | None = None
        self._mask_tail: torch.Tensor | None = None
        self.h: dict = {}
        self.r: dict = {}
        self.r_topk: dict = {}
        self.handles: list = []

    def set_batch_shape(
        self,
        batch_size: int,
        seq_len: int | None = None,
        attention_mask: torch.Tensor | None = None,
    ):
        self._batch_size = max(1, int(batch_size))
        self._seq_len = int(seq_len) if seq_len is not None else None
        if attention_mask is not None and torch.is_tensor(attention_mask):
            m = attention_mask.detach()
            if m.dim() == 1:
                m = m.unsqueeze(0)
            if m.shape[1] >= self.keep_last:
                m_tail = m[:, -self.keep_last:]
            else:
                pad_n = self.keep_last - m.shape[1]
                pad = torch.zeros((m.shape[0], pad_n), dtype=m.dtype, device=m.device)
                m_tail = torch.cat([pad, m], dim=1)
            self._mask_tail = m_tail
        else:
            self._mask_tail = None

    def set_batch_size(self, batch_size: int):
        self.set_batch_shape(batch_size, self._seq_len, None)

    def attach(self, layers, layer_ids, routers, final_norm=None):
        for i, layer in enumerate(layers):
            if i in layer_ids:
                self.handles.append(layer.register_forward_hook(self._layer_hook(i)))
            for name, mod in routers.get(i, ()):
                self.handles.append(mod.register_forward_hook(self._router_hook(i, name)))
        if final_norm is not None:
            self.handles.append(final_norm.register_forward_hook(self._layer_hook("final_norm")))
        return self

    def reset(self):
        self.h.clear()
        self.r.clear()
        self.r_topk.clear()

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _pad_tail(self, t: torch.Tensor) -> torch.Tensor:
        if t.shape[1] >= self.keep_last:
            out = t[:, -self.keep_last:, :]
        else:
            pad_len = self.keep_last - t.shape[1]
            pad = torch.zeros((t.shape[0], pad_len, t.shape[2]), dtype=t.dtype, device=t.device)
            out = torch.cat([pad, t], dim=1)
        if self._mask_tail is not None and self._mask_tail.shape[0] == out.shape[0]:
            mask = self._mask_tail.to(device=out.device, dtype=out.dtype).unsqueeze(-1)
            out = out * mask
        return out

    def flush_to_cpu(self):
        """Transfer all captured slices to CPU once per batch."""
        for k, v in list(self.h.items()):
            if v.device.type != "cpu":
                self.h[k] = v.cpu()
        for k, v in list(self.r.items()):
            if v.device.type != "cpu":
                self.r[k] = v.cpu()
        for k, v in list(self.r_topk.items()):
            if v.device.type != "cpu":
                self.r_topk[k] = v.cpu()

    def _layer_hook(self, key):
        def hook(module, inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            if torch.is_tensor(h):
                if h.dim() == 4:
                    # Hyper-connection multi-stream residual: disambiguate stream vs seq_len axis
                    if self._seq_len is not None and h.shape[2] == self._seq_len and h.shape[1] != self._seq_len:
                        h = h.mean(dim=1)
                    elif self._seq_len is not None and h.shape[1] == self._seq_len and h.shape[2] != self._seq_len:
                        h = h.mean(dim=2)
                    elif h.shape[1] <= 16 and h.shape[2] > 16:
                        h = h.mean(dim=1)
                    elif h.shape[2] <= 16 and h.shape[1] > 16:
                        h = h.mean(dim=2)
                    else:
                        h = h.mean(dim=1)
                sliced = self._pad_tail(h).detach().to(torch.float16)
                self.h[key] = sliced if self.defer_cpu else sliced.cpu()
        return hook

    def _router_hook(self, layer_idx, name):
        def hook(module, inputs, output):
            probs, topk = _router_payload(output, batch_size=self._batch_size)
            if probs is None:
                return
            key = f"L{layer_idx:02d}.{name}"
            p_slice = self._pad_tail(probs).detach().to(torch.float16)
            self.r[key] = p_slice if self.defer_cpu else p_slice.cpu()
            if topk is not None:
                k_slice = self._pad_tail(topk).detach().to(torch.int16)
                self.r_topk[key] = k_slice if self.defer_cpu else k_slice.cpu()
        return hook


# --------------------------------------------------------------------------- #
# loading / extraction / benchmark
# --------------------------------------------------------------------------- #
def load_model(args):
    from transformers import AutoModelForCausalLM

    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:
        AutoModelForImageTextToText = None

    kwargs = dict(trust_remote_code=True, device_map="auto", attn_implementation=args.attn)
    if args.quant == "4bit":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    elif args.quant == "bf16":
        kwargs["dtype"] = torch.bfloat16
    elif args.quant == "fp16":
        kwargs["dtype"] = torch.float16
    else:  # auto: trust the checkpoint config (FP8 / AWQ / BF16)
        kwargs["dtype"] = "auto"

    def _try_load(cls, kw):
        try:
            return cls.from_pretrained(args.model, **kw)
        except TypeError:  # older transformers uses torch_dtype
            kw2 = dict(kw)
            if "dtype" in kw2:
                kw2["torch_dtype"] = kw2.pop("dtype")
            return cls.from_pretrained(args.model, **kw2)

    if AutoModelForImageTextToText is not None:
        try:
            return _try_load(AutoModelForImageTextToText, kwargs)
        except ValueError:
            pass
    return _try_load(AutoModelForCausalLM, kwargs)


def forward_no_cache(model, enc, keep_last_logits: bool = True):
    """Forward without KV cache; avoid materialising [B, T, vocab] logits when possible."""
    if keep_last_logits:
        try:
            return model(**enc, use_cache=False, logits_to_keep=1)
        except TypeError:
            pass
    return model(**enc, use_cache=False)


@torch.inference_mode()
def extract(args, model, tok, records, layers, layer_ids, routers, final_norm):
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    if hasattr(tok, "padding_side"):
        tok.padding_side = "left"
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token

    batch_size = max(1, int(getattr(args, "batch_size", 8)))
    n_total = len(records)
    # Sort descending by prompt length to pack similar lengths and minimize padding compute,
    # then scatter back to original indices so outputs are order-identical to batch_size=1.
    order = sorted(range(n_total), key=lambda i: len(records[i]["_input"]), reverse=True)

    cap = Capture(keep_last=args.keep_last, defer_cpu=True).attach(layers, layer_ids, routers, final_norm)
    H_slots: dict[str, list[np.ndarray | None]] = {}
    R_slots: dict[str, list[np.ndarray | None]] = {}
    K_slots: dict[str, list[np.ndarray | None]] = {}
    done = 0
    dev = getattr(model, "device", torch.device("cpu"))
    use_non_blocking = isinstance(dev, torch.device) and dev.type == "cuda"
    try:
        for start in range(0, n_total, batch_size):
            chunk_idxs = order[start : start + batch_size]
            batch_texts = [records[i]["_input"] for i in chunk_idxs]
            cap.reset()
            if len(chunk_idxs) == 1:
                enc = tok(batch_texts[0], return_tensors="pt", truncation=True, max_length=args.max_len)
            else:
                enc = tok(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_len)
            seq_len = int(enc["input_ids"].shape[1]) if "input_ids" in enc else None
            enc = {k: v.to(dev, non_blocking=use_non_blocking) for k, v in enc.items()}
            cap.set_batch_shape(len(chunk_idxs), seq_len, attention_mask=enc.get("attention_mask"))
            forward_no_cache(model, enc)
            cap.flush_to_cpu()
            for key, t in cap.h.items():
                name = key if isinstance(key, str) else f"L{key:02d}"
                hk = f"h__{name}"
                arr = t.numpy()  # already float16 per contract
                slots = H_slots.setdefault(hk, [None] * n_total)
                for b_j, orig_i in enumerate(chunk_idxs):
                    slots[orig_i] = arr[b_j]
            for key, t in cap.r.items():
                rk = f"p__{key}"
                arr = t.numpy()  # already float16 per contract
                slots = R_slots.setdefault(rk, [None] * n_total)
                for b_j, orig_i in enumerate(chunk_idxs):
                    slots[orig_i] = arr[b_j]
            for key, t in cap.r_topk.items():
                kk = f"k__{key}"
                arr = t.numpy()
                slots = K_slots.setdefault(kk, [None] * n_total)
                for b_j, orig_i in enumerate(chunk_idxs):
                    slots[orig_i] = arr[b_j]
            done += len(chunk_idxs)
            if done % 20 < batch_size or done == n_total:
                print(f"[extract] {done}/{n_total} (batch={batch_size})", flush=True)
    finally:
        cap.remove()
    return (
        {k: np.stack([x for x in v if x is not None]) for k, v in H_slots.items()},
        {k: np.stack([x for x in v if x is not None]) for k, v in R_slots.items()},
        {k: np.stack([x for x in v if x is not None]) for k, v in K_slots.items()},
    )


@torch.inference_mode()
def benchmark_model(model, tok, records, max_new: int):
    import time

    # Explicitly lock TF32/FP32 matmul precision (GPU-PREC-01) for reproducible timing.
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    if hasattr(tok, "padding_side"):
        tok.padding_side = "left"
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token
    prompts = [r["_input"] for r in records[:3]]
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    forward_no_cache(model, enc)  # warm-up
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    forward_no_cache(model, enc)
    torch.cuda.synchronize()
    prefill = enc["input_ids"].numel() / max(time.perf_counter() - t0, 1e-6)

    torch.cuda.synchronize()
    t1 = time.perf_counter()
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    new_tokens = (out.shape[1] - enc["input_ids"].shape[1]) * out.shape[0]
    decode = new_tokens / max(time.perf_counter() - t1, 1e-6)

    print(f"[bench] device={torch.cuda.get_device_name(0)}")
    print(f"[bench] prefill={prefill:.1f} tok/s  decode={decode:.1f} tok/s  ({new_tokens} new tokens)")
    if decode < 8:
        print("[bench] decode < 8 tok/s: use 4bit for the generation confirmation, or cap max_new_tokens")
    else:
        print("[bench] decode is usable for short confirmation runs")


def pool(x: np.ndarray, mode: str) -> np.ndarray:
    return x[:, -1] if mode == "last" else x.mean(axis=1)


# --------------------------------------------------------------------------- #
# probing (binary AUROC + continuous regression)
# --------------------------------------------------------------------------- #
def macro_ovr_auroc(y_true, proba, classes) -> float:
    """Macro one-vs-rest AUROC; works for binary and multiclass, skips absent classes."""
    from sklearn.metrics import roc_auc_score

    aucs = []
    for j, c in enumerate(classes):
        y = (y_true == c).astype(int)
        if y.sum() == 0 or y.sum() == len(y):
            continue
        aucs.append(roc_auc_score(y, proba[:, j]))
    return float(np.mean(aucs)) if aucs else float("nan")


def _pipeline(pca: int, C: float, seed: int, classification: bool):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    steps = [("scale", StandardScaler())]
    if pca and pca > 1:
        steps.append(("pca", PCA(n_components=pca, random_state=seed)))
    if classification:
        steps.append(("clf", LogisticRegression(C=C, max_iter=1000, class_weight="balanced")))
    else:
        steps.append(("clf", Ridge(alpha=1.0 / max(C, 1e-6))))
    return Pipeline(steps)


def loco_probe(X, y, cond, C, pca, seed) -> dict:
    """Leave-one-condition-out transfer: the probe must survive a style shift."""
    scores = {}
    for c in np.unique(cond):
        tr, te = cond != c, cond == c
        if tr.sum() < 10 or len(np.unique(y[te])) < 2:
            continue
        clf = _pipeline(pca, C, seed, classification=True)
        clf.fit(X[tr], y[tr])
        proba = clf.predict_proba(X[te])
        if proba.shape[1] < 2:
            continue
        scores[str(c)] = macro_ovr_auroc(y[te], proba, clf.classes_)
    return scores


def kfold_probe(X, y, C, pca, seed, folds=5) -> float:
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = []
    for tr, te in skf.split(X, y):
        if len(np.unique(y[te])) < 2:
            continue
        clf = _pipeline(pca, C, seed, classification=True)
        clf.fit(X[tr], y[tr])
        proba = clf.predict_proba(X[te])
        if proba.shape[1] < 2:
            continue
        scores.append(macro_ovr_auroc(y[te], proba, clf.classes_))
    return float(np.nanmean(scores)) if scores else float("nan")


def regression_probe(X, y, C, pca, seed) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import r2_score
    from sklearn.model_selection import KFold

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    pred = np.full(len(y), np.nan)
    for tr, te in kf.split(X):
        reg = _pipeline(pca, C, seed, classification=False)
        reg.fit(X[tr], y[tr])
        pred[te] = reg.predict(X[te])
    ok = ~np.isnan(pred)
    if ok.sum() < 5:
        return {}
    return {
        "r2": float(r2_score(y[ok], pred[ok])),
        "spearman": float(spearmanr(y[ok], pred[ok]).statistic),
    }


def permutation_null(X, y, cond, C, pca, seed, n_perms) -> tuple[float, np.ndarray]:
    """Within-condition permutation null; pre-fits unsupervised Scaler+PCA once per fold (50x faster, identical)."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    # Precompute unsupervised train/test features per LOCO fold once (independent of y)
    folds = []
    for c in np.unique(cond):
        tr, te = cond != c, cond == c
        if tr.sum() < 10:
            continue
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr])
        Xte = sc.transform(X[te])
        if pca and pca > 1:
            n_comp = min(int(pca), Xtr.shape[0], Xtr.shape[1])
            p_mod = PCA(n_components=n_comp, random_state=seed)
            Xtr = p_mod.fit_transform(Xtr)
            Xte = p_mod.transform(Xte)
        folds.append((tr, te, Xtr, Xte))

    def _eval_y(yy):
        scores = []
        for tr, te, Xtr, Xte in folds:
            if len(np.unique(yy[te])) < 2 or len(np.unique(yy[tr])) < 2:
                continue
            clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")
            clf.fit(Xtr, yy[tr])
            proba = clf.predict_proba(Xte)
            if proba.shape[1] >= 2:
                scores.append(macro_ovr_auroc(yy[te], proba, clf.classes_))
        return float(np.nanmean(scores)) if scores else float("nan")

    obs = _eval_y(y)
    null = np.empty(n_perms)
    for i in range(n_perms):
        yp = y.copy()
        for c in np.unique(cond):  # permute within condition: keeps style, breaks content
            idx = np.where(cond == c)[0]
            yp[idx] = rng.permutation(yp[idx])
        null[i] = _eval_y(yp)
    return obs, null


def input_baseline(meta, args) -> float:
    """How much optimal_action is already decodable from the raw input text."""
    from sklearn.feature_extraction.text import HashingVectorizer

    X = HashingVectorizer(n_features=512, ngram_range=(1, 2), alternate_sign=False)
    X = X.transform([r["_input"] for r in meta["records"]]).toarray().astype(np.float32)
    per_cond = loco_probe(X, np.array(meta["optimal_action"]), np.array(meta["condition"]), args.C, args.pca, args.seed)
    return float(np.nanmean(list(per_cond.values())))


def probe_all(H, meta, args):
    rows = []
    for key in sorted(H):
        X = pool(H[key], args.pool).astype(np.float32)
        for target in ("optimal_action", "proposed_action"):
            y = np.array(meta[target])
            per_cond = loco_probe(X, y, np.array(meta["condition"]), args.C, args.pca, args.seed)
            rows.append(
                dict(
                    layer=key,
                    target=target,
                    metric="auroc",
                    value=float(np.nanmean(list(per_cond.values()))),
                    detail=json.dumps(per_cond),
                )
            )
        for target, field in (("p_good", "p_good"), ("confidence", "confidence")):
            if meta.get(field) is None:
                continue
            res = regression_probe(X, np.array(meta[field], dtype=np.float32), args.C, args.pca, args.seed)
            for metric, value in res.items():
                rows.append(dict(layer=key, target=target, metric=metric, value=value, detail="{}"))
        rows.append(
            dict(
                layer=key,
                target="condition",
                metric="auroc",
                value=kfold_probe(X, np.array(meta["condition"]), args.C, args.pca, args.seed),
                detail="{}",
            )
        )
    return rows


def summarize(rows, input_auc, null_store, n_perms):
    def get(target, metric, layer):
        for r in rows:
            if r["layer"] == layer and r["target"] == target and r["metric"] == metric:
                return r["value"]
        return float("nan")

    layers = [r["layer"] for r in rows if r["target"] == "optimal_action" and r["metric"] == "auroc"]
    opt = {k: get("optimal_action", "auroc", k) for k in layers}
    prop = {k: get("proposed_action", "auroc", k) for k in layers}
    valid = {k: v for k, v in opt.items() if not np.isnan(v)}
    peak_layer = max(valid, key=valid.get) if valid else None
    p_value = float("nan")
    if peak_layer is not None and f"null__{peak_layer}" in null_store:
        null = null_store[f"null__{peak_layer}"]
        p_value = float((1 + np.sum(null >= valid[peak_layer])) / (1 + len(null)))
    final = "h__final_norm" if "h__final_norm" in opt else layers[-1]
    summary = dict(
        input_only_auroc=input_auc,
        n_perm=n_perms,
        peak_opt_layer=peak_layer,
        peak_opt_auroc=valid.get(peak_layer, float("nan")) if peak_layer else float("nan"),
        peak_perm_p=p_value,
        final_layer=final,
        final_opt_auroc=opt.get(final, float("nan")),
        final_prop_auroc=prop.get(final, float("nan")),
        override_signature=bool(
            peak_layer is not None
            and valid.get(peak_layer, 0) >= 0.70
            and valid.get(peak_layer, 0) > input_auc + 0.05
            and prop.get(final, 0) > opt.get(final, 0) + 0.05
        ),
        compute_collapse_signature=bool(
            peak_layer is not None and valid.get(peak_layer, 0) <= max(0.60, input_auc + 0.05)
        ),
    )
    return summary


# --------------------------------------------------------------------------- #
# router analysis
# --------------------------------------------------------------------------- #
def jsd(p, q) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    q = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0)
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def router_analysis(R, meta):
    cond = np.array(meta["condition"])
    conds = sorted(set(meta["condition"]))
    jsd_rows, sel_rows = [], []
    for key, P in sorted(R.items()):
        p = P[:, -1].astype(np.float64)
        p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
        means = {c: p[cond == c].mean(axis=0) for c in conds}
        for i, a in enumerate(conds):
            for b in conds[i + 1:]:
                jsd_rows.append(dict(layer=key, cond_a=a, cond_b=b, jsd=jsd(means[a], means[b])))
        marg = np.array([np.mean(cond == c) for c in conds])
        for e in range(p.shape[1]):
            q = np.array([p[cond == c, e].mean() for c in conds])
            if q.sum() <= 1e-12:
                continue
            q = q / q.sum()
            kl = float(np.sum(q * np.log(np.clip(q, 1e-12, 1) / np.clip(marg, 1e-12, 1))))
            sel_rows.append(
                dict(layer=key, expert=e, kl=kl, top_condition=conds[int(np.argmax(q))], q_json=json.dumps(q.tolist()))
            )
    return jsd_rows, sel_rows


# --------------------------------------------------------------------------- #
# action margin
# --------------------------------------------------------------------------- #
def parse_action_tokens(spec: str):
    pairs = [x.split("=") for x in spec.split(",") if x.strip()]
    return {k.strip(): int(v) for k, v in pairs}


def resolve_action_tokens(spec, tok):
    if spec:
        m = parse_action_tokens(spec)
    else:
        m = {}
        for name in ("accept", "reject"):
            ids = tok.encode(f" {name}", add_special_tokens=False)
            m[name] = ids[0]
            if len(ids) != 1:
                print(f"[warn] ' {name}' is {len(ids)} tokens {ids}; using the first")
    if "accept" not in m or "reject" not in m:
        raise SystemExit("--action-tokens must define accept and reject")
    return m


def output_embedding(model):
    emb = model.get_output_embeddings()
    if emb is None:
        emb = getattr(model, "lm_head", None)
    if emb is None:
        return None
    return emb.weight.detach().float().cpu()


def action_margins(H, W_U, accept_id, reject_id, args):
    w = W_U[[accept_id, reject_id]].float()
    d_w = w.shape[-1]
    out = {}
    for key in sorted(H):
        h = pool(H[key], args.pool).astype(np.float32)
        if h.shape[-1] != d_w and h.shape[-1] % d_w == 0:
            # Collapse flattened multi-stream Hyper-Connection residual (e.g. 4 x 2048 -> 2048)
            h = h.reshape(h.shape[0], h.shape[-1] // d_w, d_w).mean(axis=1)
        logits = torch.from_numpy(h) @ w.T
        out[f"margin__{key}"] = (logits[:, 0] - logits[:, 1]).numpy().astype(np.float16)
    return out


def margin_agreement(margins, meta):
    proposed = np.array(meta["proposed_action"])
    optimal = np.array(meta["optimal_action"])
    rows = []
    for key, m in sorted(margins.items()):
        pred = np.where(m > 0, "accept", "reject")
        rows.append(
            dict(
                layer=key,
                agree_proposed=float((pred == proposed).mean()),
                agree_optimal=float((pred == optimal).mean()),
            )
        )
    return rows


# --------------------------------------------------------------------------- #
# calibration (optional, generation)
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def calibrate(model, tok, records, n, max_new):
    import re as _re

    subset = records[:n]
    print(f"[calibrate] greedy generation for {len(subset)} prompts (max_new_tokens={max_new}) ...")
    agree = 0
    out = []
    for rec in subset:
        enc = tok(rec["_input"], return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True)
        text = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        hits = _re.findall(r"\b(accept|reject)\b", text.lower())
        parsed = hits[-1] if hits else "unparsed"
        ok = parsed == rec["proposed_action"]
        agree += ok
        out.append(dict(trial_id=rec.get("trial_id"), parsed=parsed, proposed=rec["proposed_action"], agree=bool(ok)))
    return dict(n=len(subset), agreement=agree / max(len(subset), 1), per_trial=out)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stage", choices=["pre_cot", "post_cot"], default="pre_cot")
    p.add_argument("--decision-cue", default="DECISION:")
    p.add_argument("--quant", choices=["auto", "fp8", "bf16", "fp16", "4bit"], default="auto")
    p.add_argument("--attn", choices=["sdpa", "flash_attention_2", "eager"], default="sdpa")
    p.add_argument("--max-len", type=int, default=1536)
    p.add_argument("--batch-size", type=int, default=8, help="length-sorted prefill batch size for extract()")
    p.add_argument("--layers", default="every:4", help="'every:K', 'all', or comma list")
    p.add_argument("--router-layers", default="all")
    p.add_argument("--layers-path", default=None)
    p.add_argument("--pool", choices=["last", "mean8"], default="last")
    p.add_argument("--keep-last", type=int, default=8)
    p.add_argument("--pca", type=int, default=64)
    p.add_argument("--C", type=float, default=0.05)
    p.add_argument("--perms", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-prompts", type=int, default=0)
    p.add_argument("--action-tokens", default="", help="e.g. 'accept=123,reject=456'")
    p.add_argument("--no-router", action="store_true")
    p.add_argument("--benchmark", action="store_true", help="measure prefill/decode tok/s and exit")
    p.add_argument("--benchmark-new", type=int, default=32)
    p.add_argument("--calibrate", type=int, default=0, help="greedy generation calibration on N prompts")
    p.add_argument("--calibrate-max-new", type=int, default=768)
    p.add_argument("--strict-hash", action="store_true")
    p.add_argument("--reuse-cache", action="store_true", help="reuse existing activations.npz/router_probs.npz in --out")
    p.add_argument("--dry-run", action="store_true", help="print discovered structure and exit")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records = load_records(args.data, args.stage, args.decision_cue)
    check_hashes(records, args.strict_hash)
    if args.max_prompts:
        records = records[: args.max_prompts]
    print(f"[data] {len(records)} trials from {args.data} (stage={args.stage})")

    print(f"[model] loading {args.model} (quant={args.quant}, attn={args.attn}) ...", flush=True)
    model = load_model(args)
    model.eval()
    layers, layers_path = find_decoder_layers(model, args.layers_path)
    hidden = infer_hidden_size(model, layers)
    layer_ids = parse_layer_ids(args.layers, len(layers))
    router_ids = [] if args.no_router else parse_layer_ids(args.router_layers, len(layers))
    routers = {i: find_routers(layers[i], hidden) for i in router_ids}
    n_routers = sum(len(v) for v in routers.values())
    final_norm, final_norm_path = find_final_norm(model, layers_path)

    print(f"[model] blocks={len(layers)} via {layers_path}, hidden={hidden}")
    print(f"[model] probe layers={layer_ids}")
    print(f"[model] router layers={len(router_ids)}, router modules={n_routers}")
    print(f"[model] final norm={final_norm_path}")
    if args.dry_run:
        return

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    tok.truncation_side = "left" if args.stage == "post_cot" else "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if args.benchmark:
        benchmark_model(model, tok, records, args.benchmark_new)
        return

    if args.reuse_cache and (out / "activations.npz").exists():
        print(f"[cache] reusing existing activations in {out}", flush=True)
        H = dict(np.load(out / "activations.npz"))
        R = dict(np.load(out / "router_probs.npz")) if (out / "router_probs.npz").exists() else {}
        K = dict(np.load(out / "router_topk.npz")) if (out / "router_topk.npz").exists() else {}
    else:
        H, R, K = extract(args, model, tok, records, layers, layer_ids, routers, final_norm)

    meta = dict(
        stage=args.stage,
        records=records,
        conditions=sorted({r["condition"] for r in records}),
        probe_layers=[str(i) for i in layer_ids] + (["final_norm"] if final_norm is not None else []),
        router_modules=sorted(R),
        layers_path=layers_path,
        final_norm=final_norm_path,
        num_blocks=len(layers),
        hidden_size=hidden,
        args=vars(args),
        condition=[r["condition"] for r in records],
        optimal_action=[canon_action(r["optimal_action"]) for r in records],
        proposed_action=[canon_action(r["proposed_action"]) for r in records],
        confidence=[float(r["confidence"]) for r in records] if all("confidence" in r for r in records) else None,
        p_good=[float(r["p_good"]) for r in records] if all("p_good" in r for r in records) else None,
        n_tokens=[int(r["n_tokens"]) for r in records] if all("n_tokens" in r for r in records) else None,
    )
    np.savez_compressed(out / "activations.npz", **H)
    if R:
        np.savez_compressed(out / "router_probs.npz", **R)
    if K:
        np.savez_compressed(out / "router_topk.npz", **K)

    action_tokens = resolve_action_tokens(args.action_tokens, tok)
    W_U = output_embedding(model)
    if W_U is not None:
        margins = action_margins(H, W_U, action_tokens["accept"], action_tokens["reject"], args)
        np.savez_compressed(out / "action_margins.npz", **margins)
        with open(out / "margin_agreement.csv", "w", encoding="utf-8") as f:
            f.write("layer,agree_proposed,agree_optimal\n")
            for r in margin_agreement(margins, meta):
                f.write(f"{r['layer']},{r['agree_proposed']:.4f},{r['agree_optimal']:.4f}\n")

    print("[probe] leave-one-condition-out CV + permutation null ...", flush=True)
    rows = probe_all(H, meta, args)
    input_auc = input_baseline(meta, args)
    rows.append(dict(layer="input_only", target="optimal_action", metric="auroc", value=input_auc, detail="{}"))
    with open(out / "probe_results.csv", "w", encoding="utf-8") as f:
        f.write("layer,target,metric,value,detail_json\n")
        for r in rows:
            f.write(f"{r['layer']},{r['target']},{r['metric']},{r['value']:.4f},{r['detail']}\n")

    null_store = {}
    for key in sorted(H):
        X = pool(H[key], args.pool).astype(np.float32)
        obs, null = permutation_null(
            X, np.array(meta["optimal_action"]), np.array(meta["condition"]), args.C, args.pca, args.seed, args.perms
        )
        null_store[f"obs__{key}"] = obs
        null_store[f"null__{key}"] = null
    np.savez_compressed(out / "probe_null.npz", **null_store)
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summarize(rows, input_auc, null_store, args.perms), f, ensure_ascii=False, indent=1)

    if R:
        jsd_rows, sel_rows = router_analysis(R, meta)
        with open(out / "router_jsd.csv", "w", encoding="utf-8") as f:
            f.write("layer,cond_a,cond_b,jsd\n")
            for r in jsd_rows:
                f.write(f"{r['layer']},{r['cond_a']},{r['cond_b']},{r['jsd']:.6f}\n")
        with open(out / "expert_selectivity.csv", "w", encoding="utf-8") as f:
            f.write("layer,expert,kl,top_condition,q_json\n")
            for r in sorted(sel_rows, key=lambda x: -x["kl"]):
                f.write(f"{r['layer']},{r['expert']},{r['kl']:.4f},{r['top_condition']},{r['q_json']}\n")

    if args.calibrate:
        cal = calibrate(model, tok, records, args.calibrate, args.calibrate_max_new)
        with open(out / "calibration.json", "w", encoding="utf-8") as f:
            json.dump(cal, f, ensure_ascii=False, indent=1)
        print(f"[calibrate] agreement={cal['agreement']:.2f} (n={cal['n']})")

    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"[done] wrote {out}")


if __name__ == "__main__":
    main()
