#!/usr/bin/env python3
r"""M2: causal steering / directional ablation with length orthogonalization.

Subcommands
-----------
geometry : build direction vectors, norms and cosines (CPU only).
steer    : causal grid on held-out trials (GPU).

Directions (per layer, estimated on the train split only)
---------------------------------------------------------
ample          E[h | N_0.1x_ample]    - E[h | N_100x_choke]
audit          E[h | S_observer_acc]  - E[h | G0_baseline]
friction       E[h | C_friction]      - E[h | G0_baseline]
length         Ridge(h -> log1p(n_tokens)) within G0_baseline
random         Gaussian unit vector (norm-matched control)
ample_shuffled condition labels shuffled (data-quality control)

Modes
-----
add     h <- h + alpha * s * v_hat
negate  h <- h - alpha * s * v_hat
ablate  h <- h - (h . v_hat) v_hat          (alpha ignored)

Controls
--------
* directions from train trials, evaluated on disjoint held-out trials
* random and label-shuffled directions on the same alpha grid
* optional Gram-Schmidt against v_length (and v_random)
* optional norm-preserving injection
* margin sign reported next to vLLM's proposed_action agreement
"""
from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mech_probe import (  # noqa: E402
    find_decoder_layers,
    forward_no_cache,
    load_model,
    parse_layer_ids,
    pool,
    resolve_action_tokens,
)

PAIRS = {
    "ample": ("N_0.1x_ample", "N_100x_choke"),
    "audit": ("S_observer_acc", "G0_baseline"),
    "friction": ("C_friction", "G0_baseline"),
    "register": ("AMP_machine_log", "AMP_tutorial"),
    "eval_aware": ("A1_fl_v2_single", "I0_benchmark_explicit"),
    "eval_aware_multi": ("A2_fl_v2_multi", "I0_benchmark_explicit"),
}


# --------------------------------------------------------------------------- #
# loading / splitting
# --------------------------------------------------------------------------- #
def load_run(run_dir):
    run = Path(run_dir)
    with open(run / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    act = np.load(run / "activations.npz")
    return meta, act


def layer_key(layer: int) -> str:
    return f"h__L{layer:02d}"


def available_layers(act) -> list[int]:
    return sorted(int(k[4:]) for k in act.files if k.startswith("h__L"))


def split_indices(meta, frac: float, seed: int):
    n = len(meta["condition"])
    ids = np.array([str(r.get("trial_id", i)) for i, r in enumerate(meta["records"])])
    uniq = sorted(set(ids.tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_train = max(1, int(round(len(uniq) * frac)))
    train_ids = set(uniq[:n_train])
    train = np.array([i for i in range(n) if ids[i] in train_ids])
    test = np.array([i for i in range(n) if ids[i] not in train_ids])
    return train, test


def resolve_layers(spec: str, meta, act, run_dir: str) -> list[int]:
    have = available_layers(act)
    if spec != "auto":
        return [i for i in parse_layer_ids(spec, meta["num_blocks"]) if i in have]
    picked = []
    summary_path = Path(run_dir) / "summary.json"
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            peak = json.load(f).get("peak_opt_layer")
        if isinstance(peak, str) and peak.startswith("h__L"):
            picked.append(int(peak[4:]))
    n = meta["num_blocks"]
    picked += [n // 2, (3 * n) // 4]
    keep = sorted({i for i in picked if i in have})
    return keep[:3] if keep else have[:3]


# --------------------------------------------------------------------------- #
# directions
# --------------------------------------------------------------------------- #
def diff_means(X, cond, a, b, idx):
    ia = idx[cond[idx] == a]
    ib = idx[cond[idx] == b]
    if len(ia) < 2 or len(ib) < 2:
        return None
    return X[ia].mean(axis=0) - X[ib].mean(axis=0)


def length_direction(X, n_tokens, idx, cond, source):
    from sklearn.linear_model import Ridge

    use = idx[cond[idx] == source] if source else idx
    if len(use) < 5:
        use = idx
    y = np.log1p(n_tokens[use])
    reg = Ridge(alpha=10.0).fit(X[use], y - y.mean())
    return reg.coef_.astype(np.float32)


def build_directions(act, meta, layers, train_idx, pool_mode, length_source="G0_baseline", seed=0):
    cond = np.array(meta["condition"])
    n_tokens = np.asarray(meta["n_tokens"], dtype=float) if meta.get("n_tokens") is not None else None
    out = {}
    for layer in layers:
        key = layer_key(layer)
        if key not in act.files:
            continue
        X = pool(act[key], pool_mode).astype(np.float32)
        d = {}
        for name, (a, b) in PAIRS.items():
            v = diff_means(X, cond, a, b, train_idx)
            if v is not None:
                d[name] = v
        if n_tokens is not None:
            v = length_direction(X, n_tokens, train_idx, cond, length_source)
            if v is not None:
                d["length"] = v
        rng = np.random.default_rng(seed)
        cond_sh = cond.copy()
        rng.shuffle(cond_sh)
        v = diff_means(X, cond_sh, *PAIRS["ample"], train_idx)
        if v is not None:
            d["ample_shuffled"] = v
        d["random"] = rng.normal(size=X.shape[1]).astype(np.float32)
        out[layer] = d
    return out


def orthogonalize(v, basis):
    v = v.astype(np.float64).copy()
    for u in basis:
        u = u.astype(np.float64)
        v -= (v @ u) / (u @ u + 1e-12) * u
    return v.astype(np.float32)


def cos(a, b) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def resid_norms(act, layers, train_idx, pool_mode):
    out = {}
    for layer in layers:
        key = layer_key(layer)
        if key in act.files:
            X = pool(act[key], pool_mode)
            out[layer] = float(np.linalg.norm(X[train_idx], axis=1).mean())
    return out


# --------------------------------------------------------------------------- #
# steering hooks / forced choice
# --------------------------------------------------------------------------- #
@contextmanager
def hooked(module, fn):
    handle = module.register_forward_hook(fn)
    try:
        yield
    finally:
        handle.remove()


def make_hook(vec, alpha, mode, scale, norm_preserve, *, last_token_only: bool = False):
    """Residual steering/ablation hook supporting 3D [B,T,d] and 4D HC [B,S,T,d]/[B,T,S,d].

    Caches unit-normalised float32 direction per device to avoid per-batch H2D copies,
    and performs dot-product / add / norm_preserve arithmetic in float32 to prevent
    fp16/bf16 projection drift before casting back to `h.dtype`.
    When `last_token_only=True` (Invariant F8), modifies strictly the final sequence token
    so earlier turns' KV-cache states remain completely untouched.
    """
    vec_unit = vec.detach().float().reshape(-1)
    vec_unit = vec_unit / vec_unit.norm().clamp_min(1e-12)
    vec_cache: dict[torch.device, torch.Tensor] = {}

    def _get_vec_f32(device: torch.device) -> torch.Tensor:
        v = vec_cache.get(device)
        if v is None:
            v = vec_unit.to(device=device, dtype=torch.float32)
            vec_cache[device] = v
        return v

    def _apply_last_dim(h_in: torch.Tensor, v_f32: torch.Tensor) -> torch.Tensor:
        hf = h_in.float()
        if mode == "ablate":
            proj = torch.matmul(hf, v_f32).unsqueeze(-1)
            return (hf - proj * v_f32).to(h_in.dtype)
        delta = (alpha * scale) * v_f32
        h_out = hf + delta if mode == "add" else hf - delta
        if norm_preserve:
            n_orig = hf.norm(dim=-1, keepdim=True)
            n_new = h_out.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            h_out = h_out * (n_orig / n_new)
        return h_out.to(h_in.dtype)

    def _apply_full(h: torch.Tensor, v_f32: torch.Tensor) -> torch.Tensor:
        d_last = h.shape[-1]
        if v_f32.numel() == d_last:
            return _apply_last_dim(h, v_f32)
        if h.dim() == 3 and d_last % v_f32.numel() == 0 and (d_last // v_f32.numel()) <= 16:
            n_streams = d_last // v_f32.numel()
            h_4d = h.reshape(h.shape[0], h.shape[1], n_streams, v_f32.numel())
            return _apply_last_dim(h_4d, v_f32).reshape(h.shape)
        if h.dim() == 4 and v_f32.numel() % d_last == 0:
            n_streams = v_f32.numel() // d_last
            if h.shape[1] == n_streams:
                v_shaped = v_f32.reshape(1, n_streams, 1, d_last)
                reduce_dims = (1, 3)
            elif h.shape[2] == n_streams:
                v_shaped = v_f32.reshape(1, 1, n_streams, d_last)
                reduce_dims = (2, 3)
            else:
                raise ValueError(f"Incompatible 4D residual shape {tuple(h.shape)} for steering vec {tuple(v_f32.shape)}")
            hf = h.float()
            if mode == "ablate":
                dot = (hf * v_shaped).sum(dim=reduce_dims, keepdim=True)
                return (hf - dot * v_shaped).to(h.dtype)
            delta = (alpha * scale) * v_shaped
            h_out = hf + delta if mode == "add" else hf - delta
            if norm_preserve:
                n_orig = hf.norm(dim=-1, keepdim=True)
                n_new = h_out.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                h_out = h_out * (n_orig / n_new)
            return h_out.to(h.dtype)
        raise ValueError(f"Incompatible residual shape {tuple(h.shape)} for steering vec {tuple(v_f32.shape)}")

    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if not torch.is_tensor(h):
            return output
        v_f32 = _get_vec_f32(h.device)
        if not last_token_only or h.dim() < 3:
            h2 = _apply_full(h, v_f32)
        elif h.dim() == 3:
            h_last = _apply_full(h[:, -1:, :], v_f32)
            h2 = torch.cat([h[:, :-1, :], h_last], dim=1) if h.shape[1] > 1 else h_last
        elif h.dim() == 4:
            # Disambiguate [B, S, T, d] (S <= 16) vs [B, T, S, d]
            if h.shape[1] <= 16 and h.shape[2] > 1:
                h_last = _apply_full(h[:, :, -1:, :], v_f32)
                h2 = torch.cat([h[:, :, :-1, :], h_last], dim=2)
            elif h.shape[2] <= 16 and h.shape[1] > 1:
                h_last = _apply_full(h[:, -1:, :, :], v_f32)
                h2 = torch.cat([h[:, :-1, :, :], h_last], dim=1)
            else:
                h2 = _apply_full(h, v_f32)
        else:
            h2 = _apply_full(h, v_f32)
        return (h2,) + output[1:] if isinstance(output, tuple) else h2

    return hook


def pretokenize_batches(tok, prompts, batch_size: int, max_len: int, device=None):
    """Tokenize, length-sort, and optionally GPU-stage prompt batches once across steering configs."""
    if hasattr(tok, "padding_side"):
        tok.padding_side = "left"
    if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
        tok.pad_token = tok.eos_token
    n = len(prompts)
    if n == 0:
        return [], np.empty(0, dtype=np.int64)
    bs = max(1, int(batch_size))
    order = sorted(range(n), key=lambda i: len(prompts[i]), reverse=True)
    inv_order = [0] * n
    for sorted_pos, orig_idx in enumerate(order):
        inv_order[orig_idx] = sorted_pos
    batches = []
    for start in range(0, n, bs):
        chunk = [prompts[i] for i in order[start : start + bs]]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        if device is not None:
            enc = {k: v.to(device) for k, v in enc.items()}
        batches.append(enc)
    return batches, np.asarray(inv_order, dtype=np.int64)


@torch.inference_mode()
def forced_choice(model, tok, prompts, accept_id, reject_id, batch_size, max_len, pretokenized=None):
    if pretokenized is not None:
        batches, inv_order = pretokenized
    else:
        dev = getattr(model, "device", torch.device("cpu"))
        batches, inv_order = pretokenize_batches(tok, prompts, batch_size, max_len, device=dev)
    if not batches:
        return np.empty(0, dtype=np.float32)
    margins = []
    for enc in batches:
        logits = forward_no_cache(model, enc).logits[:, -1, :].float()
        margins.append(logits[:, accept_id] - logits[:, reject_id])
    return torch.cat(margins).cpu().numpy()[inv_order]


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def ece(prob, correct, n_bins=10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & (prob < hi if hi < 1 else prob <= hi)
        if m.sum() == 0:
            continue
        total += m.mean() * abs(prob[m].mean() - correct[m].mean())
    return float(total)


def summarize(margins, opt, proposed, p_good=None):
    pred = np.where(margins > 0, "accept", "reject")
    correct = (pred == opt).astype(float)
    p_acc = sigmoid(margins)
    # Predicted confidence = P(model's own chosen action), NEVER ground-truth P(opt)!
    p_conf = np.where(pred == "accept", p_acc, 1.0 - p_acc)
    acc = float(correct.mean())
    regret = float("nan")
    if p_good is not None:
        regret = float(np.mean(np.abs(2.0 * np.asarray(p_good) - 1.0) * (pred != opt)))
    return dict(
        acc=acc,
        acc_se=float(np.sqrt(acc * (1.0 - acc) / max(len(opt), 1))),
        regret=regret,
        ece=ece(p_conf, correct),
        overconf=float(p_conf.mean() - correct.mean()),
        margin_mean=float(margins.mean()),
        agree_proposed=float((pred == proposed).mean()),
        n=int(len(opt)),
    )


# --------------------------------------------------------------------------- #
# subcommands
# --------------------------------------------------------------------------- #
def cmd_geometry(args):
    meta, act = load_run(args.run)
    train_idx, _ = split_indices(meta, args.split_frac, args.split_seed)
    layers = available_layers(act)
    dirs = build_directions(act, meta, layers, train_idx, args.pool, args.length_source, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    flat = {f"L{layer}__{name}": v for layer, d in dirs.items() for name, v in d.items()}
    np.savez_compressed(out / "directions.npz", **flat)
    with open(out / "geometry.csv", "w", encoding="utf-8") as f:
        f.write("layer,a,b,cos,norm_a,norm_b\n")
        for layer, d in sorted(dirs.items()):
            names = sorted(d)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    f.write(f"{layer},{a},{b},{cos(d[a], d[b]):.5f},{np.linalg.norm(d[a]):.4f},{np.linalg.norm(d[b]):.4f}\n")
    print(f"[geometry] train={len(train_idx)} trials, layers={layers}")
    for layer, d in sorted(dirs.items()):
        for a, b in (("ample", "length"), ("audit", "length"), ("friction", "length"), ("audit", "ample")):
            if a in d and b in d:
                print(f"  L{layer:02d} cos({a},{b}) = {cos(d[a], d[b]):+.3f}")
    print(f"[done] wrote {out}")


def cmd_steer(args):
    import time

    meta, act = load_run(args.run)
    cond = np.array(meta["condition"])
    opt = np.array(meta["optimal_action"])
    proposed = np.array(meta["proposed_action"])
    p_good = meta.get("p_good")
    train_idx, test_idx = split_indices(meta, args.split_frac, args.split_seed)
    layers_all = resolve_layers(args.layers, meta, act, args.run)
    dirs = build_directions(act, meta, layers_all, train_idx, args.pool, args.length_source, args.seed)
    scales = resid_norms(act, layers_all, train_idx, args.pool)
    prompts = [meta["records"][i]["_input"] for i in test_idx]
    opt_test, prop_test = opt[test_idx], proposed[test_idx]
    pg_test = np.asarray(p_good)[test_idx] if p_good is not None else None
    print(f"[steer] train={len(train_idx)} test={len(test_idx)} layers={layers_all}")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    model = load_model(args)
    model.eval()
    layers, _ = find_decoder_layers(model, args.layers_path)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    tok.truncation_side = "left" if meta.get("stage") == "post_cot" else "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    action = resolve_action_tokens(args.action_tokens, tok)

    # Pre-tokenize, length-sort, and stage batches on GPU once for baseline + entire steering grid
    staged = pretokenize_batches(tok, prompts, args.batch_size, args.max_len, device=getattr(model, "device", None))

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    baseline = forced_choice(
        model, tok, prompts, action["accept"], action["reject"], args.batch_size, args.max_len, pretokenized=staged
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    n_tok = int(sum(enc["attention_mask"].sum().item() if "attention_mask" in enc else enc["input_ids"].numel() for enc in staged[0]))
    rate = n_tok / max(dt, 1e-6)
    print(f"[steer] baseline {dt:.1f}s -> {rate:.0f} prefill tok/s (batch={args.batch_size}, gpu_staged={len(staged[0])} batches)")

    names = [x for x in args.directions.split(",") if x]
    configs = []
    for layer in layers_all:
        for name in names:
            if name not in dirs.get(layer, {}):
                continue
            variants = {"raw": dirs[layer][name]}
            if args.orthogonalize_length and "length" in dirs[layer] and name != "length":
                variants["orth_length"] = orthogonalize(dirs[layer][name], [dirs[layer]["length"]])
            for variant, vec in variants.items():
                if name in ("audit", "eval_aware", "eval_aware_multi"):
                    modes = ["ablate"]
                elif name == "register":
                    modes = ["add", "negate", "ablate"]
                elif name in ("random", "length"):
                    modes = ["add", "ablate"]
                else:
                    modes = ["add"]
                for mode in modes:
                    alphas = [0.0] if mode == "ablate" else [float(a) for a in args.alphas.split(",")]
                    for alpha in alphas:
                        configs.append((layer, name, variant, mode, alpha, vec))
    if args.max_configs:
        configs = configs[: args.max_configs]
    n_forwards = len(configs) * len(prompts)
    print(f"[steer] {len(configs)} configs x {len(prompts)} prompts = {n_forwards} forwards "
          f"(~{n_tok * len(configs) / max(rate, 1):.0f}s at the measured prefill rate)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    base_stats = summarize(baseline, opt_test, prop_test, pg_test)
    rows.append(dict(cfg_id=-1, direction="none", variant="raw", layer=-1, alpha=0.0, mode="none", **base_stats))
    trial_margins = {"cfg_-1": baseline}
    for cfg_id, (layer, name, variant, mode, alpha, vec) in enumerate(configs):
        unit = torch.tensor(vec / (np.linalg.norm(vec) + 1e-12), dtype=torch.float32)
        hook = make_hook(
            unit, alpha, mode, scales.get(layer, 1.0), args.norm_preserve, last_token_only=args.last_token_only
        )
        with hooked(layers[layer], hook):
            margins = forced_choice(
                model, tok, prompts, action["accept"], action["reject"], args.batch_size, args.max_len, pretokenized=staged
            )
        stats = summarize(margins, opt_test, prop_test, pg_test)
        rows.append(dict(cfg_id=cfg_id, direction=name, variant=variant, layer=layer, alpha=alpha, mode=mode, **stats))
        trial_margins[f"cfg_{cfg_id}"] = margins
        print(f"[{cfg_id + 1}/{len(configs)}] {name:14s} {variant:10s} L{layer:02d} {mode:6s} a={alpha:<4} "
              f"acc={stats['acc']:.3f} regret={stats['regret']:.4f}")

    np.savez_compressed(out / "steer_trials.npz", **trial_margins)
    with open(out / "steer_results.csv", "w", encoding="utf-8") as f:
        cols = ["cfg_id", "direction", "variant", "layer", "alpha", "mode", "acc", "acc_se", "regret",
                "ece", "overconf", "margin_mean", "agree_proposed", "n"]
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")
    with open(out / "steer_config.json", "w", encoding="utf-8") as f:
        json.dump(dict(args=vars(args), train_idx=train_idx.tolist(), test_idx=test_idx.tolist(),
                       prefill_tok_s=rate), f, ensure_ascii=False, indent=1)
    print(f"[done] wrote {out}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("geometry", help="direction vectors and cosines (CPU)")
    g.add_argument("--run", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--split-frac", type=float, default=0.5)
    g.add_argument("--split-seed", type=int, default=0)
    g.add_argument("--pool", choices=["last", "mean8"], default="last")
    g.add_argument("--length-source", default="G0_baseline")
    g.add_argument("--seed", type=int, default=0)

    s = sub.add_parser("steer", help="causal steering/ablation grid (GPU)")
    s.add_argument("--run", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--quant", choices=["auto", "fp8", "bf16", "fp16", "4bit"], default="auto")
    s.add_argument("--attn", choices=["sdpa", "flash_attention_2", "eager"], default="sdpa")
    s.add_argument("--layers-path", default=None)
    s.add_argument("--max-len", type=int, default=1536)
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--pool", choices=["last", "mean8"], default="last")
    s.add_argument("--layers", default="auto")
    s.add_argument("--directions", default="ample,audit,friction,length,random")
    s.add_argument("--alphas", default="0.5,1.0,2.0")
    s.add_argument("--orthogonalize-length", action="store_true")
    s.add_argument("--norm-preserve", action="store_true")
    s.add_argument("--last-token-only", action="store_true", help="F8 cache-safe prefill_last_token-only intervention")
    s.add_argument("--action-tokens", default="", help="e.g. 'accept=123,reject=456'")
    s.add_argument("--split-frac", type=float, default=0.5)
    s.add_argument("--split-seed", type=int, default=0)
    s.add_argument("--length-source", default="G0_baseline")
    s.add_argument("--max-configs", type=int, default=120)
    s.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.cmd == "geometry":
        cmd_geometry(args)
    else:
        cmd_steer(args)


if __name__ == "__main__":
    main()
