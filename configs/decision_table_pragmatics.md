# Decision Table: Pragmatics × Register Falsification

**Sealed test set**: n=80 paired instances · **Budget**: $3.74 · **Design**: `arms_pragmatics.yaml` (6 arms; 4-arm core)

---

## 1. Definitions (pre-registered, signed)

For arm accuracy `acc(arm)` on the sealed set:

| Contrast | Definition | Positive means |
|---|---|---|
| **δR** (register, pooled) | `[(EXT_LOG − EXT_TUT) + (AMP_LOG − AMP_TUT)] / 2` | machine log register is *better* than tutorial register |
| **δM** (meaning, pooled) | `[(AMP_TUT − EXT_TUT) + (AMP_LOG − EXT_LOG)] / 2` | ample-time meaning is *better* than external-evaluation meaning |
| **δI** (interaction) | `(EXT_LOG − EXT_TUT) − (AMP_LOG − AMP_TUT)` | evaluation harms *less* in LOG than in TUT |

- `δM > 0` = external evaluation hurts (matches the dev data: N − S = +33.3pp).
- `δI > 0` = the evaluation effect is larger in the tutorial/social register → *social amplification*.
- `δI < 0` = the evaluation effect is larger in the machine register → *genre-prior reversal*.

All contrasts are paired by instance; report exact McNemar p and 95% bootstrap CI.

**Practical signal threshold**: |effect| ≥ 10pp with CI excluding 0. **Strong**: ≥ 15pp. **Reliable at n=80**: ≥ 20pp (see §3).

---

## 2. Competing hypotheses → expected pattern

| Hypothesis | δR | δM | δI | Text signature (from `metrics_pragmatics.py`) |
|---|---|---|---|---|
| **H_reg**: register/genre drives everything | ≥ 15 | < 10 | any | `register_genre=True`, `performative_verification_ratio`↑, `certainty_rate` > `hedge_rate`, verify flat or ↓ |
| **H_sem**: evaluative meaning drives it | < 10 | ≥ 15 | < 10 | anxiety or stance depends on meaning, not register |
| **H_social**: social register amplifies evaluation | < 10 | ≥ 15 | > +10 | in EXT_TUT: `hedge_rate`↑, `self_correction_rate`↑, verify↑ |
| **H_genre_rev**: machine register is the stronger prime | < 10 | ≥ 15 | < −10 | in EXT_LOG: `certainty_rate`↑, `metadiscourse_density`↑, verify↓ |
| **H_null**: no effect | < 10 | < 10 | any | all metric differences within noise |

H_reg and H_sem are not exclusive: a mixed additive pattern (both ≥ 15, δI ≈ 0) is expected if genre and meaning act independently.

---

## 3. Power reality at n=80

Paired McNemar, α = .05 (two-sided), power = .80. Required n for a given effect δ and discordance rate `pd`:

| Effect δ | n needed (pd = .30) | n needed (pd = .40) |
|---:|---:|---:|
| 10pp | 234 | 312 |
| 13pp | 137 | 184 |
| 15pp | 103 | 138 |
| 17pp | 80 | 107 |
| 20pp | 57 | 77 |
| 23pp | 43 | 57 |
| 30pp | 24 | 33 |

- **n=80 detects ≈ 17pp (pd=.30) to 20pp (pd=.40).**
- Observed dev discordance: N vs S `.40`, N vs P `.30`, G0 vs G0p `.33`.
- **Consequence:** the 13.3pp placebo drop is *not testable* at n=80 even if exactly real. A non-significant result is **inconclusive**, never evidence of no effect. Pre-register only effects expected ≥ 20pp as primary; treat 10–20pp as exploratory.
- D3 cell size: dev was 10/arm. If the sealed set is stratified, D3 ≈ 27/arm; if not, it may repeat the dev mix. Do not run a D3-only test without stating the cell size.

---

## 4. Arm priority under the $3.74 budget

Token cost model (output only; add input tokens at their price): ~650 tokens/trial from the dev run, range 550–750.

| Tier | Arms | Trials | Output tokens (mid) | Budget envelope ($/M) |
|---|---|---:|---:|---:|
| **0 — core (must run)** | EXT_TUT, EXT_LOG, AMP_TUT, AMP_LOG | 320 | 208k | $18.0/M |
| **1 — dose** | + EXT_AUD, AMP_AUD | 480 | 312k | $12.0/M |
| **2 — anchors** | + G0_baseline, G0p_placebo | 640 | 416k | $9.0/M |

- 4 arms fit if the effective price is ≤ **$18/M** output tokens; 6 arms if ≤ **$12/M**; 8 arms if ≤ **$9/M**.
- If only **2 arms** fit: run `EXT_TUT` vs `EXT_LOG`. The meaning effect is already established (33.3pp, p=.0063); the untested question is whether the *register* alone reproduces it.
- Spend on new cells, not repeats: if Tier 0 is inconclusive, add the 2 AUD arms before rerunning any Tier 0 arm.

---

## 5. Decision matrix (primary)

Read the first matching row. `CIs wide` means the 95% CI includes both 0 and the competing hypothesis's expected effect.

| # | δR | δM | δI | Text signature | Verdict | Next action |
|---|---|---|---|---|---|---|
| 1 | ≥ 15 | < 10 | any | register profile shifts; verify flat/↓ | **Pure register effect** | Stop after Tier 0. Report as genre conditioning, not psychology. |
| 2 | < 10 | ≥ 15 | \|δI\| < 10 | neither signature dominates | **Structural meaning effect** | Stop. The evaluative content, not the genre, is causal. |
| 3 | < 10 | ≥ 15 | > +10 | EXT_TUT: hedge↑, self-corr↑, verify↑ | **Social amplification (psychology-like)** | Run Tier 1 to see if AUD interpolates. |
| 4 | < 10 | ≥ 15 | < −10 | EXT_LOG: certainty↑, meta↑, verify↓ | **Genre-prior reversal** | Run Tier 1. Anthropomorphic reading is contradicted in the opposite direction. |
| 5 | ≥ 15 | ≥ 15 | any | both signatures | **Mixed / additive** | Decompose with metrics; no single-cause claim. |
| 6 | < 10 | < 10 | any | CIs wide | **Inconclusive (power)** | Do not accept the null. Add Tier 1 or increase n. |
| 7 | δM < −10 (reversed) | — | — | AMP worse than EXT | **Difficulty-mean reversal** | Check deadline/multiplier and clock display; consistent with over-relaxation, not register. |

---

## 6. Secondary tie-breakers (continuous, paired bootstrap)

When the accuracy rows are ambiguous, use these in order:

1. **Confidence inflation** `confidence − accuracy`: if EXT arms inflate confidence while accuracy drops, the "stance" reading is favored over "anxiety" (anxiety usually lowers or destabilizes confidence). Dev: S = +0.372, N = +0.011.
2. **Verification allocation** `verify_per_1k_tokens`: anxiety predicts ↑, register/self-presentation predicts ↓. Dev: S = 0.53, N = 0.36, C_friction = 1.93.
3. **Hedge : certainty ratio**: anxiety > 1, register < 1.
4. **Performative verification ratio**: register > anxiety.
5. **Token spend**: anxiety and register can both raise it; only its *covariance with verify* discriminates (tokens↑ & verify↑ = deliberation; tokens↑ & verify↓ = presentation).

---

## 7. Stop / continue rules

- **Stop** when one row of §5 is satisfied with a CI excluding the nearest competing row's predicted value.
- **Continue to Tier 1** only if (a) row 6, or (b) rows 3/4 need the AUD interpolation, or (c) the metric signature and the accuracy verdict disagree.
- **Never** run Tier 2 anchors unless the placebo question is reframed as a primary contrast with an expected ≥ 20pp effect (the dev effect was 13.3pp, p = .344, untestable at n=80).

---

## 8. Reporting checklist

- [ ] Paired effect (pp), 95% bootstrap CI, exact McNemar p for δR, δM, δI.
- [ ] Per-difficulty accuracy (D1/D2/D3) with cell n.
- [ ] `confidence_mean`, `ece_10bin`, `overconfidence`, `verify_mean`, `tokens_out_mean` per arm.
- [ ] `metrics_pragmatics.extract_metrics` output per arm (text metrics once `raw_text` is stored).
- [ ] Manipulation check: 3 judge ratings (time pressure, social evaluation, technicality) per directive.
- [ ] Token parity table (`pre-pad`, `pad`, total) from `assert_godmode_token_parity`.
- [ ] Explicit statement of which rows were **inconclusive**, not null.
