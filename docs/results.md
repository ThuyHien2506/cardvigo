# Results so far: M0, M1, M2 (+ M0-ASL)

Task: multi-label emotion detection on ViGoEmotions (28 labels; train/val/test = 16,531 / 2,066 / 2,067), backbone ViSoBERT.
Reference: the paper reports Macro-F1 = **0.6150** for the ViSoBERT baseline.

**Status: every run is a single seed (42). Differences below about 1 point are within seed noise and must not be read as real gains.**
Seeds 13 and 2026 have not been run yet. Test numbers come from the epoch selected on val; no model or decoder was chosen on test.

---

## 1. Comparison table (test set, seed 42)

Decoders: **D0** = threshold 0.5 (baseline protocol), **D2** = per-class thresholds tuned on val, **D3** = top-k with k = argmax of the count head Q.
"Under" and "Over" are the shares of test samples with fewer / more predicted labels than gold labels. Card MAE is the mean absolute error of the predicted number of labels (gold mean = 1.91).

| Model | Loss | Decoder | Macro-F1 | Macro-P | Macro-R | Card MAE | Under | Over | Exact match | Val F1 (selected epoch) |
|---|---|---|---|---|---|---|---|---|---|---|
| **M0** (baseline) | WBCE | **D0** | **0.6125** | 0.585 | 0.646 | 0.699 | 19.9% | 34.7% | 0.269 | 0.6232 (ep 12) |
| M0 | WBCE | D2 | 0.6131 | 0.598 | 0.639 | 0.687 | 20.2% | 34.1% | 0.263 | – |
| M0-ASL | ASL | D0 | 0.6118 | 0.571 | 0.663 | 0.741 | 18.1% | 38.8% | 0.247 | 0.6103 (ep 10) |
| M1, λ=0.5 | WBCE + count CE | D0 | 0.5985 | 0.548 | 0.663 | 0.799 | 15.9% | 42.8% | 0.245 | 0.6034 (ep 12, D3) |
| M1, λ=0.5 | WBCE + count CE | D3 | 0.5897 | 0.602 | 0.581 | 0.509 | 24.4% | 21.8% | 0.277 | 0.6034 (ep 12, D3) |
| **M1, λ=0.1** | WBCE + count CE | D0 | **0.6128** | 0.583 | 0.649 | 0.714 | 19.5% | 35.6% | 0.268 | 0.6045 (ep 12, D3) |
| M1, λ=0.1 | WBCE + count CE | D3 | 0.6018 | 0.622 | 0.586 | **0.497** | 24.7% | **20.4%** | 0.280 | 0.6045 (ep 12, D3) |
| **M2**, λ=0.1, μ=0.1 | + consistency | D0 | **0.6140** | 0.591 | 0.643 | 0.692 | 20.1% | 34.4% | 0.260 | 0.6078 (ep 9, D3) |
| M2, λ=0.1, μ=0.1 | + consistency | D3 | 0.5988 | 0.602 | 0.599 | 0.517 | 21.5% | 24.6% | 0.270 | 0.6078 (ep 9, D3) |

Reading the table:
- On Macro-F1, **M0, M1 (λ=0.1) and M2 are indistinguishable under D0** (0.6125 / 0.6128 / 0.6140). The proposed method does **not** improve Macro-F1 over the baseline in these experiments.
- Count-head decoders (D3) lower the label-count error and over-prediction (Card MAE 0.70 → 0.50, Over 34.7% → 20.4%), but Macro-F1 drops about 1 point because under-prediction rises.
- M0 reproduces the paper: 0.6125 vs 0.6150.
- Val F1 uses each model's own selection rule (M0/M0-ASL: threshold 0.5; M1/M2: D3), so val numbers are not directly comparable across rows.

---

## 2. Models

Shared setup: ViSoBERT (`uitnlp/visobert`) + pooler_output + dropout 0.2; AdamW lr 5e-5, batch 32 (16 × 2 accumulation), 12 epochs, linear schedule with 1 warmup epoch, max_len 200, fp16, pyvi word segmentation, SentencePiece tokenizer (see note in Section 6). Hardware: RTX 3050 laptop, about 41–45 minutes per run.

### M0: baseline
- Single emotion head `Linear(768, 28)`, weighted BCE with pos_weight = (N − n_j) / n_j, threshold 0.5.
- Test Macro-F1 under D0 / D1 (one global threshold, 0.55) / D2: **0.6125 / 0.6109 / 0.6131**.
- Tuning the threshold on val gives no gain.
- Behaviour: over-predicts (34.7%; 50% of single-label samples), while under-prediction grows with the number of gold labels (c=1: 2%, c=2: 21%, c=3: 44%, c≥4: 55%).
- Mean sum of probabilities = 2.42 vs mean gold count 1.91.
- Per-cardinality F1: c=1 0.486, c=2 0.617, c=3 0.614, c≥4 0.590. Label groups (head / medium / tail): 0.641 / 0.620 / 0.573.

### M1: count head, cross-entropy only (μ = 0)
- Adds `Linear(768, 5)` on the same shared representation, predicting Q(k|x) for k = 1..5. Loss = WBCE + λ · CE(Q, c).
- Epoch selected by val F1 under D3.

| | λ=0.5 | λ=0.1 |
|---|---|---|
| Val F1 (D3) | 0.6034 | **0.6045** |
| Test D0 / D2 | 0.5985 / 0.6097 | **0.6128** / 0.6148 |
| Test D3 (top-k, k = argmax Q) | 0.5897 | 0.6018 |
| Test D4 (k = round E_Q[k]) | 0.5906 | 0.6010 |
| Test D5 (D3 + prob. floor) | 0.5916 | 0.6035 |
| Card MAE (D3) | 0.509 | 0.497 |
| Under / Over (D3) | 24.4% / 21.8% | 24.7% / 20.4% |
| Count-head accuracy | 0.537 | 0.549 |

- **λ=0.5 hurt the emotion branch** (D0 0.5985 vs 0.6125). λ=0.1 recovers it (D0 0.6128), so λ=0.1 was chosen on val.
- **The count head is weak.** Accuracy is about 0.55, while always predicting k=2 gives 0.458. It never predicts k=5 and rarely k=4: predicted k = 1..5 counts are [598, 1216, 245, 8, 0] against gold [695, 946, 360, 55, 11] (λ=0.1).
- It overfits: count CE on train falls to about 0.01 while val accuracy stays near 0.55 from epoch 3.
- Top-k under-predicts high-cardinality samples (D3 under-prediction: c=3: 71%, c≥4: 95% for λ=0.1).
- Tail-label F1 (D3): 0.563 for λ=0.1 (0.541 for λ=0.5) vs 0.573 for M0.

### M2: proposed method (count head + consistency loss)
- Loss = WBCE + λ · CE(Q, c) + μ · (Σ_j P_j − E_Q[k])². Run: λ=0.1, μ=0.1.
- Only μ=0.1 has been run. **μ=0.01 is still untested**, so μ is not tuned.

| | M1 (λ=0.1) | M2 (λ=0.1, μ=0.1) |
|---|---|---|
| Val F1 (D3) | 0.6045 (ep 12) | 0.6078 (ep 9) |
| Test D0 | 0.6128 | 0.6140 |
| Test D2 | 0.6148 | 0.6147 |
| Test D3 / D4 / D5 | 0.6018 / 0.6010 / 0.6035 | 0.5988 / 0.6024 / 0.6032 |
| Card MAE (D3) | 0.497 | 0.517 |
| Under / Over (D3) | 24.7% / 20.4% | 21.5% / 24.6% |
| Recall (D3) | 0.586 | 0.599 |
| Count-head accuracy | 0.549 | 0.539 |
| Under-prediction D3, c=3 / c≥4 | 71% / 95% | 62% / 94% |
| Tail F1 (D3) | 0.563 | 0.545 |

- The consistency term does what it was designed to do: its training value drops to 0.08 (0.55 for M1, where the term is only logged), so the two branches agree more.
- Effect on results is small. Under-prediction at c=3 falls from 71% to 62% and recall rises slightly, but over-prediction and Card MAE get worse, so Macro-F1 does not change.
- The count head learns late (val accuracy 0.003 at epoch 1) and ends no better than in M1.
- Mean sum of probabilities is 2.44 (M0: 2.42), so the term does not bring the sum closer to the gold count of 1.91.

### M0-ASL: baseline with Asymmetric Loss (extra experiment, not part of M0–M4)
- Replaces WBCE with ASL (γ- = 4, γ+ = 1, clip = 0.05, paper defaults, untuned).
- Test Macro-F1 D0 / D1 / D2: 0.6118 / 0.6098 / 0.6088 (M0: 0.6125 / 0.6109 / 0.6131). Val is lower (0.6103 vs 0.6232).
- Tail F1 0.576 vs 0.573: no meaningful gain.
- Probabilities are inflated (mean sum 4.64), so D0 over-predicts more (38.8%).
- Conclusion: no benefit. WBCE stays as the baseline loss.

---

## 3. Additional decoder experiments (code removed)

Three post-hoc decoders were tried on the saved probabilities and then deleted from the repo because none was selected. The rule, fixed in advance, was: pick a new decoder only if it beats D0 on val by at least 0.005.

- A1 (union): `{P ≥ τ} ∪ top-k̂`
- A2 (soft threshold): `t(x) = a − b·(E_Q[k] − 1)`, with b ≥ 0
- A3 (calibrated k): logistic regression on the probability vector (and Q) predicts k, then top-k

| Model | Val: D0 / A1 / A2 / A3 | Test: D0 / A1 / A2 / A3 |
|---|---|---|
| M0 | 0.6232 / – / – / 0.6072 | 0.6125 / – / – / 0.5979 |
| M1 (λ=0.1) | 0.6211 / 0.6198 / 0.6211 / 0.6090 | 0.6128 / 0.6103 / 0.6120 / 0.6002 |
| M2 (λ=0.1, μ=0.1) | 0.6242 / 0.6182 / 0.6239 / 0.6066 | 0.6140 / 0.6095 / 0.6139 / 0.5995 |

- None passed the rule, so D0 stays the main decoder.
- A2 selected b = 0, i.e. it reduced to D0: Q adds no information for setting the threshold.
- A3 lowers over-prediction (M0: 34.7% → 20.0%) but Macro-F1 falls about 1.2 points. Predicting k from the probability vector alone (M0) is as accurate as the count head (about 52–55%), so the cardinality is hard to predict from text.

---

## 4. Findings so far (honest summary)

1. M0 reproduces the paper baseline (0.6125 vs 0.6150).
2. Neither M1 nor M2 beats M0 on Macro-F1 (seed 42, differences ≤ 0.2 points under D0, within noise).
3. The count head reduces over-prediction and label-count error (Card MAE 0.70 → 0.50), but with hard top-k decoding it **lowers** Macro-F1 by about 1 point because high-cardinality samples are under-predicted.
4. The count head is near the "predict the common count" level (accuracy about 0.55), so the label count is poorly predictable from text. This is the main bottleneck, and it limits both the top-k decoders and the consistency term.
5. The consistency loss produces a small, correctly-directed effect (less under-prediction at c=3, higher recall) but not an F1 gain.
6. Three post-hoc decoders (A1–A3) and ASL did not improve Macro-F1.

## 5. Not done yet

- M2 with μ=0.01 (to finish the val-only tuning of μ).
- Extra seeds 13 and 2026 for M0, M1 and M2, which are needed to say whether any gap is real.
- M3 (direct (ΣP − c)² without a count head) and M4 (ML-Net style two-stage) controls.
- Low-resource experiments (25 / 50 / 75 / 100% of the training data).
- Qualitative error analysis.

## 6. Reproducibility notes

- Tokenizer: the `AutoTokenizer` in transformers 5.x gave different token ids from the raw SentencePiece model, and the first M0 run reached only 0.5602. All runs here use `src/tokenization.py` (direct SentencePiece, fairseq offset +1), which matches SentencePiece on all 16,531 training texts.
- Run folders: `results/m0/seed42`, `results/m0_asl/seed42`, `results/m1/seed42` (λ=0.5), `results/m1_lam0.1/seed42`, `results/m2_lam0.1_mu0.1/seed42`. Each holds `run.json`, `eval.json`, the saved probabilities, and `best.pt`. Logs are in `logs/`.
- The λ=0.5 vs 0.1 choice was made on val; the A1–A3 numbers in Section 3 were computed once and are not stored in the repo.
