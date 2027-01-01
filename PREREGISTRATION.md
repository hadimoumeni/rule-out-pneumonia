# Pre-registration

This file fixes the analysis before any model is evaluated on a test split. Its git
commit date is the proof. Any later change goes in **Deviations** at the bottom, with
a date and a reason. Nothing above that section is edited after it is committed.

At the time of commit, no model has been scored on `source/test` or `external/test`.
The only contact with test data so far is the class counts in `reports/class_counts.json`.

## Question

A chest X-ray model promises to wrongly clear at most 5% of pneumonia cases. Does that
promise hold on new data, and if it breaks, how many local labelled images repair it?

## Data and roles

| split | source | used for |
|---|---|---|
| `source/fit` | PneumoniaMNIST train, 85% stratified (seed 0) | training |
| `source/tune` | PneumoniaMNIST train, 15% | early stopping, temperature |
| `source/calib` | PneumoniaMNIST val | conformal thresholds |
| `source/test` | PneumoniaMNIST test | evaluation only |
| `external/recal` | ChestMNIST val, pneumonia vs no finding | threshold repair only |
| `external/test` | ChestMNIST test, pneumonia vs no finding | evaluation only |

ChestMNIST: positive = pneumonia label present; negative = all 14 labels zero; all other
images excluded. The model never trains on ChestMNIST.

## Models

- ResNet-18, 1-channel 3x3 stem, no max-pool, one logit, trained from scratch at 64 px.
- Hyperparameters are those in `configs/default.yaml` at this commit. They were set in
  advance and are not tuned.
- Five seeds (0 to 4), same data split, different initialisation and batch order.
- **Single model = seed 0**, fixed now. It is not chosen as the best seed.
- **Ensemble = mean logit of the five seeds.**
- Score s(x) = logit. Temperature T is fitted on `source/tune` by minimising NLL. T does
  not change any decision, because it preserves score order.

## Decision rule

Class-conditional split conformal, as in `src/rule_out/conformal.py`:
t_pos = k-th smallest calibration positive score, k = floor(alpha (n_pos + 1));
t_neg = k-th largest calibration negative score, k = floor(beta (n_neg + 1)).
CLEAR if only s < t_pos; FLAG if only s > t_neg; otherwise DEFER.
Defaults alpha = 0.05, beta = 0.10.

**Miss rate** = share of pneumonia cases sent to CLEAR.
**False-flag rate** = share of normal cases sent to FLAG.
**Deferral rate** = share of all cases sent to DEFER.

## Hypotheses and how they are judged

The promise is **broken** at a given alpha if the lower end of the 95% bootstrap interval
of the miss rate is above alpha. It **holds** otherwise. Because a single calibration
set gives a miss rate that varies by chance, each result is also compared with the exact
distribution Beta(k, n_pos + 1 - k) of the miss rate over calibration draws.

- **H1.** On `source/test`, the promise holds at alpha = 0.05 for the single model and
  the ensemble.
- **H2.** On `external/test`, the promise is broken at alpha = 0.05. This is a
  prediction, not a requirement: if it holds, that is reported.
- **H3.** At alpha = 0.05 on `source/test`, the ensemble defers fewer cases than the
  single model.
- **H4.** Recalibrating with n external positives and n external negatives restores
  the promise on `external/test` for some n at or below 133.

## Experiments

- **A. Baseline** on `source/test`: AUROC, sensitivity and specificity at probability
  0.5, and ECE (15 equal-width bins) before and after temperature scaling.
- **B. Promise vs reality:** alpha = 0.01, 0.02, ..., 0.20 with beta = 0.10, on
  `source/test` and `external/test`. Report miss, deferral and false-flag rates.
- **C. Risk-coverage:** single model, ensemble, and random deferral, on `source/test`.
- **D. Stress test** on `source/test`, thresholds unchanged, at these strengths:
  - Gaussian blur, sigma = 0.5, 1.0, 2.0 px
  - Gaussian noise, std = 0.02, 0.05, 0.10 (pixel range 0 to 1)
  - Contrast, scaled around the image mean by 0.8, 0.6, 0.4
  - Brightness, +0.05, +0.10, +0.20 (pixel range 0 to 1, clipped)
- **E. Repair:** n = 10, 20, 40, 80, 133 positives from `external/recal`, with an equal
  number of negatives; 200 random draws per n; no retraining. Report the mean miss and
  deferral rates on `external/test`. Also report a high-confidence version that picks
  the largest k with P(miss > alpha) at most 0.10 under Beta(k, n + 1 - k).
  At n = 10 and alpha = 0.05, k = 0, so nothing can be CLEAR. This is expected.

## Secondary analyses

- **Label-shift check.** Pneumonia prevalence differs sharply between source and
  external data. Class-conditional thresholds do not depend on prevalence, so any
  broken promise is attributed to image or label differences, not to prevalence.
- **Label-free alarm.** Using unlabelled `external/recal` scores only: fit a prevalence
  p so that p F_pos + (1 - p) F_neg best matches them (F = calibration score
  distributions per class), by minimum Kolmogorov-Smirnov distance. Raise the alarm if
  that distance exceeds the 99th percentile of the same statistic on samples drawn from
  the fitted mixture. As a control, run the same check on `source/test` without labels.
- **Heatmaps.** Grad-CAM on the last residual stage of the seed 0 model. Report the
  share of heat within the outer eighth of each image edge (where text markers sit),
  for source vs external images and for missed vs correctly deferred pneumonia cases.
  Sanity check: compare against a model with randomised weights; the maps should change.

## Uncertainty

- 95% percentile bootstrap intervals, 2000 resamples of test images, for all headline
  metrics.
- Seed variation reported as mean and standard deviation over the five seeds.

## Never done

- Using a test split to pick a model, seed, temperature, threshold or setting.
- Training on any ChestMNIST image.
- Reporting a number that was not produced by the committed code.

## Deviations

None yet.
