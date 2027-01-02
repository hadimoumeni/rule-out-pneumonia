"""One function per experiment. Each takes logits and labels and returns plain dicts.

Logits are keyed logits[model][split], where model is "seed0".."seedN" or "ensemble"
and split is a Split.name such as "source/test". Test splits only ever feed the
metrics; every fitted quantity (temperature, thresholds) comes from tune or calib.
"""

from dataclasses import asdict
from typing import Any

import numpy as np

from rule_out.calibrate import fit_temperature, probabilities
from rule_out.conformal import decide, fit_thresholds, miss_rate_beta
from rule_out.metrics import (
    Metric,
    auroc,
    bootstrap,
    deferral_rate,
    ece,
    false_flag_rate,
    miss_rate,
    sensitivity,
    specificity,
)
from rule_out.shift import shift_alarm

Logits = dict[str, dict[str, np.ndarray]]
Labels = dict[str, np.ndarray]

DECISION_METRICS: dict[str, Metric] = {
    "miss_rate": miss_rate,
    "false_flag_rate": false_flag_rate,
    "deferral_rate": deferral_rate,
}


def add_ensemble(logits: Logits) -> Logits:
    """Mean logit over all seed models, per split."""
    seeds = [m for m in logits if m.startswith("seed")]
    splits = logits[seeds[0]].keys()
    ensemble = {s: np.mean([logits[m][s] for m in seeds], axis=0) for s in splits}
    return {**logits, "ensemble": ensemble}


def seed_summary(per_model: dict[str, dict[str, Any]], key: str) -> dict[str, float]:
    """Mean and sd of a point estimate across seed models."""
    values = [r[key]["value"] for m, r in per_model.items() if m.startswith("seed")]
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}


def baseline(logits: Logits, labels: Labels, test: str, n_boot: int) -> dict[str, dict[str, Any]]:
    """Experiment A: discrimination and calibration on a test split."""
    y = labels[test]
    results: dict[str, dict[str, Any]] = {}
    for model, by_split in logits.items():
        temperature = fit_temperature(by_split["source/tune"], labels["source/tune"])
        raw, scaled = probabilities(by_split[test]), probabilities(by_split[test], temperature)
        results[model] = {
            "temperature": temperature,
            "auroc": asdict(bootstrap(auroc, raw, y, n_boot)),
            "sensitivity": asdict(bootstrap(sensitivity, raw, y, n_boot)),
            "specificity": asdict(bootstrap(specificity, raw, y, n_boot)),
            "ece_before": asdict(bootstrap(ece, raw, y, n_boot)),
            "ece_after": asdict(bootstrap(ece, scaled, y, n_boot)),
        }
    return results


def decision_rates(
    logits: np.ndarray,
    labels: np.ndarray,
    calib_logits: np.ndarray,
    calib_labels: np.ndarray,
    alpha: float,
    beta: float,
    n_boot: int,
) -> dict[str, Any]:
    """Fit thresholds on calibration data, then measure decisions on another split."""
    thresholds = fit_thresholds(calib_logits, calib_labels, alpha, beta)
    decisions = decide(logits, thresholds)
    out: dict[str, Any] = {"alpha": alpha, "beta": beta, **asdict(thresholds)}
    for name, metric in DECISION_METRICS.items():
        out[name] = asdict(bootstrap(metric, decisions, labels, n_boot))
    theory = miss_rate_beta(alpha, int((calib_labels == 1).sum()))
    out["theory_miss"] = (
        None
        if theory is None
        else {
            "mean": float(theory.mean()),
            "low": float(theory.ppf(0.025)),
            "high": float(theory.ppf(0.975)),
        }
    )
    return out


def promise_vs_reality(
    logits: Logits,
    labels: Labels,
    models: list[str],
    test: str,
    alpha_grid: list[float],
    beta: float,
    n_boot: int,
) -> dict[str, list[dict[str, Any]]]:
    """Experiment B: promised vs actual miss rate across alpha, thresholds from calib."""
    calib = "source/calib"
    return {
        model: [
            decision_rates(
                logits[model][test],
                labels[test],
                logits[model][calib],
                labels[calib],
                alpha,
                beta,
                n_boot,
            )
            for alpha in alpha_grid
        ]
        for model in models
    }


def stress_test(
    logits: Logits,
    labels: Labels,
    models: list[str],
    conditions: list[str],
    alpha: float,
    beta: float,
    n_boot: int,
) -> dict[str, dict[str, Any]]:
    """Experiment D: corrupted copies of a test split, thresholds from clean calib."""
    calib = "source/calib"
    return {
        model: {
            condition: decision_rates(
                logits[model][condition],
                labels[condition],
                logits[model][calib],
                labels[calib],
                alpha,
                beta,
                n_boot,
            )
            for condition in conditions
        }
        for model in models
    }


def label_free_alarm(
    logits: Logits,
    labels: Labels,
    model: str,
    targets: list[str],
    n_null: int,
    level: float,
) -> dict[str, dict[str, Any]]:
    """Shift alarm from unlabelled target scores. Target labels are only used to report
    the true prevalence next to the fitted one."""
    calib = "source/calib"
    return {
        target: {
            **asdict(
                shift_alarm(
                    logits[model][target], logits[model][calib], labels[calib], n_null, level
                )
            ),
            "true_prevalence": float(labels[target].mean()),
        }
        for target in targets
    }
