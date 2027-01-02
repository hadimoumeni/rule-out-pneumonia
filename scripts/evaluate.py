"""Score saved models and run the experiments. Writes JSON results to reports_dir."""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rule_out.config import Config, load_config
from rule_out.data import Split, load_external, load_source
from rule_out.experiments import (
    Logits,
    add_ensemble,
    baseline,
    decision_rates,
    label_free_alarm,
    promise_vs_reality,
    seed_summary,
    stress_test,
)
from rule_out.model import load_model, pick_device, predict_logits, to_tensor
from rule_out.shift import corrupt


def collect_logits(cfg: Config, splits: list[Split], device: torch.device) -> Logits:
    logits: Logits = {}
    for seed in cfg.seeds:
        model = load_model(cfg.out_dir / f"seed{seed}.pt", device)
        logits[f"seed{seed}"] = {
            s.name: predict_logits(model, to_tensor(s.images, device)) for s in splits
        }
    return add_ensemble(logits)


def fmt(estimate: dict[str, float]) -> str:
    return f"{estimate['value']:.3f} [{estimate['low']:.3f}, {estimate['high']:.3f}]"


def write(path: Path, result: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}")


def run_baseline(cfg: Config, logits: Logits, labels: dict[str, np.ndarray]) -> None:
    per_model = baseline(logits, labels, "source/test", cfg.eval.n_bootstrap)
    seeds = {k: seed_summary(per_model, k) for k in ("auroc", "ece_before", "ece_after")}
    write(cfg.reports_dir / "experiment_a.json", {"models": per_model, "seed_summary": seeds})
    print("\nA. baseline on source/test")
    for model, r in per_model.items():
        print(
            f"  {model:9s} AUROC {fmt(r['auroc'])}  sens {fmt(r['sensitivity'])}  "
            f"spec {fmt(r['specificity'])}  ECE {fmt(r['ece_before'])} -> "
            f"{fmt(r['ece_after'])} (T={r['temperature']:.2f})"
        )


def run_promise(cfg: Config, logits: Logits, labels: dict[str, np.ndarray], test: str) -> None:
    e, calib = cfg.eval, "source/calib"
    models = [f"seed{e.single_seed}", "ensemble"]
    curves = promise_vs_reality(logits, labels, models, test, e.alpha_grid, e.beta, e.n_bootstrap)
    at_alpha = {
        m: decision_rates(
            logits[m][test],
            labels[test],
            logits[m][calib],
            labels[calib],
            e.alpha,
            e.beta,
            e.n_bootstrap,
        )
        for m in logits
        if m.startswith("seed")
    }
    seeds = {
        k: seed_summary(at_alpha, k) for k in ("miss_rate", "deferral_rate", "false_flag_rate")
    }
    name = test.split("/")[0]
    write(cfg.reports_dir / f"experiment_b_{name}.json", {"curves": curves, "seed_summary": seeds})
    print(f"\nB. promise vs reality on {test} (beta={e.beta})")
    for model in models:
        row = next(r for r in curves[model] if np.isclose(r["alpha"], e.alpha))
        print(
            f"  {model:9s} alpha {e.alpha:.2f}: miss {fmt(row['miss_rate'])}  "
            f"defer {fmt(row['deferral_rate'])}  false flag {fmt(row['false_flag_rate'])}"
        )
    print(
        f"  across seeds: miss {seeds['miss_rate']['mean']:.3f} ± {seeds['miss_rate']['sd']:.3f}, "
        f"defer {seeds['deferral_rate']['mean']:.3f} ± {seeds['deferral_rate']['sd']:.3f}"
    )


def stress_splits(cfg: Config, test: Split) -> list[Split]:
    return [
        Split(f"stress/{kind}/{strength}", corrupt(test.images, kind, strength), test.labels)
        for kind, strengths in cfg.eval.stress.items()
        for strength in strengths
    ]


def run_stress(cfg: Config, logits: Logits, labels: dict[str, np.ndarray]) -> None:
    e = cfg.eval
    models = [f"seed{e.single_seed}", "ensemble"]
    conditions = ["source/test", *(s for s in labels if s.startswith("stress/"))]
    result = stress_test(logits, labels, models, conditions, e.alpha, e.beta, e.n_bootstrap)
    write(cfg.reports_dir / "experiment_d.json", result)
    print(f"\nD. stress test on source/test (alpha={e.alpha}), ensemble")
    for condition, r in result["ensemble"].items():
        print(f"  {condition:24s} miss {fmt(r['miss_rate'])}  defer {fmt(r['deferral_rate'])}")


def run_alarm(cfg: Config, logits: Logits, labels: dict[str, np.ndarray]) -> None:
    e = cfg.eval
    targets = ["source/test", "external/recal"]
    result = label_free_alarm(
        logits, labels, "ensemble", targets, e.alarm_null_draws, e.alarm_level
    )
    write(cfg.reports_dir / "shift_alarm.json", result)
    print(f"\nLabel-free shift alarm (ensemble, level {e.alarm_level})")
    for target, r in result.items():
        print(
            f"  {target:16s} KS {r['statistic']:.3f}  p {r['p_value']:.3f}  "
            f"alarm {r['alarm']}  prevalence fitted {r['prevalence']:.3f} "
            f"true {r['true_prevalence']:.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    cfg = load_config(parser.parse_args().config)

    source = load_source(cfg.image_size, cfg.data_root)
    external = load_external(cfg.image_size, cfg.data_root)
    splits = [source["tune"], source["calib"], source["test"], *external.values()]
    splits += stress_splits(cfg, source["test"])
    logits = collect_logits(cfg, splits, pick_device())
    labels = {s.name: s.labels for s in splits}

    run_baseline(cfg, logits, labels)
    run_promise(cfg, logits, labels, "source/test")
    run_promise(cfg, logits, labels, "external/test")
    run_stress(cfg, logits, labels)
    run_alarm(cfg, logits, labels)


if __name__ == "__main__":
    main()
