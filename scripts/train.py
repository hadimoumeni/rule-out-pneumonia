"""Train one model per seed on source/fit, early-stopped on source/tune."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from rule_out.config import load_config
from rule_out.data import load_source, subsample
from rule_out.model import pick_device, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    cfg = load_config(parser.parse_args().config)

    source = load_source(cfg.image_size, cfg.data_root)
    fit = subsample(source["fit"], cfg.subset)
    tune = subsample(source["tune"], cfg.subset)
    device = pick_device()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} size={cfg.image_size} fit={len(fit.labels)} tune={len(tune.labels)}")

    for seed in cfg.seeds:
        start = time.perf_counter()
        model, history = train(fit, tune, cfg.train, seed, device)
        torch.save(model.state_dict(), cfg.out_dir / f"seed{seed}.pt")
        (cfg.out_dir / f"seed{seed}_history.json").write_text(json.dumps(asdict(history)) + "\n")
        best = history.tune_loss[history.best_epoch]
        print(
            f"seed {seed}: best epoch {history.best_epoch + 1}/{len(history.tune_loss)}, "
            f"tune loss {best:.4f}, {time.perf_counter() - start:.0f}s"
        )


if __name__ == "__main__":
    main()
