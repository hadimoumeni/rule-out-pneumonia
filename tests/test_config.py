from pathlib import Path

import pytest

from rule_out.config import load_config

CONFIGS = sorted(Path(__file__).parents[1].joinpath("configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_every_config_loads(path: Path) -> None:
    cfg = load_config(path)
    assert cfg.image_size in (28, 64, 128, 224)
    assert cfg.seeds
