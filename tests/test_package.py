import rule_out


def test_package_exposes_version() -> None:
    assert isinstance(rule_out.__version__, str)
    assert rule_out.__version__
