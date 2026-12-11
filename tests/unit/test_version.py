"""Smoke test: the package imports and exposes a version string."""

import shelfsense


def test_version_is_a_non_empty_string() -> None:
    assert isinstance(shelfsense.__version__, str)
    assert shelfsense.__version__ != ""
