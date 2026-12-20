"""Smoke tests: the package and all its subpackages import cleanly."""

import importlib

import pytest

import dferrite

SUBPACKAGES = ["data", "models", "train", "eval", "infer", "api"]


def test_version_is_defined():
    assert isinstance(dferrite.__version__, str)
    assert dferrite.__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    module = importlib.import_module(f"dferrite.{name}")
    assert module.__doc__, f"dferrite.{name} must have a module docstring"
