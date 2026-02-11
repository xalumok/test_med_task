"""pytest configuration and shared fixtures."""

import pytest


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers",
        "gpu: marks tests that require GPU/CUDA (deselect with '-m \"not gpu\"')",
    )
