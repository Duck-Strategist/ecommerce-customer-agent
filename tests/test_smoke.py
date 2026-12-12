"""Smoke tests for ecommerce_customer_agent."""

from ecommerce_customer_agent import __version__


def test_version() -> None:
    """Verify package version is defined."""
    assert __version__ == "0.1.0"
