import os

# Before any test imports the app: fake model answers, no network, no cost.
os.environ["GATEWAY_MOCK"] = "1"
os.environ["GATEWAY_KEYS"] = "test:test-key,other:other-key"
AUTH = {"Authorization": "Bearer test-key"}


def service_missing(reason: str) -> None:
    """Locally, skip tests whose service isn't running. In CI, fail: a silent skip would hide a broken setup."""
    import pytest

    if os.getenv("CI"):
        raise RuntimeError(f"{reason} (CI must provide it)")
    pytest.skip(reason, allow_module_level=True)
