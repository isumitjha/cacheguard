"""The `cacheguard` pytest fixture."""

import pytest

from cacheguard import run


def pytest_addoption(parser):
    parser.addini(
        "cacheguard_provider",
        "Provider the cacheguard fixture checks when none is passed: anthropic, openai or gemini",
        default="",
    )


@pytest.fixture
def cacheguard(request):
    """`cacheguard(build, provider=..., ...)` runs `cacheguard.assert_stable` with the same options.

    `provider` defaults to the `cacheguard_provider` ini option.
    """
    default = request.config.getini("cacheguard_provider")

    def check(build, *, provider=None, between=None, count_tokens=None, min_tokens=None):
        __tracebackhide__ = True
        if not (provider or default):
            raise pytest.UsageError(
                "cacheguard needs a provider: pass provider= or set cacheguard_provider in the "
                "pytest configuration"
            )
        run(build, provider or default, between, count_tokens, min_tokens, stacklevel=3)

    return check
