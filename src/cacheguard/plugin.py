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
    """`cacheguard(build, provider=..., between=None)` runs `cacheguard.assert_stable`.

    `provider` defaults to the `cacheguard_provider` ini option.
    """
    default = request.config.getini("cacheguard_provider")

    def check(build, *, provider=None, between=None):
        __tracebackhide__ = True
        if not (provider or default):
            raise pytest.UsageError(
                "cacheguard needs a provider: pass provider= or set cacheguard_provider in the "
                "pytest configuration"
            )
        run(build, provider or default, between, stacklevel=3)

    return check
