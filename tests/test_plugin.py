pytest_plugins = ["pytester"]

TEST = """
import uuid

def build():
    return {
        "model": "claude-opus-5-5",
        "system": [{"type": "text", "text": f"Session {uuid.uuid4()}", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "Hi"}],
        "input": [{"role": "user", "content": f"Session {uuid.uuid4()}"}],
    }

def stable():
    return {"model": "gpt-5.5", "input": "Hi"}

def test_stable(cacheguard):
    cacheguard(stable, provider="openai")

def test_buster(cacheguard):
    cacheguard(build, provider=PROVIDER)
"""


def test_fixture_passes_and_reports_a_buster(pytester):
    pytester.makepyfile(TEST.replace("PROVIDER", '"anthropic"'))
    result = pytester.runpytest()
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(
        [
            "*cacheguard(build, provider=*",
            "E*CacheBust: Prompt cache buster: * the part Anthropic caches.",
            "E*at:     system[[]0[]].text, index *",
            "E*hint:   looks like a UUID; *",
        ]
    )
    result.stdout.no_fnmatch_line("*def run(*")


def test_fixture_provider_from_ini(pytester):
    pytester.makeini("[pytest]\ncacheguard_provider = openai\n")
    pytester.makepyfile(TEST.replace(", provider=PROVIDER", ""))
    result = pytester.runpytest()
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(
        ["E*the part OpenAI caches.", "E*at:     input[[]0[]].content, index *"]
    )


def test_fixture_without_a_provider(pytester):
    pytester.makepyfile(TEST.replace(", provider=PROVIDER", ""))
    result = pytester.runpytest()
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(
        ["E*UsageError: cacheguard needs a provider: pass provider= or set *"]
    )


def test_fixture_warnings_point_at_the_test(pytester):
    pytester.makepyfile(
        """
        from datetime import date

        def test_dated(cacheguard):
            text = f"Today is {date.today()}."
            build = lambda: {"model": "gpt-5.5", "input": text}
            cacheguard(build, provider="openai")
        """
    )
    result = pytester.runpytest()
    result.assert_outcomes(passed=1, warnings=1)
    result.stdout.fnmatch_lines(
        ["*/test_fixture_warnings_point_at_the_test.py:6: CacheGuardWarning: *"]
    )


def test_fixture_checks_the_length(pytester):
    pytester.makepyfile(
        """
        def test_short(cacheguard):
            build = lambda: {"model": "gpt-6.2", "input": "Hi"}
            cacheguard(build, provider="openai", count_tokens=lambda body: 3)
        """
    )
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(
        [
            "E*CacheBust: Too short to cache: * 3 tokens, below the minimum for gpt-6.2, 1,024 tokens*"
        ]
    )
