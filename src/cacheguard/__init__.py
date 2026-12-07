"""Catch prompt-cache busters in tests: build a request twice and compare its cacheable prefix."""

import warnings
from datetime import UTC, datetime

from cacheguard import diff, rules

__all__ = ["CacheBust", "CacheGuardWarning", "assert_stable"]

NAMES = {"anthropic": "Anthropic", "openai": "OpenAI", "gemini": "Gemini"}
MOVE = {
    "anthropic": "move it after the last cache_control breakpoint",
    "openai": "move it to the end of the request",
    "gemini": "move it to the end of the request",
}


class CacheBust(AssertionError):
    """Two builds of a request differ in the part the provider caches, or nothing is cached."""


class CacheGuardWarning(UserWarning):
    """The cacheable prefix holds something that looks like the current time or date."""


def assert_stable(build, *, provider, between=None):
    """Build a request twice and fail if the part the provider caches is not byte-identical.

    `build` takes no arguments and returns the request body: a dict, or an object with
    `model_dump()`. `provider` is "anthropic" (Messages API), "openai" (Responses or Chat
    Completions) or "gemini" (GenerateContent or Interactions). `between`, if given, runs after
    the first build and before the second, for example to move a frozen clock forward.
    """
    __tracebackhide__ = True
    run(build, provider, between, stacklevel=3)


def run(build, provider, between, stacklevel):
    __tracebackhide__ = True
    if provider not in rules.PROVIDERS:
        raise ValueError(f"provider must be 'anthropic', 'openai' or 'gemini', not {provider!r}")
    first = request(build)
    if between is not None:
        between()
    second = request(build)
    prefix = check(first, second, provider, "two builds of the request")
    now = datetime.now(UTC)
    if clock := [hit for path, value in prefix for hit in diff.clock_values(value, path, now)]:
        path, text, has_time = next((hit for hit in clock if hit[2]), clock[0])
        what = (
            "the current time: the next request will have a different one"
            if has_time
            else "today's date: it changes every day, and each change misses the cache"
        )
        more = f" (and {len(clock) - 1} more like it)" if len(clock) > 1 else ""
        warnings.warn(
            f"{path} contains {diff.show(text)}{more}, which looks like {what}. Both builds ran "
            "moments apart, so it matched here. Use a fixed value in tests, or move the clock "
            "forward in `between` to see the difference.",
            CacheGuardWarning,
            stacklevel=stacklevel,
        )


def check(first, second, provider, subject):
    """The part of two requests that `provider` caches, or CacheBust if they differ in it."""
    __tracebackhide__ = True
    try:
        prefix, other = rules.prefixes(first, second, provider)
    except rules.NotCached as error:
        raise CacheBust(f"Nothing is cached: {error}") from None
    if found := diff.compare(prefix, other):
        raise CacheBust(report(provider, found, subject))
    return prefix


def request(build):
    built = build()
    data = rules.plain(built)
    if not isinstance(data, dict):
        raise TypeError(
            f"build() must return the request body as a dict, not {type(built).__name__}"
        )
    return data


def report(provider, found, subject):
    first = found[0]
    where = first.path if first.offset is None else f"{first.path}, index {first.offset:,}"
    values = (first.first, first.second)
    # A first difference outside ASCII can look the same on screen, as "é" does next to "e" and a
    # combining accent, so such values are shown with escapes.
    escape = first.offset is not None and any(
        not text[first.offset : first.offset + 1].isascii() for text in values
    )
    shown = [diff.show(value, first.offset, escape) for value in values]
    lines = [
        f"Prompt cache buster: {subject} differ in the part {NAMES[provider]} caches.",
        f"  at:     {where}",
        f"  first:  {shown[0]}",
        f"  second: {shown[1]}",
    ]
    if first.hint in diff.LOOKS_LIKE.values():
        lines.append(f"  hint:   {first.hint}; use a fixed value in tests, or {MOVE[provider]}")
    elif first.hint:
        lines.append(f"  hint:   {first.hint}")
    if len(found) > 1:
        lines.append("  also differs: " + ", ".join(d.path for d in found[1:]))
    return "\n".join(lines)
