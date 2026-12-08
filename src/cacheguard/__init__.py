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


def assert_stable(build, *, provider, between=None, count_tokens=None, min_tokens=None):
    """Build a request twice and fail if the part the provider caches is not byte-identical.

    `build` takes no arguments and returns the request body: a dict, or an object with
    `model_dump()`. `provider` is "anthropic" (Messages API), "openai" (Responses or Chat
    Completions) or "gemini" (GenerateContent or Interactions). `between`, if given, runs after
    the first build and before the second, for example to move a frozen clock forward.

    `count_tokens`, if given, receives the cached part as a request body and returns its length
    in tokens; the check then also fails if that is below the model's documented minimum, or
    below `min_tokens` if given.
    """
    __tracebackhide__ = True
    run(build, provider, between, count_tokens, min_tokens, stacklevel=3)


def run(build, provider, between, count_tokens, min_tokens, stacklevel):
    __tracebackhide__ = True
    if provider not in rules.PROVIDERS:
        raise ValueError(f"provider must be 'anthropic', 'openai' or 'gemini', not {provider!r}")
    if min_tokens is not None and count_tokens is None:
        raise ValueError("min_tokens needs count_tokens to count the cached part")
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
    if count_tokens is not None:
        check_length(first.get("model"), prefix, provider, count_tokens, min_tokens)


def check_length(model, prefix, provider, count_tokens, min_tokens):
    __tracebackhide__ = True
    minimum = rules.minimum_tokens(provider, model) if min_tokens is None else min_tokens
    if minimum is None:
        raise ValueError(
            f"no documented minimum cacheable length for the model {model!r}; pass min_tokens"
        )
    tokens = count_tokens(rules.body(prefix))
    if not isinstance(tokens, int) or isinstance(tokens, bool):
        raise TypeError(f"count_tokens must return the number of tokens, not {tokens!r}")
    if tokens < minimum:
        source = f"the minimum for {model}" if min_tokens is None else "the minimum given"
        raise CacheBust(
            f"Too short to cache: the part {NAMES[provider]} caches is {tokens:,} tokens, below "
            f"{source}, {minimum:,} tokens, so it is never cached."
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
