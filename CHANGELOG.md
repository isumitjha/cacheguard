# Changelog

Notable changes to this project. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0]

### Added

- `assert_stable(build, provider=..., between=None)` builds a request twice and raises `CacheBust`, an `AssertionError`, if the part the provider caches differs. The message gives the path of the first difference, both values shortened and printable, a hint for the usual causes (timestamps, UUIDs, random IDs, Unicode normalization, reordered lists, dict keys or JSON, int versus float, moved `cache_control` markers, growing shared state) and the paths of other differences.
- Anthropic Messages API rules: `tools`, `system` and `messages` up to the last `cache_control` breakpoint, or the whole request with automatic caching, plus the top-level `cache_control`, `model`, `thinking`, `output_config.effort`, `output_config.format`, `mcp_servers` and `container.skills`, and depending on how far the cached part reaches, `speed`, citations, `tool_choice`, `context_management` and the number of images. A request without `cache_control` fails as caching nothing.
- OpenAI Responses and Chat Completions rules: the whole prompt with `tools`, the settings OpenAI lists as changing the prefix, `prompt_cache_key` and `user`, and stored-context references; `instructions` except on GPT-6.2 and later; with explicit caching, `input` or `messages` up to the last content block with a `prompt_cache_breakpoint`.
- Accepts dicts and objects with `model_dump()` at any depth, leaves out the SDKs' `NOT_GIVEN` and `omit` values, and raises a `TypeError` naming the path of any value that is not JSON.
- `CacheGuardWarning` when the builds match but the cached part holds today's date, a time from today or a Unix time within a day of now.
- The `cacheguard` pytest fixture, with a default provider from the `cacheguard_provider` ini option.
