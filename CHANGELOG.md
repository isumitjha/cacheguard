# Changelog

Notable changes to this project. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0]

### Added

- `cacheguard diff --provider NAME FIRST SECOND` compares two request bodies saved as JSON with the same rules and report as `assert_stable`. It exits 0 when the cached part is the same, 1 when it differs or nothing is cached, and 2 for a file that cannot be read or is not a JSON object, or requests nested too deeply to compare; either file can be `-` for standard input.
- `provider="gemini"` checks Gemini API requests: GenerateContent bodies (REST or the Python SDK's arguments) and Interactions API requests. The whole request is compared in the order Gemini serializes it, without the settings that only change sampling or output, such as `temperature` and `max_output_tokens`.
- `count_tokens` for `assert_stable` and the fixture: a function that counts the tokens of the cached part, which then must reach the model's documented minimum cacheable length (built in for the Anthropic, OpenAI and Gemini models their guides list) or `min_tokens`.

## [0.1.0]

### Added

- `assert_stable(build, provider=..., between=None)` builds a request twice and raises `CacheBust`, an `AssertionError`, if the part the provider caches differs. The message gives the path of the first difference, both values shortened and printable, a hint for the usual causes (timestamps, UUIDs, random IDs, Unicode normalization, reordered lists, dict keys or JSON, int versus float, moved `cache_control` markers, growing shared state) and the paths of other differences.
- Anthropic Messages API rules: `tools`, `system` and `messages` up to the last `cache_control` breakpoint, or the whole request with automatic caching, plus the top-level `cache_control`, `model`, `thinking`, `output_config.effort`, `output_config.format`, `mcp_servers` and `container.skills`, and depending on how far the cached part reaches, `speed`, citations, `tool_choice`, `context_management` and the number of images. A request without `cache_control` fails as caching nothing.
- OpenAI Responses and Chat Completions rules: the whole prompt with `tools`, the settings OpenAI lists as changing the prefix, `prompt_cache_key` and `user`, and stored-context references; `instructions` except on GPT-6.2 and later; with explicit caching, `input` or `messages` up to the last content block with a `prompt_cache_breakpoint`.
- Accepts dicts and objects with `model_dump()` at any depth, leaves out the SDKs' `NOT_GIVEN` and `omit` values, and raises a `TypeError` naming the path of any value that is not JSON.
- `CacheGuardWarning` when the builds match but the cached part holds today's date, a time from today or a Unix time within a day of now.
- The `cacheguard` pytest fixture, with a default provider from the `cacheguard_provider` ini option.
