# cacheguard

[![CI](https://github.com/isumitjha/cacheguard/actions/workflows/ci.yml/badge.svg)](https://github.com/isumitjha/cacheguard/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Anthropic, OpenAI and Gemini only serve a request from their prompt cache when its start is byte-for-byte the same as an earlier request's. A timestamp or session ID in the system prompt, `json.dumps` without `sort_keys=True`, a set turned into a list, or tools listed in a different order make every request a full-price cache miss, and nothing fails: you find out later, when `cache_read_input_tokens` stays at zero on the bill. [This write-up](https://dev.to/jacksonxly/your-cachereadinputtokens-is-zero-here-is-what-silently-did-it-30gh) lists the usual culprits; the providers only diagnose them after a paid call.

`cacheguard` finds them in your test suite. It builds the request twice, takes the part the provider caches, and fails with the first difference: where it is, both values and the likely cause. It makes no network calls, needs no API key or provider SDK, and works with the request body you pass to any SDK.

## Install

Requires Python 3.13+.

```sh
uv add --dev git+https://github.com/isumitjha/cacheguard
```

This also installs a pytest plugin that provides the `cacheguard` fixture.

## Usage

Pass a function that builds the request body, the dict you would send with `client.messages.create(**body)` or `client.responses.create(**body)`, and the provider:

```python
from cacheguard import assert_stable

from myapp.support import build_request


def test_support_request_is_cacheable():
    assert_stable(lambda: build_request("How do refunds work?"), provider="anthropic")
```

If the cached part of the two requests differs, the test fails:

```console
E   cacheguard.CacheBust: Prompt cache buster: two builds of the request differ in the part Anthropic caches.
E     at:     system[0].text, index 44
E     first:  "…pport agent for Acme. Session 3f2a6c1e-8b1d-4c3e-9a7f-1d2e3f4a5b6c.\n\nRefunds are…" (2,303 characters)
E     second: "…pport agent for Acme. Session 9b1c4d2e-0f3a-4e5b-8c6d-7e8f9a0b1c2d.\n\nRefunds are…" (2,303 characters)
E     hint:   looks like a UUID; use a fixed value in tests, or move it after the last cache_control breakpoint
```

`at` is the path into the request body, and `index` the first character that differs. Long values are cut down to the part around the difference, and characters that are not printable are shown escaped. When the first differing character is outside ASCII, every such character is escaped, so that look-alikes such as `é` and `e` followed by a combining accent can be told apart. If other parts differ too, an `also differs` line lists them. Tools in a different order look like this:

```console
E   cacheguard.CacheBust: Prompt cache buster: two builds of the request differ in the part OpenAI caches.
E     at:     tools[0]
E     first:  {"type": "function", "name": "refunds", "parameters": {"type": "object"}}
E     second: {"type": "function", "name": "billing", "parameters": {"type": "object"}}
E     hint:   the same tools in a different order; sort the tool list, for example by name
```

The hints cover values that look like timestamps, UUIDs or random IDs; the same text in another Unicode normalization; lists, dict keys or JSON text in a different order, or JSON written with other spacing; ints that became floats; `cache_control` markers in different places; and a build that adds to shared state, such as a module-level message list, so that the second request is longer.

`provider` is `"anthropic"` for the Messages API, `"openai"` for the Responses or Chat Completions API, or `"gemini"` for the Gemini API's GenerateContent or Interactions API. The build function takes no arguments; wrap yours in a `lambda` or `functools.partial`. It can return a dict or an object with `model_dump()`, and objects with `model_dump()` anywhere inside, such as response content blocks put back into the history, are converted the way pydantic writes JSON. Parameters set to the SDKs' `NOT_GIVEN` or `omit` are left out, as the SDKs do. A value that is not JSON, such as a `datetime`, a set or `nan`, is a `TypeError` that names its path.

### The pytest fixture

The `cacheguard` fixture runs the same check:

```python
def test_support_request_is_cacheable(cacheguard):
    cacheguard(lambda: build_request("How do refunds work?"), provider="anthropic")
```

To leave out `provider`, set a default in your pytest configuration:

```toml
[tool.pytest.ini_options]
cacheguard_provider = "anthropic"
```

### Timestamps need a moving clock

The two builds run microseconds apart, so a timestamp in the prompt usually comes out the same in both: same day, same minute, often the same second. To see it change, move the clock between them with `between`, which runs after the first build and before the second. With [freezegun](https://github.com/spulec/freezegun), for example:

```python
from datetime import timedelta

from freezegun import freeze_time


def test_prompt_does_not_depend_on_the_clock(cacheguard):
    with freeze_time("2026-01-05 09:00") as clock:
        cacheguard(
            lambda: build_request("How do refunds work?"),
            provider="openai",
            between=lambda: clock.tick(timedelta(days=1)),
        )
```

`between` can also reset anything else that would change from one request to the next.

When the two builds match but the cached part holds today's date, or a date and time from today, or a Unix time within a day of now, `cacheguard` emits a `CacheGuardWarning` that names its path: a date costs one cache miss a day, a time one on every request. It recognizes dates with a year: ISO, `05/12/2026` in either order, `5 December 2026` or `Dec 5, 2026`, and `time.ctime()`. A time on its own or a date without a year is not recognized, and a date that is fixed but happens to be today also warns. To fail on these warnings, run pytest with `-W error::cacheguard.CacheGuardWarning`.

### Long enough to cache

A prefix that never changes is still never cached if it is shorter than the model's minimum: the request is processed without caching, and as Anthropic's guide puts it, "no error is returned". To check the length too, pass `count_tokens`, a function that receives the cached part as a request body (the keys of your request, cut where the cached part ends) and returns its length in tokens. Exact counts need the provider's tokenizer, so `cacheguard` does not count them itself. With Anthropic's token counting endpoint, for example:

```python
import anthropic

client = anthropic.Anthropic()


def count_tokens(body):
    request = {key: body[key] for key in ("model", "system", "tools", "messages") if key in body}
    # The endpoint needs a message; when the cached part ends before the messages, this one adds
    # a few tokens.
    request.setdefault("messages", [{"role": "user", "content": "Hi"}])
    return client.messages.count_tokens(**request).input_tokens


def test_support_request_is_cached(cacheguard):
    cacheguard(
        lambda: build_request("How do refunds work?"),
        provider="anthropic",
        count_tokens=count_tokens,
    )
```

This calls the API, so it needs an API key and network access; run such tests where both are available. A cached part below the minimum fails:

```console
E   cacheguard.CacheBust: Too short to cache: the part Anthropic caches is 431 tokens, below the minimum for claude-opus-4-8, 1,024 tokens, so it is never cached.
```

The minimums come from the providers' guides:

| Provider | Models | Minimum |
| -------- | ------ | ------- |
| [Anthropic](https://platform.claude.com/docs/en/build-with-claude/prompt-caching#cache-limitations) | `claude-opus-5-5`, `claude-opus-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-fable-5`, `-5-1` and `-5-2`, `claude-mythos-5`, `-5-1` and `-5-2` | 512 tokens |
| | `claude-opus-4-8`, `claude-sonnet-5`, `claude-sonnet-4-6`, `claude-opus-4-1`, `claude-opus-4`, `claude-sonnet-4` | 1,024 tokens |
| | `claude-opus-4-7`, `claude-mythos-preview` | 2,048 tokens |
| | `claude-opus-4-6`, `claude-opus-4-5`, `claude-haiku-4-5` | 4,096 tokens |
| [OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching) | GPT-5.6 and later | 1,024 tokens |
| [Gemini](https://aistudio.google.com/docs/caching) | Gemini 2.5 | 2,048 tokens |
| | Gemini 3 and 4 | 4,096 tokens |

Models are recognized by their API IDs, with a snapshot date (`claude-opus-4-20250514`, `claude-haiku-4-5@20251001`) or a prefix such as `openai/` or `models/`. For any other model, such as an older GPT model whose minimum OpenAI says varies with the request, a Bedrock model ID or a Gemini REST body without `model`, pass the minimum yourself with `min_tokens`, or the check stops with an error.

### Comparing logged requests

Some causes only show up between processes, such as the order of a set of strings or an ID made at import time. To find those, or to find why production requests miss the cache, save two request bodies as JSON, exactly as they were passed to the SDK, and compare them with the same rules:

```console
$ cacheguard diff --provider anthropic worker-1.json worker-2.json
Prompt cache buster: worker-1.json and worker-2.json differ in the part Anthropic caches.
  at:     tools[0].input_schema.properties.unit.enum[0]
  first:  "celsius"
  second: "kelvin"
  hint:   the same items in a different order, such as a set or dict turned into a list; sort them
$ echo $?
1
```

`first` is the first file and `second` the second; either one can be `-` for standard input. Differences after the cached part are ignored, so two requests with different questions after the last breakpoint are the same:

```console
$ cacheguard diff -p anthropic monday.json tuesday.json
monday.json and tuesday.json are the same in the part Anthropic caches.
```

| Exit code | Meaning |
| --------- | ------- |
| 0 | The cached part is the same |
| 1 | It differs, or nothing is cached |
| 2 | A file cannot be read, is not UTF-8 JSON or is not a JSON object, or the requests are nested too deeply to compare |

## What is compared

Only the part of the request that the provider caches, following its documentation as of December 2026.

### Anthropic

The [prompt caching guide](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) says: "Prompt caching covers the full prefix: `tools`, `system`, and `messages` (in that order), up to and including the block designated with `cache_control`." So `cacheguard` compares:

- `tools`, `system` and `messages`, in that order, up to and including the last block with `cache_control`, or the whole request when `cache_control` is set at the top level (automatic caching). A marker on a block inside a `tool_result` counts; a property named `cache_control` in a tool input or JSON schema does not. Differences after the last breakpoint are ignored.
- The `cache_control` markers themselves, including the top-level one, which must stay the same and in the same places.
- `model`, and the settings the guide's [What invalidates the cache](https://platform.claude.com/docs/en/build-with-claude/prompt-caching#what-invalidates-the-cache) table lists: `thinking` and `output_config.effort`, which are rendered into the prompt, on some models ahead of the tools, and `output_config.format` (or the older `output_format`), which [adds a system prompt](https://platform.claude.com/docs/en/build-with-claude/structured-outputs). Once the cached part reaches the system prompt, also `speed` and whether citations are enabled; once it reaches the messages, also `tool_choice` and the number of images anywhere in the messages, even after the last breakpoint.
- `mcp_servers` (without their `authorization_token`), `container.skills` and, once the cached part reaches the messages, `context_management`. The guide does not cover these, but they add tools or instructions to the prompt or edit the messages, so they are compared to be safe.

A request without any `cache_control` fails with "Nothing is cached", since Anthropic caches none of it. Settings that do not change the prompt, such as `max_tokens`, `temperature`, `stop_sequences`, `metadata` and `stream`, are not compared.

### OpenAI

The [prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching) says: "Cache reuse requires the entire rendered prefix to match." So `cacheguard` compares the whole request that reaches the model:

- `tools` (and the older `functions`), then `input` or `messages`, in full.
- The settings in the guide's table of what affects the cached prefix: `model`, `parallel_tool_calls`, `text.format` (`response_format` in Chat Completions), `reasoning.effort` (`reasoning_effort`), `text.verbosity` (`verbosity`) and `context_management`.
- `prompt_cache_key`, which decides which requests share cache entries, and the older `user` field it replaces; `prompt_cache_options`; and `previous_response_id`, `conversation` and `prompt`, which pull stored content into the request.
- `instructions`, except for GPT-6.2 and later, which the guide says append them after `input`, outside the cached prefix. The model is read from names such as `gpt-6.2`, `ft:gpt-6.2:...` or `openai/gpt-6.2`; any other name, such as an Azure deployment name, is treated as an older model.

With `"prompt_cache_options": {"mode": "explicit"}`, only `input` or `messages` up to and including the last content block of a message with a `prompt_cache_breakpoint` is compared, since content after it "is processed at the uncached input-token rate". If no block has one, the check fails with "Nothing is cached". `tool_choice`, which the guide recommends over removing tools, `temperature`, output limits, `metadata` and `store` are not compared.

### Gemini

The [context caching guide](https://aistudio.google.com/docs/caching) says implicit caching "is enabled by default on all Gemini 2.5 and newer models" and matches request prefixes, with no breakpoints to place. For Gemini 4 it gives the order requests are serialized in, from the top: model configuration such as `thinking_level`, tools, the system instruction, then the conversation, and it lists what breaks the prefix, including a changed `thinking_level`, reordered tools, timestamps or session IDs in the system instruction, and JSON keys in a different order. So `cacheguard` compares the whole request, for every Gemini model, in that order:

- `model`; the generation config, as `generation_config`, `generationConfig` or the Python SDK's `config` (which also holds the system instruction, tools and cached content there); `tools` and `tool_config`; `system_instruction`; `cached_content` and `previous_interaction_id`; then `contents` or `input`.
- Any other key, such as safety settings, to be safe.

It accepts GenerateContent bodies in the REST API's camelCase, the Python SDK's `generate_content` arguments, and Interactions API requests. Settings that change sampling or output rather than the prompt are not compared: `temperature`, `top_p`, `top_k`, `seed`, `candidate_count`, `max_output_tokens`, `stop_sequences`, presence and frequency penalties, logprobs, `labels`, `store`, `stream`, and the SDK's own `http_options` and `automatic_function_calling`.

## Limits

- **Values fixed per process.** Both builds run in the same process, so anything created once per process comes out the same in both: an ID made at import time, the process start time, or the order of a set of strings, which changes between processes with Python's hash randomization. Sort sets before they reach a prompt, keep per-process values out of the cached part, and compare requests from two processes with `cacheguard diff`.
- **Only what is in the request.** Tools that the API fetches from MCP servers, stored prompts and other content added on the provider's side are not visible.
- **Safe side.** Where the rules are unclear, `cacheguard` compares more rather than less, so a few differences that cost nothing are still reported: the whole `thinking` object, although only its mode and budget are rendered; `output_config.effort` left out in one build and set to the model's default in the other; content after OpenAI's last eligible message in implicit mode; and content after a marker that sits inside a `tool_result`.
- **JSON values, not bytes.** Requests are compared as JSON values, in the order they would be serialised, so key order counts. Whitespace and escaping are left to your SDK, which writes both requests the same way.
- **Provider changes.** The rules above follow the providers' documentation as of December 2026 and may need updating when it changes.

## Privacy and safety

- No network requests and no telemetry. `cacheguard` reads only the request your build function returns, and calls nothing else.
- A failure shows the two differing values, shortened, much as pytest shows the values in a failed `assert`. Keep real secrets and personal data out of the requests your tests build.

## Development

```sh
uv sync
uv run ruff check . && uv run ruff format --check . && uv run ty check
uv run pytest
```

Tests build requests in memory, and the plugin is tested with pytest's `pytester`. See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE)
