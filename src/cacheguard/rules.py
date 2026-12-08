"""Which parts of a request each provider's prompt cache depends on."""

import json
import math
import re
import sys

PROVIDERS = ("anthropic", "openai", "gemini")
ABSENT = object()
# The block index that stands for "the whole item", such as a tool or a message whose marker is
# not on one of its content blocks.
WHOLE = sys.maxsize
TOOLS, SYSTEM, MESSAGES = range(3)
# How the Anthropic and OpenAI SDKs mark a parameter that is not sent.
OMITTED = {"NotGiven", "Omit"}
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Settings that sit in or ahead of the cached prefix. Anthropic renders thinking, effort and the
# output format into the prompt, on some models ahead of the tools; MCP servers and skills add
# tools and instructions, so they are compared too. OpenAI: the settings its guide lists as
# changing the prefix, the keys that route a request to a cache, and stored context.
ANTHROPIC_RENDERED = (
    "cache_control",
    "thinking",
    "output_config.effort",
    "output_config.format",
    "output_format",
    "container.skills",
)
OPENAI_PREFIX = (
    "model",
    "prompt_cache_key",
    "user",
    "prompt_cache_options",
    "tools",
    "functions",
    "parallel_tool_calls",
    "text.format",
    "response_format",
    "reasoning.effort",
    "reasoning_effort",
    "text.verbosity",
    "verbosity",
    "context_management",
    "prompt",
    "previous_response_id",
    "conversation",
)
# Gemini renders model settings, then tools, then the system instruction, then the conversation.
# Keys are listed in both spellings: the REST API's camelCase and the Python SDK's snake_case.
GEMINI_ORDER = (
    "model",
    "generation_config",
    "generationConfig",
    "config",
    "tools",
    "tool_config",
    "toolConfig",
    "system_instruction",
    "systemInstruction",
    "cached_content",
    "cachedContent",
    "previous_interaction_id",
    "contents",
    "input",
)
# Gemini settings that change sampling or output, not the prompt, and SDK-only options.
GEMINI_IGNORED = {
    "temperature",
    "top_p",
    "topP",
    "top_k",
    "topK",
    "seed",
    "candidate_count",
    "candidateCount",
    "max_output_tokens",
    "maxOutputTokens",
    "stop_sequences",
    "stopSequences",
    "presence_penalty",
    "presencePenalty",
    "frequency_penalty",
    "frequencyPenalty",
    "response_logprobs",
    "responseLogprobs",
    "logprobs",
    "labels",
    "store",
    "stream",
    "http_options",
    "automatic_function_calling",
}
GEMINI_SETTINGS = ("generation_config", "generationConfig", "config")
# GPT-6.2 and later render top-level `instructions` after `input`, outside the cached prefix.
# Gateways may put their own prefix before the name, as in "openai/gpt-6.2".
GPT = re.compile(r"(?:[\w.-]+/)?(?:ft:)?gpt-(\d+)(?:\.(\d+))?")


# The shortest prefix each guide says can be cached, in tokens.
ANTHROPIC_MINIMUM = {
    **dict.fromkeys(
        (
            "claude-fable-5-2",
            "claude-mythos-5-2",
            "claude-fable-5-1",
            "claude-mythos-5-1",
            "claude-opus-5-5",
            "claude-opus-5",
            "claude-sonnet-5-5",
            "claude-fable-5",
            "claude-mythos-5",
            "claude-haiku-5-5",
        ),
        512,
    ),
    **dict.fromkeys(
        (
            "claude-opus-4-8",
            "claude-sonnet-5",
            "claude-sonnet-4-6",
            "claude-opus-4-1",
            "claude-opus-4",
            "claude-sonnet-4",
        ),
        1024,
    ),
    **dict.fromkeys(("claude-mythos-preview", "claude-opus-4-7"), 2048),
    **dict.fromkeys(("claude-opus-4-6", "claude-opus-4-5", "claude-haiku-4-5"), 4096),
}
# An Anthropic model ID, with an optional snapshot date as on Anthropic's API or Vertex AI.
ANTHROPIC_MODEL = re.compile(r"(claude-[a-z0-9-]+?)(?:-\d{8}|@\d{8})?")
GEMINI = re.compile(r"(?:models/)?gemini-(\d+)(?:\.(\d+))?")


class NotCached(Exception):
    """The request turns caching off or marks nothing to cache."""


def child(path, key):
    if isinstance(key, int):
        return f"{path}[{key}]"
    if IDENTIFIER.fullmatch(key):
        return f"{path}.{key}" if path else key
    return f"{path}[{json.dumps(key)}]"


def plain(value, path=""):
    """`value` as the JSON an SDK would send, or a TypeError that names where it is not JSON."""
    where = path or "the request"
    dump = getattr(value, "model_dump", None)
    if callable(dump) and not isinstance(value, type):
        try:
            value = dump(mode="json")
        except TypeError:
            value = dump()
    match value:
        case None | bool():
            return value
        case str():
            return str.__str__(value)
        case int():
            return int(value)
        case float() if math.isfinite(value):
            return float(value)
        case float():
            raise TypeError(f"{where} is {value!r}, which is not valid JSON")
        case list() | tuple():
            return [plain(item, child(path, i)) for i, item in enumerate(value)]
        case dict():
            data = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"{where} has the key {key!r}; JSON keys must be strings")
                if type(item).__name__ not in OMITTED:
                    data[str.__str__(key)] = plain(item, child(path, key))
            return data
        case set() | frozenset():
            raise TypeError(
                f"{where} is a {type(value).__name__}, which is not JSON and has no fixed order; "
                "use a sorted list"
            )
    raise TypeError(
        f"{where} is a {type(value).__name__}, which is not JSON; "
        "convert it to what your SDK sends, such as a string"
    )


def get(request, dotted):
    value = request
    for key in dotted.split("."):
        if not isinstance(value, dict) or key not in value:
            return ABSENT
        value = value[key]
    return value


def has_mark(value, key):
    """Whether `key` is set on a block, or on a block nested in its `content`.

    Only `content` lists are searched, since markers sit on content blocks: a tool input or a JSON
    schema with a property of that name does not count.
    """
    if isinstance(value, list):
        return any(has_mark(item, key) for item in value)
    return isinstance(value, dict) and (
        value.get(key) is not None or has_mark(value.get("content"), key)
    )


def last_mark(items, key):
    """(item, block) of the last place `key` is set in a list of tools, blocks or messages."""
    if not isinstance(items, list):
        return None
    for i in reversed(range(len(items))):
        item = items[i]
        if not isinstance(item, dict):
            continue
        if item.get(key) is not None:
            return i, WHOLE
        content = item.get("content")
        if isinstance(content, list):
            for block in reversed(range(len(content))):
                if has_mark(content[block], key):
                    return i, block
    return None


def head(items, end):
    """`items` up to and including the block at `end`."""
    if not isinstance(items, list):
        return items
    i, block = end
    kept = items[:i]
    if i < len(items):
        item = items[i]
        if block != WHOLE and isinstance(item, dict) and isinstance(item.get("content"), list):
            item = {**item, "content": item["content"][: block + 1]}
        kept.append(item)
    return kept


def blocks(value):
    """Every message and content block, including blocks nested in a block's `content` or in the
    `source` of a document with custom content."""
    if isinstance(value, list):
        for item in value:
            yield from blocks(item)
    elif isinstance(value, dict):
        yield value
        yield from blocks(value.get("content"))
        if isinstance(source := value.get("source"), dict):
            yield from blocks(source.get("content"))


def anthropic_end(request):
    """Where the cached prefix ends: (section, item, block), or None if nothing is cached."""
    messages = request.get("messages")
    if request.get("cache_control") is not None:
        return MESSAGES, len(messages) if isinstance(messages, list) else 0, WHOLE
    for section, name in reversed(list(enumerate(("tools", "system", "messages")))):
        if found := last_mark(request.get(name), "cache_control"):
            return section, *found
    return None


def anthropic(request, end):
    section, i, block = end
    servers = get(request, "mcp_servers")
    if isinstance(servers, list):
        # A token can change from one request to the next and is not part of the prompt.
        servers = [
            {k: v for k, v in s.items() if k != "authorization_token"} if isinstance(s, dict) else s
            for s in servers
        ]
    parts = [("model", get(request, "model")), ("mcp_servers", servers)]
    parts += [(key, get(request, key)) for key in ANTHROPIC_RENDERED]
    if section == TOOLS:
        return [*parts, ("tools", head(get(request, "tools"), (i, block)))]
    messages = get(request, "messages")
    citations = any(
        isinstance(b.get("citations"), dict) and b["citations"].get("enabled")
        for b in blocks(messages)
    )
    parts += [
        ("tools", get(request, "tools")),
        ("speed", get(request, "speed")),
        ("citations enabled", citations),
    ]
    if section == SYSTEM:
        return [*parts, ("system", head(get(request, "system"), (i, block)))]
    images = sum(b.get("type") == "image" for b in blocks(messages))
    return [
        *parts,
        ("system", get(request, "system")),
        ("tool_choice", get(request, "tool_choice")),
        ("context_management", get(request, "context_management")),
        ("messages", head(messages, (i, block))),
        ("image blocks in messages", images),
    ]


def openai_end(request):
    """Where the cached prefix ends in `input` or `messages`, or None if nothing is cached."""
    items = request.get("input", request.get("messages"))
    if get(request, "prompt_cache_options.mode") != "explicit":
        return len(items) if isinstance(items, list) else 0, WHOLE
    return last_mark(items, "prompt_cache_breakpoint")


def instructions_after_input(request):
    version = gpt_version(request.get("model"))
    return version is not None and version >= (6, 2)


def openai(request, end, instructions):
    parts = [(key, get(request, key)) for key in OPENAI_PREFIX]
    if instructions:
        parts.append(("instructions", get(request, "instructions")))
    name = "input" if "input" in request else "messages"
    return [*parts, (name, head(get(request, name), end))]


def gemini(request):
    """The whole request without settings that do not change the prompt, in render order."""
    parts = []
    keys = [k for k in GEMINI_ORDER if k in request] + [k for k in request if k not in GEMINI_ORDER]
    for key in keys:
        value = request[key]
        if key in GEMINI_SETTINGS and isinstance(value, dict):
            value = {k: v for k, v in value.items() if k not in GEMINI_IGNORED}
        if key not in GEMINI_IGNORED:
            parts.append((key, value))
    return parts


def gpt_version(model):
    found = GPT.match(model) if isinstance(model, str) else None
    return (int(found[1]), int(found[2] or 0)) if found else None


def minimum_tokens(provider, model):
    """The documented minimum cacheable length for `model`, or None if the guide gives none."""
    if not isinstance(model, str):
        return None
    if provider == "anthropic":
        found = ANTHROPIC_MODEL.fullmatch(model)
        return ANTHROPIC_MINIMUM.get(found[1]) if found else None
    if provider == "openai":
        version = gpt_version(model)
        return 1024 if version and version >= (5, 6) else None
    found = GEMINI.match(model)
    version = (int(found[1]), int(found[2] or 0)) if found else None
    return 2048 if version == (2, 5) else 4096 if version and version[0] in (3, 4) else None


def body(parts):
    """The parts of a prefix as a request body, without the counts that are not request keys."""
    request = {}
    for path, value in parts:
        if value is ABSENT or " " in path:
            continue
        *parents, key = path.split(".")
        target = request
        for parent in parents:
            target = target.setdefault(parent, {})
        target[key] = value
    return request


def prefixes(first, second, provider):
    """The cacheable prefix of both requests as (path, value) parts, in the order they render.

    Both are cut at the later of their two cache ends, so a breakpoint that moved shows up as a
    difference instead of shortening the comparison.
    """
    if provider == "anthropic":
        ends = [end for end in (anthropic_end(first), anthropic_end(second)) if end]
        if not ends:
            raise NotCached(
                "the request has no cache_control breakpoint and no top-level cache_control, "
                "so Anthropic caches none of it. Mark the last block that stays the same, or add "
                'top-level "cache_control": {"type": "ephemeral"} for automatic caching.'
            )
        return anthropic(first, max(ends)), anthropic(second, max(ends))
    if provider == "gemini":
        return gemini(first), gemini(second)
    ends = [end for end in (openai_end(first), openai_end(second)) if end]
    if not ends:
        raise NotCached(
            'prompt_cache_options.mode is "explicit" but no content block has a '
            "prompt_cache_breakpoint, so OpenAI caches none of the request."
        )
    instructions = not (instructions_after_input(first) and instructions_after_input(second))
    return openai(first, max(ends), instructions), openai(second, max(ends), instructions)
