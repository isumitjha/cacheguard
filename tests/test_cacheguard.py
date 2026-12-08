import itertools
import json
import uuid
import warnings
from datetime import UTC, date, datetime, timedelta
from enum import Enum, IntEnum

import pytest

from cacheguard import NAMES, CacheBust, CacheGuardWarning, assert_stable

SYSTEM = "You answer questions about the Acme billing API. Be brief and quote the docs. " * 8
MARK = {"cache_control": {"type": "ephemeral"}}
WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "unit": {"enum": ["c", "f", "k"]}},
        "required": ["city"],
    },
}
SEARCH = {
    "name": "search_docs",
    "description": "Search the billing docs",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}},
}


def system(text, **block):
    return [{"type": "text", "text": text, **MARK, **block}]


def user(*blocks):
    return {"role": "user", "content": list(blocks)}


def text(value, **block):
    return {"type": "text", "text": value, **block}


def anthropic(**changes):
    """A Messages API request with one breakpoint, on the system prompt."""
    request = {
        "model": "claude-opus-5-5",
        "max_tokens": 1024,
        "tools": [WEATHER, SEARCH],
        "system": system(SYSTEM),
        "messages": [{"role": "user", "content": "How do refunds work?"}],
    }
    return request | changes


def chat(**changes):
    request = {
        "model": "gpt-5.5",
        "tools": [
            {"type": "function", "function": {"name": "get_weather", "parameters": {}}},
            {"type": "function", "function": {"name": "search_docs", "parameters": {}}},
        ],
        "messages": [
            {"role": "developer", "content": SYSTEM},
            {"role": "user", "content": "How do refunds work?"},
        ],
    }
    return request | changes


def responses(**changes):
    request = {
        "model": "gpt-6.2",
        "instructions": "Answer in English.",
        "input": [
            {"role": "developer", "content": [{"type": "input_text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "input_text", "text": "How do refunds work?"}]},
        ],
    }
    return request | changes


IDS = itertools.count()


def new_id():
    """A new UUID on every call, whose first digit differs from the previous one's."""
    return f"{next(IDS) % 15 + 1:x}{str(uuid.uuid4())[1:]}"


def alternate(*values):
    """Returns each value in turn, like a build whose output changes between calls."""
    return itertools.cycle(values).__next__


def failure(build, provider="anthropic", **options):
    with pytest.raises(CacheBust) as raised:
        assert_stable(build, provider=provider, **options)
    return str(raised.value)


def field(message, label):
    return next(row.strip() for row in message.splitlines() if row.strip().startswith(f"{label}:"))


@pytest.mark.parametrize(
    ("build", "provider"), [(anthropic, "anthropic"), (chat, "openai"), (responses, "openai")]
)
def test_identical_builds_pass(build, provider):
    assert_stable(build, provider=provider)


def test_a_uuid_is_caught_with_its_path_and_hint():
    message = failure(lambda: anthropic(system=system(f"Session {new_id()}. {SYSTEM}")))
    assert message.startswith(
        "Prompt cache buster: two builds of the request differ in the part Anthropic caches."
    )
    assert field(message, "at") == "at:     system[0].text, index 8"
    assert field(message, "hint") == (
        "hint:   looks like a UUID; use a fixed value in tests, or move it after the last "
        "cache_control breakpoint"
    )


def test_a_timestamp_is_caught_when_between_moves_the_clock():
    clock = {"now": datetime(2025, 3, 14, 9, 26)}

    def build():
        return anthropic(system=system(f"Now: {clock['now']:%Y-%m-%d %H:%M}. {SYSTEM}"))

    assert_stable(build, provider="anthropic")
    message = failure(build, between=lambda: clock.update(now=clock["now"] + timedelta(minutes=1)))
    assert field(message, "at") == "at:     system[0].text, index 20"
    assert field(message, "first").startswith('first:  "Now: 2025-03-14 09:26. You answer')
    assert field(message, "second").startswith('second: "Now: 2025-03-14 09:27. You answer')
    assert "looks like a timestamp" in field(message, "hint")


@pytest.mark.parametrize(
    "stamps",
    [
        ("2025-03-14T09:26:53.589793Z", "2025-03-14T09:26:53.589794Z"),
        ("Fri, 14 Mar 2025 09:26:53 GMT", "Fri, 14 Mar 2025 09:26:54 GMT"),
        ("March 14, 2025", "March 15, 2025"),
        ("14/03/2025", "15/03/2025"),
        ("1741944413", "1741944414"),
        ("1741944413000", "1741944414000"),
    ],
)
def test_timestamps_in_text_get_the_timestamp_hint(stamps):
    build = alternate(
        *(anthropic(system=system(f"{SYSTEM}Sent {stamp}. Reply.")) for stamp in stamps)
    )
    assert "looks like a timestamp" in field(failure(build), "hint")


def test_a_unix_time_number_gets_the_timestamp_hint():
    build = alternate(
        *(anthropic(system=system(SYSTEM, sent=sent)) for sent in (1741944413, 1741944414))
    )
    message = failure(build)
    assert field(message, "at") == "at:     system[0].sent"
    assert "looks like a timestamp" in field(message, "hint")


@pytest.mark.parametrize(
    ("values", "hint"),
    [
        (("Customer 1000000123", "Customer 1000000124"), None),
        (("getUserById2Async", "getUserById3Async"), None),
        (("tok_Ab3dEf9hIjKlMnOpQrSt", "tok_Zy8xWv7uTsRqPoNmLkJi"), "looks like a random"),
        (("Session 2025-03-14", "Session 2025-03-14T09:26"), "looks like a timestamp"),
        (("cafe\u0301", "caf\u00e9"), "another Unicode normalization"),
    ],
)
def test_hints(values, hint):
    message = failure(alternate(*(anthropic(system=system(v)) for v in values)))
    hints = [row for row in message.splitlines() if row.strip().startswith("hint:")]
    assert hint in hints[0] if hint else hints == [], message


def test_values_that_only_look_the_same_are_escaped():
    message = failure(
        alternate(anthropic(system=system("cafe\u0301")), anthropic(system=system("caf\u00e9")))
    )
    assert (field(message, "first"), field(message, "second")) == (
        'first:  "cafe\\u0301"',
        'second: "caf\\u00e9"',
    )


def test_a_per_request_id_is_caught():
    ids = ("req_8f3a9c1b2d4e5f60a7b8", "req_19e0c7d2b4a6f8e1c3d5")
    build = alternate(*(anthropic(system=system(f"Trace {i}. {SYSTEM}")) for i in ids))
    message = failure(build)
    assert field(message, "at") == "at:     system[0].text, index 10"
    assert "looks like a random or per-request ID" in field(message, "hint")


def test_unsorted_json_is_caught():
    dumps = (
        json.dumps({"plan": "pro", "region": "eu"}),
        json.dumps({"region": "eu", "plan": "pro"}),
    )
    message = failure(alternate(*(anthropic(system=system(d)) for d in dumps)))
    assert field(message, "hint") == (
        "hint:   the same JSON with keys in a different order; use json.dumps(..., sort_keys=True)"
    )
    message = failure(
        alternate(*(anthropic(system=system(f"{SYSTEM}Account: {d}")) for d in dumps))
    )
    assert "unsorted JSON keys" in field(message, "hint")


def test_set_order_is_caught_in_a_nested_list():
    def tool(units):
        return {
            **WEATHER,
            "input_schema": {"type": "object", "properties": {"unit": {"enum": units}}},
        }

    build = alternate(
        anthropic(tools=[tool(["c", "f", "k"])]), anthropic(tools=[tool(["k", "c", "f"])])
    )
    message = failure(build)
    assert field(message, "at") == "at:     tools[0].input_schema.properties.unit.enum[0]"
    assert (field(message, "first"), field(message, "second")) == ('first:  "c"', 'second: "k"')
    assert "the same items in a different order" in field(message, "hint")


@pytest.mark.parametrize(
    ("make", "provider"),
    [(anthropic, "anthropic"), (chat, "openai")],
)
def test_reordered_tools_are_caught(make, provider):
    tools = make()["tools"]
    message = failure(alternate(make(tools=tools), make(tools=tools[::-1])), provider)
    assert field(message, "at") == "at:     tools[0]"
    assert field(message, "first").startswith('first:  {"')
    assert field(message, "hint") == (
        "hint:   the same tools in a different order; sort the tool list, for example by name"
    )


def test_keys_in_a_different_order_are_caught():
    def build(arguments):
        return anthropic(
            messages=[
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "get_weather",
                            "input": arguments,
                        }
                    ],
                },
                user({"type": "tool_result", "tool_use_id": "toolu_1", "content": "12C", **MARK}),
            ]
        )

    message = failure(
        alternate(build({"city": "Paris", "unit": "c"}), build({"unit": "c", "city": "Paris"}))
    )
    assert field(message, "at") == "at:     messages[1].content[0].input"
    assert field(message, "first") == 'first:  ["city", "unit"]'
    assert "the same keys in a different order" in field(message, "hint")


def test_anthropic_ignores_differences_after_the_last_breakpoint():
    assert_stable(
        lambda: anthropic(messages=[{"role": "user", "content": f"Question {new_id()}"}]),
        provider="anthropic",
    )
    assert_stable(
        lambda: anthropic(messages=[user(text(SYSTEM, **MARK), text(f"Question {new_id()}"))]),
        provider="anthropic",
    )


def test_anthropic_catches_differences_before_the_last_breakpoint():
    message = failure(
        lambda: anthropic(messages=[user(text(f"Context {new_id()}"), text(SYSTEM, **MARK))])
    )
    assert field(message, "at") == "at:     messages[0].content[0].text, index 8"


def test_anthropic_ignores_settings_that_are_not_cached():
    assert_stable(
        alternate(
            anthropic(
                metadata={"user_id": "a"}, max_tokens=100, temperature=0, stop_sequences=["x"]
            ),
            anthropic(metadata={"user_id": "b"}, max_tokens=200, stream=True),
        ),
        provider="anthropic",
    )


def test_anthropic_tool_choice_counts_only_for_cached_messages():
    choices = ({"type": "auto"}, {"type": "any"})
    assert_stable(alternate(*(anthropic(tool_choice=c) for c in choices)), provider="anthropic")
    message = failure(
        alternate(*(anthropic(tool_choice=c, cache_control={"type": "ephemeral"}) for c in choices))
    )
    assert field(message, "at") == "at:     tool_choice.type, index 1"


def test_anthropic_automatic_caching_covers_the_whole_request():
    message = failure(
        lambda: anthropic(
            cache_control={"type": "ephemeral"},
            system=f"Session {new_id()}",
            messages=[{"role": "user", "content": f"Question {new_id()}"}],
        )
    )
    assert field(message, "at") == "at:     system, index 8"
    assert field(message, "also differs") == "also differs: messages[0].content"


def test_anthropic_without_a_breakpoint_caches_nothing():
    unmarked_tool = {
        **SEARCH,
        "input_schema": {"properties": {"cache_control": {"type": "string"}}},
    }
    message = failure(lambda: anthropic(system=SYSTEM, tools=[unmarked_tool]))
    assert message.startswith(
        "Nothing is cached: the request has no cache_control breakpoint and no top-level "
        "cache_control, so Anthropic caches none of it."
    )


def test_anthropic_breakpoints_in_different_places_are_caught():
    build = alternate(
        anthropic(messages=[user(text("Context"), text("Question", **MARK))]),
        anthropic(messages=[user(text("Context", **MARK), text("Question"))]),
    )
    message = failure(build)
    assert field(message, "at") == "at:     messages[0].content[0].cache_control"
    assert field(message, "first") == "first:  (absent)"
    assert "cache_control is set in different places" in field(message, "hint")


def test_anthropic_breakpoint_inside_a_tool_result_counts():
    def build(question, note):
        return anthropic(
            system=SYSTEM,
            messages=[
                {"role": "user", "content": question},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}}
                    ],
                },
                user(
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [text("12C", **MARK)],
                    },
                    text(note),
                ),
            ],
        )

    assert_stable(lambda: build("Weather in Paris?", f"Asked at {new_id()}"), provider="anthropic")
    message = failure(lambda: build(f"Weather in Paris? {new_id()}", "Thanks"))
    assert field(message, "at") == "at:     messages[0].content, index 18"


def test_anthropic_compares_up_to_the_last_of_several_breakpoints():
    message = failure(
        lambda: anthropic(
            messages=[user(text("Context", **MARK)), user(text(f"Q {new_id()}"), text("A", **MARK))]
        )
    )
    assert field(message, "at") == "at:     messages[1].content[0].text, index 2"
    message = failure(
        lambda: anthropic(
            messages=[user(text("A", **MARK), text(f"B {new_id()}"), text("C", **MARK))]
        )
    )
    assert field(message, "at") == "at:     messages[0].content[1].text, index 2"
    message = failure(
        alternate(
            anthropic(messages=[user(text("A", **MARK), text("B"))]),
            anthropic(messages=[user(text("A", **MARK), text("B", **MARK))]),
        )
    )
    assert field(message, "at") == "at:     messages[0].content[1].cache_control"


def test_anthropic_markers_set_to_none_do_not_count():
    message = failure(lambda: anthropic(system=system(SYSTEM, cache_control=None)))
    assert message.startswith("Nothing is cached: ")
    message = failure(lambda: anthropic(system=SYSTEM, cache_control=None))
    assert message.startswith("Nothing is cached: ")


def test_anthropic_top_level_cache_control_is_compared():
    automatic = {"cache_control": {"type": "ephemeral"}}
    message = failure(alternate(anthropic(system=SYSTEM, **automatic), anthropic(system=SYSTEM)))
    assert (field(message, "at"), field(message, "second")) == (
        "at:     cache_control",
        "second: (absent)",
    )
    longer = {"cache_control": {"type": "ephemeral", "ttl": "1h"}}
    message = failure(alternate(anthropic(**automatic), anthropic(**longer)))
    assert field(message, "at") == "at:     cache_control.ttl"


@pytest.mark.parametrize(
    ("changes", "path"),
    [
        ({"model": "claude-sonnet-5-5"}, "model"),
        (
            {"mcp_servers": [{"type": "url", "url": "https://b.example", "name": "b"}]},
            "mcp_servers[0].url",
        ),
        (
            {"container": {"skills": [{"type": "custom", "skill_id": "s2"}]}},
            "container.skills[0].skill_id",
        ),
        (
            {"output_format": {"type": "json_schema", "schema": {"type": "array"}}},
            "output_format.schema.type",
        ),
        (
            {"context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}},
            "context_management",
        ),
    ],
)
def test_anthropic_settings_that_change_the_prompt(changes, path):
    base = {
        "cache_control": {"type": "ephemeral"},
        "mcp_servers": [{"type": "url", "url": "https://a.example", "name": "a"}],
        "container": {"skills": [{"type": "custom", "skill_id": "s1"}]},
        "output_format": {"type": "json_schema", "schema": {"type": "object"}},
    }
    message = failure(alternate(anthropic(**base), anthropic(**base | changes)))
    assert field(message, "at").startswith(f"at:     {path}")


def test_anthropic_mcp_tokens_are_not_compared():
    def server(token):
        return {
            "type": "url",
            "url": "https://a.example",
            "name": "a",
            "authorization_token": token,
        }

    build = alternate(anthropic(mcp_servers=[server("t1")]), anthropic(mcp_servers=[server("t2")]))
    assert_stable(build, provider="anthropic")


@pytest.mark.parametrize(
    ("changes", "path"),
    [
        ({"thinking": {"type": "adaptive"}}, "thinking"),
        ({"output_config": {"effort": "high"}}, "output_config.effort"),
        (
            {"output_config": {"format": {"type": "json_schema", "schema": {}}}},
            "output_config.format",
        ),
    ],
)
def test_anthropic_rendered_settings_count_even_before_the_tools(changes, path):
    tools = [WEATHER | MARK]
    message = failure(
        alternate(
            anthropic(tools=tools, system=SYSTEM), anthropic(tools=tools, system=SYSTEM, **changes)
        )
    )
    assert field(message, "at") == f"at:     {path}"
    assert field(message, "first") == "first:  (absent)"


def test_anthropic_speed_counts_for_the_system_prompt_but_not_the_tools():
    message = failure(alternate(anthropic(), anthropic(speed="fast")))
    assert field(message, "at") == "at:     speed"
    tools = [WEATHER | MARK]
    assert_stable(
        alternate(
            anthropic(tools=tools, system=SYSTEM),
            anthropic(tools=tools, system=SYSTEM, speed="fast"),
        ),
        provider="anthropic",
    )


def test_anthropic_images_and_citations_count_even_after_the_last_breakpoint():
    image = {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}
    context = user(text("Context", **MARK))
    build = alternate(
        anthropic(messages=[context, user(text("What is shown?"))]),
        anthropic(messages=[context, user(image, text("What is shown?"))]),
    )
    message = failure(build)
    assert field(message, "at") == "at:     image blocks in messages"
    question = user(text("What is shown?"))
    assert_stable(
        alternate(anthropic(messages=[question]), anthropic(messages=[user(image), question])),
        provider="anthropic",
    )
    source = {"type": "content", "content": [text("A chart")]}
    document = {"type": "document", "source": source}
    with_image = {**document, "source": {**source, "content": [text("A chart"), image]}}
    message = failure(
        alternate(
            anthropic(messages=[context, user(document)]),
            anthropic(messages=[context, user(with_image)]),
        )
    )
    assert field(message, "at") == "at:     image blocks in messages"
    call = {"type": "tool_use", "id": "toolu_1", "name": "draw", "input": {"shape": image}}
    called = {"role": "assistant", "content": [call]}
    assert_stable(
        alternate(
            anthropic(messages=[context, called]),
            anthropic(messages=[context, called | {"content": [call | {"input": {}}]}]),
        ),
        provider="anthropic",
    )
    assert (field(message, "first"), field(message, "second")) == ("first:  0", "second: 1")
    assert "even after the last breakpoint" in field(message, "hint")

    def document(enabled):
        source = {"type": "text", "media_type": "text/plain", "data": "Refunds take 5 days."}
        return user({"type": "document", "source": source, "citations": {"enabled": enabled}})

    message = failure(
        alternate(anthropic(messages=[document(False)]), anthropic(messages=[document(True)]))
    )
    assert field(message, "at") == "at:     citations enabled"


def test_openai_caches_the_whole_prompt():
    message = failure(
        lambda: chat(
            messages=[
                {"role": "developer", "content": SYSTEM},
                {"role": "user", "content": f"Hi {new_id()}"},
            ]
        ),
        "openai",
    )
    assert message.startswith(
        "Prompt cache buster: two builds of the request differ in the part OpenAI caches."
    )
    assert field(message, "at") == "at:     messages[1].content, index 3"
    assert field(message, "hint").endswith(
        "use a fixed value in tests, or move it to the end of the request"
    )


def test_openai_explicit_mode_caches_up_to_the_last_breakpoint():
    def build(developer, question):
        return responses(
            prompt_cache_options={"mode": "explicit"},
            input=[
                {
                    "role": "developer",
                    "content": [
                        {
                            "type": "input_text",
                            "text": developer,
                            "prompt_cache_breakpoint": {"mode": "explicit"},
                        }
                    ],
                },
                {"role": "user", "content": [{"type": "input_text", "text": question}]},
            ],
        )

    assert_stable(lambda: build(SYSTEM, f"Hi {new_id()}"), provider="openai")
    message = failure(lambda: build(f"{new_id()} {SYSTEM}", "Hi"), "openai")
    assert field(message, "at") == "at:     input[0].content[0].text, index 0"
    message = failure(lambda: responses(prompt_cache_options={"mode": "explicit"}), "openai")
    assert message == (
        'Nothing is cached: prompt_cache_options.mode is "explicit" but no content block has a '
        "prompt_cache_breakpoint, so OpenAI caches none of the request."
    )


def test_openai_instructions_count_before_gpt_6_2():
    for model in ("gpt-6.2", "ft:gpt-6.2:acme::abc123", "openai/gpt-6.2-sol", "gpt-7"):
        assert_stable(
            lambda model=model: responses(model=model, instructions=f"Request {new_id()}"),
            provider="openai",
        )
    mixed = alternate(responses(instructions="a"), responses(model="gpt-5.5", instructions="b"))
    assert field(failure(mixed, "openai"), "also differs") == "also differs: instructions"
    for model in ("gpt-5.5", "gpt-6.1"):
        message = failure(
            lambda model=model: responses(model=model, instructions=f"Request {new_id()}"),
            "openai",
        )
        assert field(message, "at") == "at:     instructions, index 8"


@pytest.mark.parametrize(
    ("key", "first", "second"),
    [
        ("model", "gpt-5.5", "gpt-5.6"),
        ("prompt_cache_key", "a", "b"),
        ("user", "a", "b"),
        ("prompt_cache_options", {"mode": "implicit"}, {"mode": "implicit", "ttl": "30m"}),
        ("tools", [], [{"type": "web_search"}]),
        ("functions", [], [{"name": "f"}]),
        ("parallel_tool_calls", True, False),
        ("text", {"format": {"type": "text"}}, {"format": {"type": "json_object"}}),
        ("response_format", {"type": "text"}, {"type": "json_object"}),
        ("reasoning", {"effort": "low"}, {"effort": "high"}),
        ("reasoning_effort", "low", "high"),
        ("text", {"verbosity": "low"}, {"verbosity": "high"}),
        ("verbosity", "low", "high"),
        ("context_management", [], [{"type": "compaction"}]),
        ("prompt", {"id": "pmpt_1", "version": "1"}, {"id": "pmpt_1", "version": "2"}),
        ("previous_response_id", "resp_1", "resp_2"),
        ("conversation", "conv_1", "conv_2"),
    ],
)
def test_openai_settings_that_change_the_prefix(key, first, second):
    message = failure(alternate(chat(**{key: first}), chat(**{key: second})), "openai")
    assert field(message, "at").startswith(f"at:     {key}")


def test_openai_settings():
    message = failure(lambda: chat(prompt_cache_key=f"req-{new_id()}"), "openai")
    assert field(message, "at") == "at:     prompt_cache_key, index 4"
    message = failure(
        alternate(responses(reasoning={"effort": "low"}), responses(reasoning={"effort": "high"})),
        "openai",
    )
    assert field(message, "at") == "at:     reasoning.effort, index 0"
    assert_stable(
        alternate(
            chat(
                tool_choice="auto", temperature=0, metadata={"run": "a"}, max_completion_tokens=10
            ),
            chat(tool_choice="none", temperature=1, metadata={"run": "b"}, store=True),
        ),
        provider="openai",
    )


def test_huge_values_are_shortened():
    halves = ("a" * 500_000, "b" * 500_000)
    build = alternate(
        *(anthropic(system=system(halves[0] + middle + halves[1])) for middle in ("1", "2"))
    )
    message = failure(build)
    assert field(message, "at") == "at:     system[0].text, index 500,000"
    assert field(message, "first") == f'first:  "…{"a" * 30}1{"b" * 49}…" (1,000,001 characters)'
    assert len(message) < 1000

    big = {"role": "user", "content": "x" * 100_000}
    message = failure(
        alternate(
            anthropic(cache_control={"type": "ephemeral"}),
            anthropic(
                cache_control={"type": "ephemeral"}, messages=[anthropic()["messages"][0], big]
            ),
        )
    )
    assert field(message, "at") == "at:     messages[1]"
    assert field(message, "first") == "first:  (absent)"
    assert field(message, "second").endswith(
        '"content": "xxx' + "x" * 48 + "… (100,031 characters)"
    )
    assert len(message) < 1000


def test_values_are_shown_printable():
    build = alternate(
        *(anthropic(system=system(f"{SYSTEM}\x1b[2J{c}\u202e\U000e0041")) for c in "ab")
    )
    message = failure(build)
    assert not {"\x1b", "\u202e", "\U000e0041"} & set(message)
    assert "\\u001b[2Ja\\u202e\\U000e0041" in field(message, "first")


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (datetime(2025, 3, 14), "system[0].text is a datetime, which is not JSON"),
        (
            {"c", "f"},
            "system[0].text is a set, which is not JSON and has no fixed order; use a sorted list",
        ),
        (b"bytes", "system[0].text is a bytes, which is not JSON"),
        (float("nan"), "system[0].text is nan, which is not valid JSON"),
        ({1: "x"}, "system[0].text has the key 1; JSON keys must be strings"),
    ],
)
def test_values_that_are_not_json_are_a_clear_error(value, error):
    with pytest.raises(TypeError, match=error.replace("[", "\\[").replace("]", "\\]")):
        assert_stable(lambda: anthropic(system=system(value)), provider="anthropic")


def test_bad_arguments():
    with pytest.raises(
        ValueError, match="provider must be 'anthropic', 'openai' or 'gemini', not 'mistral'"
    ):
        assert_stable(anthropic, provider="mistral")
    with pytest.raises(
        TypeError, match="build\\(\\) must return the request body as a dict, not list"
    ):
        assert_stable(lambda: [anthropic()], provider="anthropic")


def test_sdk_objects_and_unset_parameters_are_accepted():
    class Block:
        """Dumps like a pydantic model: a datetime in Python mode, a string in JSON mode."""

        def __init__(self, value):
            self.value = value

        def model_dump(self, mode="python"):
            sent = datetime(2025, 3, 14) if mode == "python" else "2025-03-14T00:00:00"
            return {"type": "text", "text": self.value, **MARK, "sent": sent}

    class Legacy:
        def __init__(self, value):
            self.value = value

        def model_dump(self):
            return {"type": "text", "text": self.value, **MARK}

    class NotGiven:
        pass

    class Omit:
        pass

    class Effort(str, Enum):  # noqa: UP042 - str() of this kind gives "Effort.HIGH"
        HIGH = "high"

    class Size(IntEnum):
        BIG = 4096

    assert_stable(
        alternate(
            anthropic(system=[Block(SYSTEM)], temperature=NotGiven(), top_k=Omit(), max_tokens=1),
            anthropic(system=system(SYSTEM, sent="2025-03-14T00:00:00"), max_tokens=2),
        ),
        provider="anthropic",
    )
    assert_stable(
        alternate(
            anthropic(
                output_config={"effort": Effort.HIGH, "n": Size.BIG}, tools=(WEATHER, SEARCH)
            ),
            anthropic(output_config={"effort": "high", "n": 4096}, tools=[WEATHER, SEARCH]),
        ),
        provider="anthropic",
    )
    message = failure(lambda: anthropic(system=[Legacy(new_id())]))
    assert field(message, "at") == "at:     system[0].text, index 0"


def test_numbers_must_match_in_type():
    message = failure(
        alternate(anthropic(system=system(SYSTEM, n=1)), anthropic(system=system(SYSTEM, n=1.0)))
    )
    assert (field(message, "first"), field(message, "second")) == ("first:  1", "second: 1.0")
    assert "an int in one build and a float in the other" in field(message, "hint")
    message = failure(
        alternate(
            anthropic(system=system(SYSTEM, flag=True)), anthropic(system=system(SYSTEM, flag=1))
        )
    )
    assert (field(message, "first"), field(message, "second")) == ("first:  true", "second: 1")


def test_a_build_that_grows_shared_state_is_caught():
    history = [{"role": "user", "content": "Hi"}]

    def build():
        history.append({"role": "user", "content": "And refunds?"})
        return anthropic(messages=list(history), cache_control={"type": "ephemeral"})

    message = failure(build)
    assert field(message, "at") == "at:     messages[2]"
    assert "one build has more items" in field(message, "hint")


@pytest.mark.parametrize(
    "form", ["%B %d, %Y", "%d %b %Y", "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%y"]
)
def test_todays_date_gives_a_warning(form):
    today = f"{date.today():{form}}"
    with pytest.warns(CacheGuardWarning) as caught:
        assert_stable(
            lambda: anthropic(system=system(f"Today is {today}. {SYSTEM}")), provider="anthropic"
        )
    assert str(caught[0].message).startswith(
        f"system[0].text contains {json.dumps(today)}, which looks like today's date: it changes"
    )
    assert caught[0].filename == __file__


def test_the_current_time_gives_a_warning():
    now = datetime.now(UTC)
    with pytest.warns(CacheGuardWarning) as caught:
        assert_stable(
            lambda: anthropic(
                system=system(f"Now {now:%Y-%m-%dT%H:%M}. Today {now:%Y-%m-%d}. {SYSTEM}")
            ),
            provider="anthropic",
        )
    assert str(caught[0].message).startswith(
        f'system[0].text contains "{now:%Y-%m-%dT%H:%M}" (and 1 more like it), which looks like '
        "the current time"
    )
    with pytest.warns(CacheGuardWarning, match="looks like the current time"):
        assert_stable(
            lambda: anthropic(system=system(f"{now:%a %b %d %H:%M:%S %Y}. {SYSTEM}")),
            provider="anthropic",
        )
    with pytest.warns(CacheGuardWarning, match="system\\[0\\].sent contains"):
        assert_stable(
            lambda: anthropic(system=system(SYSTEM, sent=int(now.timestamp() * 1000))),
            provider="anthropic",
        )


def test_other_dates_give_no_warning():
    year_ago = int(datetime.now(UTC).timestamp()) - 365 * 86_400
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_stable(
            lambda: anthropic(
                system=system(f"Due {date.today() + timedelta(days=3)}, at {year_ago}. {SYSTEM}")
            ),
            provider="anthropic",
        )


def test_openai_breakpoint_must_be_on_a_content_block():
    schema = {"type": "object", "properties": {"prompt_cache_breakpoint": {"type": "string"}}}
    tools = [{"type": "function", "name": "search_docs", "parameters": schema}]
    message = failure(
        lambda: responses(
            prompt_cache_options={"mode": "explicit"},
            input=[
                {"type": "additional_tools", "role": "developer", "tools": tools},
                {"role": "user", "content": f"Asked at {new_id()}"},
            ],
        ),
        "openai",
    )
    assert message.startswith("Nothing is cached: ")


def test_more_differences():
    message = failure(alternate(anthropic(), anthropic(system=system(SYSTEM, extra=1))))
    assert field(message, "at") == "at:     system[0].extra"
    assert (field(message, "first"), field(message, "second")) == ("first:  (absent)", "second: 1")
    assert "hint:" not in message
    message = failure(alternate(*(anthropic(system=system(t)) for t in ('{"a": 1}', '{"a":1}'))))
    assert "the same JSON written differently" in field(message, "hint")
    with pytest.raises(AssertionError):
        assert_stable(lambda: anthropic(system=system(new_id())), provider="anthropic")


def test_hints_survive_deeply_nested_json_text():
    message = failure(alternate(*(anthropic(system=system("[" * 100_000 + c)) for c in "ab")))
    assert field(message, "at") == "at:     system[0].text, index 100,000"


def gemini_rest(**changes):
    """A GenerateContent REST body."""
    request = {
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "tools": [{"functionDeclarations": [{"name": "get_weather"}, {"name": "search_docs"}]}],
        "contents": [{"role": "user", "parts": [{"text": "How do refunds work?"}]}],
        "generationConfig": {"temperature": 0.2, "thinkingConfig": {"thinkingLevel": "low"}},
    }
    return request | changes


def gemini_sdk(**changes):
    """Keyword arguments for the Python SDK's generate_content."""
    config = {"system_instruction": SYSTEM, "temperature": 0.2, "max_output_tokens": 500}
    request = {"model": "gemini-3.6-flash", "contents": "How do refunds work?", "config": config}
    return request | changes


def interactions(**changes):
    request = {
        "model": "gemini-4-neon",
        "system_instruction": SYSTEM,
        "input": "How do refunds work?",
        "generation_config": {"thinking_level": "high", "temperature": 1},
        "store": False,
    }
    return request | changes


@pytest.mark.parametrize("make", [gemini_rest, gemini_sdk, interactions])
def test_gemini_identical_builds_pass(make):
    assert_stable(make, provider="gemini")


def test_gemini_compares_the_whole_prompt_in_render_order():
    message = failure(
        lambda: gemini_rest(
            systemInstruction={"parts": [{"text": f"Session {new_id()}. {SYSTEM}"}]},
            contents=[{"role": "user", "parts": [{"text": f"Asked at {new_id()}"}]}],
        ),
        "gemini",
    )
    assert message.startswith(
        "Prompt cache buster: two builds of the request differ in the part Gemini caches."
    )
    assert field(message, "at") == "at:     systemInstruction.parts[0].text, index 8"
    assert field(message, "hint").endswith("or move it to the end of the request")
    assert field(message, "also differs") == "also differs: contents[0].parts[0].text"
    message = failure(lambda: gemini_sdk(contents=f"Asked at {new_id()}"), "gemini")
    assert field(message, "at") == "at:     contents, index 9"


def test_gemini_settings():
    message = failure(
        alternate(
            gemini_sdk(), gemini_sdk(config=gemini_sdk()["config"] | {"system_instruction": "x"})
        ),
        "gemini",
    )
    assert field(message, "at") == "at:     config.system_instruction, index 0"
    levels = (interactions(), interactions(generation_config={"thinking_level": "low"}))
    message = failure(alternate(*levels), "gemini")
    assert field(message, "at") == "at:     generation_config.thinking_level, index 0"
    tools = gemini_rest()["tools"][0]["functionDeclarations"]
    message = failure(
        alternate(gemini_rest(), gemini_rest(tools=[{"functionDeclarations": tools[::-1]}])),
        "gemini",
    )
    assert field(message, "at") == "at:     tools[0].functionDeclarations[0]"
    sampling = {"temperature": 1, "maxOutputTokens": 10, "seed": 3, "topK": 4}
    config = gemini_rest()["generationConfig"] | sampling
    assert_stable(
        alternate(gemini_rest(), gemini_rest(generationConfig=config, labels={"run": "b"})),
        provider="gemini",
    )
    assert_stable(
        alternate(
            interactions(),
            interactions(store=True, stream=True)
            | {"generation_config": {"thinking_level": "high"}},
        ),
        provider="gemini",
    )


@pytest.mark.parametrize(
    ("provider", "model", "minimum"),
    [
        ("anthropic", "claude-opus-5-5", 512),
        ("anthropic", "claude-sonnet-4-6", 1024),
        ("anthropic", "claude-opus-4-20250514", 1024),
        ("anthropic", "claude-opus-4-1-20250805", 1024),
        ("anthropic", "claude-opus-4-7", 2048),
        ("anthropic", "claude-haiku-4-5@20251001", 4096),
        ("openai", "gpt-5.6", 1024),
        ("openai", "openai/gpt-6.2-sol", 1024),
        ("gemini", "gemini-2.5-flash", 2048),
        ("gemini", "models/gemini-3.6-flash", 4096),
        ("gemini", "gemini-4-neon", 4096),
    ],
)
def test_documented_minimums(provider, model, minimum):
    make = {"anthropic": anthropic, "openai": responses, "gemini": gemini_sdk}[provider]
    assert_stable(lambda: make(model=model), provider=provider, count_tokens=lambda body: minimum)
    message = failure(lambda: make(model=model), provider, count_tokens=lambda body: minimum - 1)
    assert message.endswith(
        f"is {minimum - 1:,} tokens, below the minimum for {model}, {minimum:,} tokens, so it is "
        "never cached."
    )


@pytest.mark.parametrize(
    ("provider", "model"),
    [
        ("anthropic", "claude-sonnet-4-5"),
        ("anthropic", "anthropic.claude-opus-5-5"),
        ("openai", "gpt-5.5"),
        ("openai", "my-azure-deployment"),
        ("gemini", "gemini-2.0-flash"),
        ("gemini", None),
    ],
)
def test_models_without_a_documented_minimum(provider, model):
    make = {"anthropic": anthropic, "openai": responses, "gemini": gemini_sdk}[provider]
    with pytest.raises(
        ValueError,
        match=f"no documented minimum cacheable length for the model {model!r}; pass min_tokens",
    ):
        assert_stable(lambda: make(model=model), provider=provider, count_tokens=lambda body: 5000)
    message = failure(
        lambda: make(model=model), provider, count_tokens=lambda body: 99, min_tokens=100
    )
    assert message == (
        f"Too short to cache: the part {NAMES[provider]} caches is 99 "
        "tokens, below the minimum given, 100 tokens, so it is never cached."
    )


def test_count_tokens_receives_the_cached_part():
    bodies = []

    def count(body):
        bodies.append(body)
        return 600

    assert_stable(
        lambda: anthropic(output_config={"effort": "high"}),
        provider="anthropic",
        count_tokens=count,
    )
    assert bodies == [
        {
            "model": "claude-opus-5-5",
            "output_config": {"effort": "high"},
            "tools": [WEATHER, SEARCH],
            "system": system(SYSTEM),
        }
    ]
    bodies.clear()
    assert_stable(chat, provider="openai", count_tokens=count, min_tokens=1)
    assert bodies == [chat(model="gpt-5.5")]


def test_count_tokens_errors():
    with pytest.raises(TypeError, match="count_tokens must return the number of tokens, not 'x'"):
        assert_stable(anthropic, provider="anthropic", count_tokens=lambda body: "x")
    with pytest.raises(ValueError, match="min_tokens needs count_tokens"):
        assert_stable(anthropic, provider="anthropic", min_tokens=100)
    with pytest.raises(CacheBust, match="^Prompt cache buster"):
        assert_stable(
            lambda: anthropic(system=system(new_id())),
            provider="anthropic",
            count_tokens=lambda body: pytest.fail("counted a request that is not stable"),
        )
