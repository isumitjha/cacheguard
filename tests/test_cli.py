import io
import json
import sys
from importlib.metadata import entry_points

import pytest

from cacheguard.cli import main

REQUEST = {
    "model": "claude-opus-5-5",
    "system": [{"type": "text", "text": "You answer billing questions.", "cache_control": {}}],
    "messages": [{"role": "user", "content": "How do refunds work?"}],
}


@pytest.fixture
def save(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def write(name, body):
        (tmp_path / name).write_bytes(
            body if isinstance(body, bytes) else json.dumps(body).encode()
        )
        return name

    return write


def test_same_cached_part(save, capsys):
    other = REQUEST | {"messages": [{"role": "user", "content": "Something else"}]}
    assert main(["diff", "-p", "anthropic", save("a.json", REQUEST), save("b.json", other)]) == 0
    assert (
        capsys.readouterr().out == "a.json and b.json are the same in the part Anthropic caches.\n"
    )


def test_different_cached_part(save, capsys):
    system = [
        {"type": "text", "text": "You answer billing questions. 1764929701", "cache_control": {}}
    ]
    other = REQUEST | {"system": system}
    assert (
        main(["diff", "--provider", "anthropic", save("a.json", REQUEST), save("b.json", other)])
        == 1
    )
    assert capsys.readouterr().out.splitlines()[:2] == [
        "Prompt cache buster: a.json and b.json differ in the part Anthropic caches.",
        "  at:     system[0].text, index 29",
    ]


def test_nothing_cached(save, capsys):
    plain = {"model": "gpt-5.5", "prompt_cache_options": {"mode": "explicit"}, "input": "Hi"}
    assert main(["diff", "-p", "openai", save("a.json", plain), save("b.json", plain)]) == 1
    assert capsys.readouterr().out.startswith("Nothing is cached: ")


def test_standard_input(save, capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(json.dumps(REQUEST).encode())))
    assert main(["diff", "-p", "anthropic", "-", save("b.json", REQUEST)]) == 0
    assert capsys.readouterr().out.startswith("standard input and b.json are the same")


@pytest.mark.parametrize(
    ("content", "error"),
    [
        (None, "missing.json: No such file or directory"),
        (b'{"model": "m",', "bad.json:1:15: Expecting property name enclosed in double quotes"),
        (b'{"temperature": NaN}', "bad.json: NaN is not valid JSON"),
        (b"[1, 2]", "bad.json: expected a JSON object"),
        (b'{"model": "\xff"}', "bad.json: not UTF-8"),
    ],
)
def test_unreadable_requests(save, capsys, content, error):
    first = "missing.json" if content is None else save("bad.json", content)
    assert main(["diff", "-p", "openai", first, save("ok.json", REQUEST)]) == 2
    assert capsys.readouterr().err == f"cacheguard: {error}\n"


def test_requests_nested_too_deeply(save, capsys):
    tools = []
    for _ in range(600):
        tools = [tools]
    first = second = save("a.json", REQUEST | {"tools": tools})
    assert main(["diff", "-p", "anthropic", first, second]) == 2
    assert capsys.readouterr().err == "cacheguard: the requests are nested too deeply to compare\n"


def test_bad_arguments(capsys):
    with pytest.raises(SystemExit) as raised:
        main(["diff", "-p", "openai", "-", "-"])
    assert raised.value.code == 2
    assert "only one of the two requests can come from standard input" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["diff", "-p", "mistral", "a.json", "b.json"])
    assert "invalid choice: 'mistral'" in capsys.readouterr().err


def test_console_script_is_installed():
    (script,) = entry_points(group="console_scripts", name="cacheguard")
    assert script.value == "cacheguard.cli:main"
