"""Find the first difference between two prefixes, guess its cause, and show it readably."""

import json
import re
import time
import unicodedata
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import date, datetime

from cacheguard.rules import ABSENT, child

WIDTH = 80
BEFORE = 30
UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
RANDOM_ID = re.compile(
    r"(?<![0-9A-Za-z])(?=[0-9a-fA-F]*[0-9])(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{12,}(?![0-9A-Za-z])"
    r"|(?=(?:[\w-]*\d){2})(?=[\w-]*[a-z])(?=[\w-]*[A-Z])[A-Za-z0-9_-]{20,}"
)
MONTH = r"(?i:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?)"
TIMESTAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?)?(?:Z|[+-]\d{2}:?\d{2})?"
    r"|\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?: ?(?i:[ap]m))?"
    r"|\d{1,4}/\d{1,2}/\d{2,4}"
    rf"|{MONTH} \d{{1,2}}(?:st|nd|rd|th)?,? \d{{4}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)? {MONTH},? \d{{4}}",
)
# A number that is not part of a longer number or a decimal, so a sentence's full stop may follow.
NUMBER = r"(?<!\d)(?<!\d\.){}(?!\d)(?!\.\d)"
# Dates that can be checked against today's: year first, day and month in either order, English
# month names, and time.ctime(). A `time` group, or a time right after the date, marks a time.
DATES = [
    re.compile(r"(?<!\d)(?P<y>\d{4})[-/](?P<m>\d{1,2})[-/](?P<d>\d{1,2})(?!\d)"),
    re.compile(NUMBER.format(r"(?P<a>\d{1,2})([-/.])(?P<b>\d{1,2})\2(?P<y>\d{4}|\d{2})")),
    re.compile(rf"\b(?P<mon>{MONTH}) (?P<d>\d{{1,2}})(?:st|nd|rd|th)?,? (?P<y>\d{{4}})\b"),
    re.compile(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)? (?P<mon>{MONTH}),? (?P<y>\d{{4}})\b"),
    re.compile(
        rf"\b(?P<mon>{MONTH}) +(?P<d>\d{{1,2}}) (?P<time>\d{{1,2}}:\d{{2}}\S*) (?P<y>\d{{4}})\b"
    ),
]
TIME_AFTER = re.compile(r"(?:[T ]|,? at |, )\d{1,2}:\d{2}")
EPOCH = re.compile(NUMBER.format(r"(?:\d{10}(?:\.\d+)?|\d{13})"))
TEN_YEARS = 10 * 365 * 86_400
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

UNICODE = (
    "the same text in another Unicode normalization; normalize it, for example with "
    'unicodedata.normalize("NFC", text)'
)
LOOKS_LIKE = {
    "timestamp": "looks like a timestamp",
    "uuid": "looks like a UUID",
    "id": "looks like a random or per-request ID",
}
REORDERED = (
    "the same items in a different order, such as a set or dict turned into a list; sort them"
)
REORDERED_TOOLS = "the same tools in a different order; sort the tool list, for example by name"
KEY_ORDER = (
    "the same keys in a different order; providers render tool inputs and JSON schemas in the "
    "order given, so build the dict in a fixed order"
)
JSON_ORDER = "the same JSON with keys in a different order; use json.dumps(..., sort_keys=True)"
JSON_FORMAT = "the same JSON written differently, such as other spacing; serialise it the same way"
SHUFFLED = (
    "the same characters in a different order, such as unsorted JSON keys or a joined set; "
    "sort before serialising or joining"
)
NUMBER_TYPE = "an int in one build and a float in the other; JSON writes them differently"
MOVED_MARKER = "cache_control is set in different places in the two builds"
EXTRA_ITEM = (
    "one build has more items; if the build adds to shared state, such as a module-level list, "
    "give each call its own copy"
)
SECTION_HINTS = {
    "image blocks in messages": (
        "an image was added or removed; that changes the cached messages even after the last "
        "breakpoint"
    ),
    "citations enabled": "turning citations on or off changes the cached system prompt",
}


@dataclass(frozen=True)
class Difference:
    path: str
    first: object
    second: object
    hint: str | None = None
    offset: int | None = None


def compare(first, second):
    """The first difference in each part of two prefixes, given as (path, value) pairs."""
    a, b = dict(first), dict(second)
    found = []
    for path in dict.fromkeys(path for path, _ in first + second):
        if change := difference(a.get(path, ABSENT), b.get(path, ABSENT), path):
            found.append(replace(change, hint=SECTION_HINTS.get(path, change.hint)))
    return found


def difference(a, b, path):
    """The first difference between two JSON values, in the order they would be serialised."""
    if type(a) is not type(b):
        return Difference(path, a, b, NUMBER_TYPE if {type(a), type(b)} == {int, float} else None)
    if isinstance(a, dict):
        return dict_difference(a, b, path)
    if isinstance(a, list):
        return list_difference(a, b, path)
    if repr(a) == repr(b):
        return None
    if isinstance(a, str):
        offset = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
        offset = min(len(a), len(b)) if offset is None else offset
        return Difference(path, a, b, string_hint(a, b, offset), offset)
    unix = unix_seconds(a) and unix_seconds(b)
    return Difference(path, a, b, LOOKS_LIKE["timestamp"] if unix else None)


def dict_difference(a, b, path):
    for key_a, key_b in zip(a, b, strict=False):
        if key_a != key_b:
            if key_a not in b or key_b not in a:
                return missing(a, b, key_a if key_a not in b else key_b, path)
            return Difference(path, list(a), list(b), KEY_ORDER if set(a) == set(b) else None)
        if found := difference(a[key_a], b[key_b], child(path, key_a)):
            return found
    if len(a) != len(b):
        return missing(a, b, list(a if len(a) > len(b) else b)[min(len(a), len(b))], path)
    return None


def missing(a, b, key, path):
    """A key that only one of two dicts has."""
    hint = MOVED_MARKER if key == "cache_control" else None
    return Difference(child(path, key), a.get(key, ABSENT), b.get(key, ABSENT), hint)


def list_difference(a, b, path):
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if found := difference(x, y, child(path, i)):
            if len(a) == len(b) and sorted(map(dump, a)) == sorted(map(dump, b)):
                return Difference(
                    child(path, i), x, y, REORDERED_TOOLS if path == "tools" else REORDERED
                )
            return found
    if len(a) != len(b):
        i = min(len(a), len(b))
        first, second = (a[i], ABSENT) if i < len(a) else (ABSENT, b[i])
        return Difference(child(path, i), first, second, EXTRA_ITEM)
    return None


def string_hint(a, b, offset):
    if unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b):
        return UNICODE
    patterns = (("uuid", UUID), ("timestamp", TIMESTAMP), ("timestamp", EPOCH), ("id", RANDOM_ID))
    for kind, pattern in patterns:
        found = [covering(pattern, text, offset) for text in (a, b)]
        if all(found) and (pattern is not EPOCH or all(unix_seconds(float(m[0])) for m in found)):
            return LOOKS_LIKE[kind]
    shuffled = Counter(a) == Counter(b)
    try:
        if canonical(json.loads(a)) == canonical(json.loads(b)):
            return JSON_ORDER if shuffled else JSON_FORMAT
    except (ValueError, RecursionError):
        pass
    return SHUFFLED if shuffled else None


def covering(pattern, text, offset):
    """The match of `pattern` in `text` that contains the character at `offset`, if any."""
    for found in pattern.finditer(text, max(0, offset - 40), offset + 40):
        if found.start() <= offset < found.end() or found.end() == offset == len(text):
            return found
    return None


def unix_seconds(value):
    """A number within ten years of now as Unix seconds, read as seconds or milliseconds."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    seconds = value / 1000 if value >= 1e11 else value
    return seconds if abs(seconds - time.time()) < TEN_YEARS else None


def canonical(value):
    return json.dumps(value, sort_keys=True)


def dump(value, escape=False):
    return json.dumps(value, ensure_ascii=escape)


def printable(text):
    return "".join(
        c if c.isprintable() else f"\\u{ord(c):04x}" if ord(c) <= 0xFFFF else f"\\U{ord(c):08x}"
        for c in text
    )


def show(value, offset=None, escape=False):
    """A short, printable rendering of `value`, around `offset` for a long string.

    `escape` writes every character outside ASCII as an escape.
    """
    if value is ABSENT:
        return "(absent)"
    if isinstance(value, str) and offset is not None and len(value) > WIDTH:
        start = max(0, min(offset - BEFORE, len(value) - WIDTH))
        end = start + WIDTH
        text = ("…" if start else "") + value[start:end] + ("…" if end < len(value) else "")
        return f"{printable(dump(text, escape))} ({len(value):,} characters)"
    text = dump(value, escape)
    if len(text) > WIDTH:
        return f"{printable(text[:WIDTH])}… ({len(text):,} characters)"
    return printable(text)


def clock_values(value, path, now):
    """(path, text, has_time) for each value that looks like the current time or today's date."""
    found = []
    if recent(value, now):
        found.append((path, dump(value), True))
    elif isinstance(value, str):
        found += [
            (path, match[0], True)
            for match in EPOCH.finditer(value)
            if recent(float(match[0]), now)
        ]
        today = {now.date(), datetime.now().date()}
        for pattern in DATES:
            for match in pattern.finditer(value):
                if today & candidates(match):
                    after = TIME_AFTER.match(value, match.end())
                    text = value[match.start() : after.end() if after else match.end()]
                    found.append((path, text, bool(after or match.groupdict().get("time"))))
    elif isinstance(value, dict):
        for key, item in value.items():
            found += clock_values(item, child(path, key), now)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            found += clock_values(item, child(path, i), now)
    return found


def recent(value, now):
    """Whether a number is a Unix time within a day of `now`."""
    seconds = unix_seconds(value)
    return seconds is not None and abs(seconds - now.timestamp()) < 86_400


def candidates(match):
    """The dates a match can stand for (DD/MM/YYYY and MM/DD/YYYY are both tried)."""
    parts = match.groupdict()
    year = int(parts["y"]) + (2000 if len(parts["y"]) == 2 else 0)
    if parts.get("mon"):
        orders = [(MONTHS.index(parts["mon"][:3].lower()) + 1, int(parts["d"]))]
    elif parts.get("a"):
        orders = [(int(parts["a"]), int(parts["b"])), (int(parts["b"]), int(parts["a"]))]
    else:
        orders = [(int(parts["m"]), int(parts["d"]))]
    dates = set()
    for month, day in orders:
        with suppress(ValueError):
            dates.add(date(year, month, day))
    return dates
