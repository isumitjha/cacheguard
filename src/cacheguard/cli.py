"""`cacheguard diff`: compare the cached part of two logged request bodies."""

import argparse
import json
import sys
from pathlib import Path

from cacheguard import NAMES, CacheBust, check, diff, rules


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cacheguard", description="Find prompt-cache busters.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser(
        "diff",
        help="compare the cached part of two request bodies saved as JSON",
        description="Compare the part of two request bodies that the provider caches. Exits 0 "
        "if it is the same, 1 if it differs or nothing is cached, 2 if a file cannot be read or "
        "the requests are nested too deeply.",
    )
    command.add_argument("first", help="JSON file with a request body, or - for standard input")
    command.add_argument("second", help="JSON file with another request body, or -")
    command.add_argument("-p", "--provider", required=True, choices=rules.PROVIDERS)
    args = parser.parse_args(argv)
    if args.first == args.second == "-":
        parser.error("only one of the two requests can come from standard input")
    try:
        first, second = load(args.first), load(args.second)
    except ValueError as error:
        print(f"cacheguard: {error}", file=sys.stderr)
        return 2
    names = f"{name(args.first)} and {name(args.second)}"
    try:
        check(first, second, args.provider, names)
    except CacheBust as bust:
        print(bust)
        return 1
    except RecursionError:
        print("cacheguard: the requests are nested too deeply to compare", file=sys.stderr)
        return 2
    print(f"{names} are the same in the part {NAMES[args.provider]} caches.")
    return 0


def name(path):
    return "standard input" if path == "-" else diff.printable(path)


def load(path):
    """The request body in a JSON file, or a ValueError that says what is wrong with it."""
    try:
        data = sys.stdin.buffer.read() if path == "-" else Path(path).read_bytes()
        body = json.loads(data.decode("utf-8-sig"), parse_constant=reject)
        if not isinstance(body, dict):
            raise TypeError("expected a JSON object")
        return rules.plain(body)
    except OSError as error:
        raise ValueError(f"{name(path)}: {error.strerror}") from None
    except UnicodeDecodeError:
        raise ValueError(f"{name(path)}: not UTF-8") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"{name(path)}:{error.lineno}:{error.colno}: {error.msg}") from None
    except (ValueError, TypeError, RecursionError) as error:
        raise ValueError(f"{name(path)}: {error}") from None


def reject(constant):
    raise ValueError(f"{constant} is not valid JSON")
