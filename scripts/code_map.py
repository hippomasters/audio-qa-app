#!/usr/bin/env python3
"""Keep MAP.md in step with the code. Needs only Python 3.12 and git.

    python scripts/code_map.py          refresh line numbers, add new functions, drop deleted ones, rebuild docs/MAP_TESTS_EVAL.md
    python scripts/code_map.py --check  change nothing; exit 1 when the map is wrong, and list descriptions to review
    python scripts/code_map.py --find X print only the lines of the map that name X

Descriptions in MAP.md are written by hand and are kept. A new function gets TODO until somebody describes it.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "MAP.md"
MORE = ROOT / "docs" / "MAP_TESTS_EVAL.md"
TODO = "TODO: describe"
MAPPED = re.compile(r"^(audioqa/.*\.(py|ts|tsx)|install\.(sh|ps1)|scripts/.*\.(py|sh))$")
NOT_MAPPED = re.compile(r"\.test\.ts$|/e2e/|\.config\.ts$|/static/")
GENERATED = re.compile(r"^(tests|eval|bench)/.*\.py$|^audioqa/app/web/(e2e/.*|src/.*\.test)\.ts$")
SYMBOL_LINE = re.compile(r"^- L\d+ `([^`]+)`(?: \*\*[^*]+\*\*)? — (.*)$")
FILE_LINE = re.compile(r"^### `([^`]+)`$")
REFERENCE = re.compile(r"`([\w./-]+\.(?:py|tsx?|sh|ps1)):([\w.]+)`")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, encoding="utf-8").stdout


def files() -> list[str]:
    return [f for f in git("ls-files", "-co", "--exclude-standard").splitlines() if (ROOT / f).is_file()]


# ---- find the functions of a file: (name, line, web address, text of the body)
def python_symbols(text: str) -> list[tuple[str, int, str, str]]:
    out = []

    def route(node) -> str:
        for d in node.decorator_list:
            if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.args and d.func.attr in ("get", "post", "put", "delete"):
                return f"{d.func.attr.upper()} {ast.literal_eval(d.args[0])}"
        return ""

    def visit(body, prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                out.append((prefix + node.name, node.lineno, "", ast.unparse(node) if not prefix else ""))
                visit(node.body, f"{prefix}{node.name}.")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append((prefix + node.name, node.lineno, route(node), ast.unparse(node)))
                visit([n for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and route(n)], f"{prefix}{node.name}.")

    visit(ast.parse(text).body, "")
    return out


TS_TOP = re.compile(r"^(?:export )?(?:async )?(?:function|class|interface|type) (\w+)|^(?:export )?const (\w+) = (?:async )?(?:\(|\{|new |useSync)|^export const (\w+)")
TS_INNER = re.compile(r"^  (?:async )?function (\w+)|^  (?:private )?(?:async )?(\w+)(?: = )?\([^;]*\{$|^  (\w+): (?:async )?\(.*=>|^  (\w+) = \(.*=>")
SHELL = re.compile(r"^\s*(?:function )?([\w-]+)\(\) ?\{|^\s*function ([\w-]+)")
KEYWORDS = {"if", "for", "while", "switch", "return", "catch"}


def text_symbols(text: str, path: str) -> list[tuple[str, int, str, str]]:
    lines, out, outer = text.splitlines(), [], ""
    starts = []
    for number, line in enumerate(lines, 1):
        if path.endswith((".sh", ".ps1")):
            if m := SHELL.match(line):
                starts.append((m[1] or m[2], number, ""))
            continue
        if m := TS_TOP.match(line):
            outer = next(g for g in m.groups() if g)
            starts.append((outer, number, ""))
        elif outer and (m := TS_INNER.match(line)):
            name = next(g for g in m.groups() if g)
            if name in KEYWORDS or name == "useEffect" or outer.endswith("Props") or (m[3] and outer != "api"):
                continue
            here = line if "/api/" in line else line + lines[number] if m[3] else ""
            address = re.search(r"[`\"](/api[^`\"]*)[`\"]", here)
            method = re.search(r"\"(POST|PUT|DELETE)\"", here)
            shown = re.sub(r"\$\{(?:encodeURIComponent\()?(\w+)\)?\}", r"{\1}", address[1]) if address else ""
            starts.append((f"{outer}.{name}", number, f"{method[1] if method else 'GET'} {shown}" if shown else ""))
    for i, (name, number, address) in enumerate(starts):
        end = starts[i + 1][1] - 1 if i + 1 < len(starts) else len(lines)
        out.append((name, number, address, "\n".join(lines[number - 1:end])))
    return out


def symbols(path: str, text: str | None = None) -> list[tuple[str, int, str, str]]:
    text = (ROOT / path).read_text(encoding="utf-8") if text is None else text
    found = python_symbols(text) if path.endswith(".py") else text_symbols(text, path)
    return [s for s in found if s[0] != "Props"]


# ---- the hand-written map
def refresh(text: str) -> tuple[str, list[str]]:
    """New text of MAP.md and the problems that a person or agent must solve."""
    head, _, rest = text.partition("<!-- files -->\n")
    order, purpose, described, current = [], {}, {}, None
    sections: dict[str, str] = {}
    section = ""
    for line in rest.splitlines():
        if line.startswith("## "):
            section = line
        elif m := FILE_LINE.match(line):
            current = m[1]
            order.append(current)
            sections[current] = section
        elif current and (m := SYMBOL_LINE.match(line)):
            described[current, m[1]] = m[2]
        elif current and line.strip():
            purpose[current] = line.strip()
    problems = []
    present = [f for f in files() if MAPPED.match(f) and not NOT_MAPPED.search(f)]
    for f in order:
        if f not in present:
            problems.append(f"{f}: the file is gone")
    for f in present:
        if f not in order:
            order.append(f)
            sections[f] = "## New files"
            problems.append(f"{f}: new file, describe it and move it to a section")
    out, last = [], None
    for f in (f for f in order if f in present):
        if sections[f] != last:
            last = sections[f]
            out += [last, ""]
        out += [f"### `{f}`", "", purpose.get(f, TODO), ""]
        found = symbols(f)
        for name, line, address, _ in found:
            description = described.get((f, name), TODO)
            if description == TODO:
                problems.append(f"{f}: {name} has no description")
            out.append(f"- L{line} `{name}`{f' **{address}**' if address else ''} — {description}")
        gone = {n for p, n in described if p == f} - {s[0] for s in found}
        problems += [f"{f}: {n} is gone" for n in sorted(gone)]
        out += [""] if found else []
    names = {f: {s[0] for s in symbols(f)} for f in present}
    for short, name in REFERENCE.findall(head):
        match = [f for f in present if f == short or f.endswith("/" + short)]
        if len(match) != 1 or name not in names[match[0]]:
            problems.append(f"guide part: `{short}:{name}` does not exist" + (" or is not unique" if len(match) > 1 else ""))
    return head + "<!-- files -->\n" + "\n".join(out).rstrip() + "\n", problems


def to_review() -> list[str]:
    """Functions whose code changed after MAP.md was committed the last time."""
    commit = git("log", "-1", "--format=%H", "--", "MAP.md").strip()
    if not commit:
        return []
    out = []
    for f in git("diff", "--name-only", commit, "--").splitlines():
        if MAPPED.match(f) and not NOT_MAPPED.search(f) and (ROOT / f).is_file():
            old = {s[0]: s[3] for s in symbols(f, git("show", f"{commit}:{f}"))}
            out += [f"{f}: {name}" for name, _, _, body in symbols(f) if name in old and old[name] != body and "class" not in body[:6]]
    return out


# ---- tests and evaluation scripts: made from names and docstrings only
def generated() -> str:
    out = ["# Map of tests and evaluation scripts", "", "Made by `scripts/code_map.py`. Do not edit. The text comes from names and docstrings, so check the code "
           "before you rely on it. The application and the pipeline are in [MAP.md](../MAP.md).", ""]
    group = None
    for f in sorted(f for f in files() if GENERATED.match(f)):
        if f.split("/")[0] != group:
            group = f.split("/")[0]
            out += [f"## {group}", ""]
        text = (ROOT / f).read_text(encoding="utf-8")
        if f.endswith(".ts"):
            entries = [f"L{text[:m.start()].count(chr(10)) + 1} {m[2]}" for m in re.finditer(r"^\s*(test|it)\(\"([^\"]+)\"", text, re.M)]
            out += [f"### `{f}`", "", "; ".join(entries), ""]
            continue
        tree = ast.parse(text)
        first = lambda node: " ".join((ast.get_docstring(node) or "").split("\n\n")[0].split())  # noqa: E731
        entries = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                about = first(node)
                entries.append(f"L{node.lineno} `{node.name}`" + (f" ({about.rstrip('.')})" if about else ""))
        out += [f"### `{f}`", ""] + ([first(tree), ""] if first(tree) else []) + (["; ".join(entries), ""] if entries else [])
    return "\n".join(out).rstrip() + "\n"


def main() -> int:
    args = sys.argv[1:]
    if args[:1] == ["--find"] and len(args) == 2:
        for path in (MAP, MORE):
            current = ""
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.startswith("### "):
                    current = line[4:].strip("`")
                elif args[1].lower() in line.lower():
                    print(f"{current or path.name}: {line}")
        return 0
    old = MAP.read_text(encoding="utf-8")
    new, problems = refresh(old)
    more = generated()
    if "--check" not in args:
        MAP.write_text(new, encoding="utf-8")
        MORE.write_text(more, encoding="utf-8")
    elif new != old or not MORE.exists() or MORE.read_text(encoding="utf-8") != more:
        problems.append("out of date: run python scripts/code_map.py")
    for name in to_review():
        print(f"review the description, the code changed: {name}")
    for p in problems:
        print(f"PROBLEM {p}")
    if not problems:
        print("The map matches the code.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
