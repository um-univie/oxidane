"""Copy the compiled module's docstrings into the type stubs.

Editors and coding agents read docstrings from the ``.pyi`` stubs, while
``help()`` reads them from the compiled module, whose docstrings are the doc
comments in ``src/*.rs``. This keeps the stubs in step:

    python tools/stub_docs.py --write   # after changing a Rust doc comment
    python tools/stub_docs.py --check   # exit 1 if a stub is out of date

Run it with the freshly built package importable.
"""

import argparse
import ast
import inspect
import sys
from pathlib import Path

import oxidane._display
import oxidane._oxidane

STUBS = {
    Path(__file__).resolve().parents[1] / "python/oxidane/_oxidane.pyi": oxidane._oxidane,
    Path(__file__).resolve().parents[1] / "python/oxidane/_display.pyi": oxidane._display,
}


def runtime_doc(module, qualified):
    target = module
    for part in qualified.split("."):
        target = getattr(target, part, None)
        if target is None:
            return None
    if isinstance(target, property):
        target = target.fget
    doc = getattr(target, "__doc__", None)
    return inspect.cleandoc(doc) if doc else None


def block(doc, indent):
    lines = doc.split("\n")
    body = [indent + 'r"""' + lines[0]]
    body += [(indent + line) if line.strip() else "" for line in lines[1:]]
    body.append(indent + '"""')
    return body


def render(path, module):
    source = path.read_text(encoding="utf-8")
    lines = source.split("\n")
    edits = []  # (first line, last line, replacement), 0-based inclusive

    def visit(nodes, owner):
        for node in nodes:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                continue
            name = f"{owner}.{node.name}" if owner else node.name
            if node.name.startswith("_") and node.name != "__init__":
                continue
            doc = runtime_doc(module, name if node.name != "__init__" else owner)
            if isinstance(node, ast.ClassDef):
                visit(node.body, name)
            if not doc:
                continue
            indent = " " * (node.col_offset + 4)
            first = node.body[0]
            has_doc = isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                and isinstance(first.value.value, str)
            if has_doc:
                edits.append((first.lineno - 1, first.end_lineno - 1, block(doc, indent)))
            elif isinstance(node, ast.ClassDef):
                first_line = min([first.lineno] + [d.lineno for d in getattr(first, "decorator_list", [])])
                edits.append((first_line - 1, first_line - 2, block(doc, indent)))
            else:
                # `def f(...) -> T: ...` on one or more lines: move the body.
                last = node.body[0].end_lineno - 1
                text = lines[last]
                assert text.rstrip().endswith("..."), (name, text)
                head = text.rstrip()[: -len("...")].rstrip()
                edits.append((last, last, [head] + block(doc, indent)))

    visit(ast.parse(source).body, "")
    for first, last, replacement in sorted(edits, key=lambda e: -e[0]):
        lines[first : last + 1] = replacement
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stale = []
    for path, module in STUBS.items():
        new = render(path, module)
        if new != path.read_text(encoding="utf-8"):
            stale.append(path.name)
            if args.write:
                path.write_text(new, encoding="utf-8")
    if args.check and stale:
        print("stale docstrings in " + ", ".join(stale) + "; run tools/stub_docs.py --write")
        sys.exit(1)


if __name__ == "__main__":
    main()
