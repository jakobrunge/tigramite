#!/usr/bin/env python
"""Audit NumPy-style docstrings against actual function/method signatures.

This is a lightweight, dependency-free static checker (uses only ``ast``) that
flags drift between a function's signature and its documented parameters:

* UNDOCUMENTED -- a parameter that appears in the signature but has no entry in
  the docstring's ``Parameters`` section.
* STALE -- an entry in the ``Parameters`` section that is no longer a parameter
  of the function (e.g. left behind after a rename).

It also lists public functions (>= 2 parameters) that have a docstring but no
``Parameters`` section at all.

Only functions that already have a docstring are checked; undocumented
functions are ignored on purpose so the report stays focused on drift rather
than coverage.

Usage
-----
    python scripts/check_docstring_params.py [ROOT] [--strict]

``ROOT`` defaults to ``tigramite``. With ``--strict`` the script exits with a
non-zero status if any mismatch is found, which is handy for CI; without it the
script only prints a report and always exits 0.

Note: a number of known mismatches are intentional and will still be reported
(e.g. docstrings that use ``Returns:`` with a colon instead of the numpydoc
underline, the ``X, Y [, Z]`` shorthand used by the conditional independence
tests, and non-numpy sections such as ``Throws``/``NIE`` in
``causal_mediation.py``). Treat the report as a guide, not a hard gate.
"""

import argparse
import ast
import os
import re

SECTION_HDRS = {
    "Parameters", "Returns", "Yields", "Raises", "Attributes", "Notes",
    "Examples", "References", "See Also", "Other Parameters", "Warns",
}


def _is_underline(line):
    """Return True if ``line`` is a numpydoc section underline (e.g. ----)."""
    stripped = line.strip()
    return bool(stripped) and set(stripped) <= {"-"}


def documented_params(doc):
    """Return the set of names documented under a numpy-style Parameters
    section or as Sphinx fields ``:param [type] name:`` (used by
    ``tigramite.gldf``)."""
    lines = doc.split("\n")
    names = set(re.findall(r":param\s+(?:[^:]*\s)?(\*{0,2}\w+)\s*:", doc))
    names = {nm.lstrip("*") for nm in names}
    in_params = False
    base_indent = None
    for i, ln in enumerate(lines):
        stripped = ln.strip()
        if stripped == "Parameters" and i + 1 < len(lines) and _is_underline(lines[i + 1]):
            in_params = True
            base_indent = None
            continue
        if in_params:
            # End of section: a new known header followed by an underline.
            if stripped in SECTION_HDRS and i + 1 < len(lines) and _is_underline(lines[i + 1]):
                break
            if not stripped:
                continue
            indent = len(ln) - len(ln.lstrip())
            if base_indent is None:
                base_indent = indent
            # Param entry lines sit at the base indent: "name : type" or "name :".
            if indent == base_indent and (" :" in ln or stripped.endswith(":") or re.match(r"^\s*[\*\w]", ln)):
                left = ln.split(":")[0].strip()
                if left and not left.startswith("-"):
                    for nm in left.split(","):
                        nm = nm.strip().lstrip("*")
                        if re.match(r"^[A-Za-z_]\w*$", nm):
                            names.add(nm)
    return names


def sig_params(node):
    """Return the signature's parameter names, dropping self/cls."""
    a = node.args
    ps = [arg.arg for arg in (a.posonlyargs + a.args + a.kwonlyargs)]
    return [p for p in ps if p not in ("self", "cls")]


def sig_var_params(node):
    """Return the names of ``*args`` / ``**kwargs``; documenting them is
    allowed (numpydoc recommends it) but not required."""
    a = node.args
    return [v.arg for v in (a.vararg, a.kwarg) if v is not None]


def audit(root):
    """Walk ``root`` and return (mismatches, no_param_section) lists."""
    mismatches = []
    no_param_section = []
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            if not f.endswith(".py"):
                continue
            path = os.path.join(dirpath, f)
            try:
                tree = ast.parse(open(path, encoding="utf-8").read())
            except (SyntaxError, UnicodeDecodeError):
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                name = node.name
                if name.startswith("__") and name.endswith("__") and name != "__init__":
                    continue
                params = sig_params(node)
                doc = ast.get_docstring(node)
                if doc is None:
                    continue
                if "Parameters" not in doc and ":param" not in doc:
                    if not name.startswith("_") and len(params) >= 2:
                        no_param_section.append((path, node.lineno, name, params))
                    continue
                documented = documented_params(doc)
                undoc = [p for p in params if p not in documented]
                stale = [d for d in documented
                         if d not in params and d not in sig_var_params(node)]
                if undoc or stale:
                    mismatches.append((path, node.lineno, name, undoc, stale))
    return mismatches, no_param_section


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", nargs="?", default="tigramite",
                        help="package directory to scan (default: tigramite)")
    parser.add_argument("--strict", action="store_true",
                        help="exit non-zero if any mismatch is found")
    args = parser.parse_args()

    mismatches, no_param_section = audit(args.root)

    print("=== MISMATCHES (function has a Parameters section) ===")
    print("%d functions with mismatches\n" % len(mismatches))
    for path, line, name, undoc, stale in sorted(mismatches):
        parts = []
        if undoc:
            parts.append("UNDOCUMENTED: %s" % ", ".join(undoc))
        if stale:
            parts.append("STALE(doc-only): %s" % ", ".join(stale))
        print("%s:%d  %s()  -> %s" % (path, line, name, " | ".join(parts)))

    print("\n=== PUBLIC functions (>=2 params) with a docstring but NO Parameters section ===")
    print("%d such functions" % len(no_param_section))
    for path, line, name, params in sorted(no_param_section):
        print("%s:%d  %s(%s)" % (path, line, name, ", ".join(params)))

    if args.strict and (mismatches or no_param_section):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
