"""The numbers-in-prose lint: a report's prose takes its numbers from the result, never from a keyboard.

``lint_narrative(text, *, plain_section=False) -> list[str]`` returns one message per offence,
``"line <n>: <what> '<text>': <why>"`` (empty: the text passes):

- **hand-typed decimals**: a number with a decimal point (``0.21``, ``.5``, ``-1.25``) outside a
  placeholder. Numbers in a narrative come from ``{{ ... }}`` placeholders filled from the result, so a
  typed decimal is either a copy that can drift from the result or a number the result does not hold.
  Integers (counts, years) are allowed, and so are dotted version numbers with three or more parts
  (``0.2.0``);
- **jargon**, in plain-language sections only (``plain_section=True``): the words of ``JARGON``, matched
  case-insensitively, with any dash, a hyphen or a space between the two names of an eponym
  (``Freedman–Lane``, ``Freedman-Lane``, ``freedman lane``). A plain-language section is read by people
  who are not statisticians; the technical sections may use these words.

- **placeholders that are not names**: a placeholder may only name a result field (names, attributes,
  string-keyed items, filters without arguments: ``{{ tests.t1.estimate | num }}``); a literal number or
  string (``{{ 0.99 }}``, ``{{ '0.42' }}``), arithmetic, a call or a ``{% ... %}`` statement would let a
  typed value through, so it is a finding (the Jinja syntax tree of each placeholder is checked);
- **filters and comments**: only the report's ``num`` and ``pct`` filters (``ALLOWED_FILTERS``) are
  allowed (a built-in such as ``reverse`` or ``filesizeformat`` would rewrite a number); ``{# ... #}``
  comments are refused (they render as nothing and could glue typed digits together);
- **the rendered shape**: the decimal checks also run on the text as it will render, with every
  placeholder's output replaced by a non-digit marker and comments and statements removed, and a digit
  or a point glued to a placeholder (``0.{{ x }}``, ``{{ x }}.{{ y }}``, ``{{ x }}5``) is a finding;
- decimal commas (``0,21``; thousands such as ``1,000`` are allowed) and scientific notation (``1e-3``)
  count as hand-typed decimals.

Skipped before the source-level matching: ``{{ ... }}``, ``{% ... %}`` and ``{# ... #}``, inline code
(```` `...` ````), fenced code blocks and HTML comments.

``lint_markdown(text) -> list[str]`` lints a whole Markdown document: the plain-language parts (under a
``## Plain summary`` heading, up to the next level-two heading, and between ``<!-- plain:start -->`` and
``<!-- plain:end -->``) with ``plain_section=True``, the rest with ``plain_section=False``. Line numbers
are the document's.
"""

from __future__ import annotations

import re

import jinja2
from jinja2 import nodes

__all__ = ["ALLOWED_FILTERS", "JARGON", "PLAIN_HEADING", "lint_markdown", "lint_narrative"]

JARGON: tuple[str, ...] = (
    # required: method names and terms a non-specialist cannot read
    "Freedman–Lane",
    "bitemporal",
    "Newey–West",
    "Benjamini–Hochberg",
    "eigengap",
    # the other eponyms and technical words of the methods
    "Fama–MacBeth",
    "Pesaran–Timmermann",
    "Davis–Kahan",
    "Bonferroni",
    "Spearman",
    "heteroskedasticity",
    "autocorrelation",
    "HAC",
    "Laplacian",
    "eigenvalue",
    "eigenvalues",
    "Betti",
    "TF-IDF",
    "Fisher z",
    "Monte Carlo",
    # statistics vocabulary: say what is small, not its name
    "p-value",
    "analytic p",
)
"""Words a plain-language section must not use (eponyms match with any dash, a hyphen or a space)."""

PLAIN_HEADING = "Plain summary"
_DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2212"
_SEP = rf"[{_DASHES}\s]+"
_JARGON_RX = [
    (word, re.compile(r"(?<![\w])" + _SEP.join(re.escape(p) for p in re.split(rf"[{_DASHES} ]", word)) + r"(?![\w])",
                      re.IGNORECASE))
    for word in JARGON
]
_PLACEHOLDER = re.compile(r"\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}", re.DOTALL)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_CODE = re.compile(r"`[^`\n]*`")
_VERSION = re.compile(r"(?<![\w.])\d+(?:\.\d+){2,}(?![\w.]*\d)")
_DECIMAL = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d+|\.\d+)(?![\w.]*\d)")
_SCIENTIFIC = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:\.\d+)?|\.\d+)[eE][-+]?\d+(?![\w.])")
_COMMA = re.compile(r"(?<![\w,])\d+,\d+(?![\w,])")
_THOUSANDS = re.compile(r"^[1-9]\d{0,2}(?:,\d{3})+$")
_FENCE = re.compile(r"^\s*(```|~~~)")


def _blank(match: re.Match) -> str:
    """Replace a match by spaces, keeping its newlines, so offsets and line numbers stay."""
    return re.sub(r"[^\n]", " ", match.group(0))


def _masked_lines(text: str) -> list[str]:
    text = _PLACEHOLDER.sub(_blank, text)
    text = _COMMENT.sub(_blank, text)
    out, fenced = [], False
    for line in text.split("\n"):
        if _FENCE.match(line):
            fenced = not fenced
            out.append("")
            continue
        out.append("" if fenced else _VERSION.sub(_blank, _CODE.sub(_blank, line)))
    return out


def _lint_lines(lines: list[tuple[int, str]], plain: bool) -> list[str]:
    issues = []
    for n, line in lines:
        for m in _SCIENTIFIC.finditer(line):
            issues.append(
                f"line {n}: hand-typed number {m.group(0).strip()!r} in scientific notation: take numbers from the "
                "result with a placeholder"
            )
        line = _SCIENTIFIC.sub(_blank, line)
        for m in _COMMA.finditer(line):
            if not _THOUSANDS.match(m.group(0)):
                issues.append(
                    f"line {n}: hand-typed decimal {m.group(0)!r} (decimal comma): take numbers from the result "
                    "with a placeholder"
                )
        for m in _DECIMAL.finditer(line):
            issues.append(
                f"line {n}: hand-typed decimal {m.group(0).strip()!r}: take numbers from the result with a "
                "placeholder"
            )
        if plain:
            for word, rx in _JARGON_RX:
                for m in rx.finditer(line):
                    issues.append(
                        f"line {n}: jargon {m.group(0)!r} ({word}) in a plain-language section: say what it "
                        "does in plain words"
                    )
    return issues


_PARSER = jinja2.Environment()
ALLOWED_FILTERS = ("num", "pct")
"""The only filters a narrative placeholder may use (the report's number formatters)."""
MARK = "\ue000"
"""Stands for a placeholder's output in the rendered-shape check (a non-digit, non-point character)."""
_GLUED = re.compile(rf"[\d.,]{MARK}|{MARK}[\d]|{MARK}[.,][\d{MARK}]")


def _shape(text: str) -> str:
    """The narrative as it will render, with each ``{{ }}`` output replaced by ``MARK``, comments and
    statements by nothing (their newlines kept)."""

    def sub(m: re.Match) -> str:
        newlines = "\n" * m.group(0).count("\n")
        return (MARK if m.group(0).startswith("{{") else "") + newlines

    return _PLACEHOLDER.sub(sub, text)


def _shape_issues(text: str, flags: list[bool] | None = None) -> list[str]:
    """Decimal checks on the rendered shape: digits or points glued to a placeholder, or typed across a
    comment, are hand-typed numbers too."""
    shape = _shape(text)
    lines = _masked_lines(shape)
    flags = flags if flags is not None else [False] * len(lines)
    issues = [i for n, line in enumerate(lines, 1) for i in _lint_lines([(n, line.replace(MARK, " "))], False)]
    for n, line in enumerate(lines, 1):
        for m in _GLUED.finditer(line):
            issues.append(
                f"line {n}: digits or a point glued to a placeholder ({m.group(0).replace(MARK, '{{ }}')!r}): "
                "the rendered number would be partly hand-typed"
            )
    return issues


def _merge(*groups: list[str]) -> list[str]:
    out = list(dict.fromkeys(i for g in groups for i in g))
    return sorted(out, key=lambda s: int(s.split(":", 1)[0].split()[1]))


def _expression_ok(node: nodes.Node) -> bool:
    if isinstance(node, nodes.Name):
        return True
    if isinstance(node, nodes.Getattr):
        return _expression_ok(node.node)
    if isinstance(node, nodes.Getitem):
        key = node.arg
        return isinstance(key, nodes.Const) and isinstance(key.value, str) and _expression_ok(node.node)
    if isinstance(node, nodes.Filter):
        plain = not (node.args or node.kwargs or node.dyn_args or node.dyn_kwargs)
        return plain and node.name in ALLOWED_FILTERS and node.node is not None and _expression_ok(node.node)
    return False


def _placeholder_issues(text: str) -> list[str]:
    """Placeholders may only name result fields: names, attributes, string-keyed items and filters without
    arguments. A literal (number or string), arithmetic, a call or a statement is a hand-typed value."""
    issues = []
    for m in _PLACEHOLDER.finditer(text):
        source = m.group(0)
        n = text.count("\n", 0, m.start()) + 1
        why = None
        if source.startswith("{#"):
            why = "a template comment (it renders as nothing and can glue typed digits together)"
        elif source.startswith("{%"):
            why = "a statement"
        else:
            try:
                body = _PARSER.parse(source).body
            except jinja2.TemplateSyntaxError:
                why = "a placeholder that does not parse"
            else:
                exprs = [x for out in body if isinstance(out, nodes.Output) for x in out.nodes
                         if not isinstance(x, nodes.TemplateData)]
                if len(body) != 1 or len(exprs) != 1 or not _expression_ok(exprs[0]):
                    why = f"a literal, an expression or a filter other than {' or '.join(ALLOWED_FILTERS)}"
        if why:
            issues.append(
                f"line {n}: {source!r} is {why}: placeholders only name result fields, such as "
                "{{ tests.<id>.estimate | num }}"
            )
    return issues


def lint_narrative(text: str, *, plain_section: bool = False) -> list[str]:
    """Lint prose; see the module documentation."""
    issues = _placeholder_issues(text) + _lint_lines(list(enumerate(_masked_lines(text), 1)), plain_section)
    return _merge(issues, _shape_issues(text))


def _plain_flags(text: str) -> list[bool]:
    flags, under_heading, marked = [], False, False
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("## "):
            under_heading = stripped[3:].strip().lower() == PLAIN_HEADING.lower()
        if "<!-- plain:start -->" in stripped:
            marked = True
        flags.append(under_heading or marked)
        if "<!-- plain:end -->" in stripped:
            marked = False
    return flags


def lint_markdown(text: str) -> list[str]:
    """Lint a Markdown document, its plain-language parts as plain sections; see the module documentation."""
    lines = _masked_lines(text)
    flags = _plain_flags(text)
    plain = [(n, line) for n, (line, f) in enumerate(zip(lines, flags, strict=True), 1) if f]
    rest = [(n, line) for n, (line, f) in enumerate(zip(lines, flags, strict=True), 1) if not f]
    issues = _placeholder_issues(text) + _lint_lines(plain, True) + _lint_lines(rest, False)
    return _merge(issues, _shape_issues(text))
