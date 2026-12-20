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

- **the placeholder grammar**: a placeholder is exactly ``{{ dotted.path }}``, ``{{ dotted.path | num }}``
  or ``{{ dotted.path | pct }}`` (``PLACEHOLDER``; spaces inside the braces only). Anything else between
  ``{{ }}`` (a literal, an operator, a call, another filter, whitespace-control dashes) and any
  ``{% %}`` or ``{# #}`` is a finding; the report substitutes placeholders with its own small parser,
  not a template engine;
- **adjacency**: after Markdown emphasis and code markers (``*``, ``_``, ``~``, backticks) are removed, a
  placeholder may not touch a digit, a sign, a point or comma that continues a number (sentence punctuation
  followed by a space or the end of the line is fine), a percent sign, an exponent (``e5``) or another
  placeholder (``{{ x }}{{ y }}``; whitespace between two is fine);
- **hiding places**, refused anywhere: HTML comments (except the README's ``<!-- plain:start -->`` and
  ``<!-- plain:end -->`` markers), a backslash before a placeholder, zero-width characters and numeric
  character entities (``&#8203;``);
- decimal commas (``0,21``; thousands such as ``1,000`` are allowed) and scientific notation (``1e-3``)
  count as hand-typed decimals.

Skipped before the decimal and jargon matching: placeholders and other ``{{ }}``, ``{% %}``, ``{# #}``
tags (checked by the grammar above), inline code (```` `...` ````), fenced code blocks and HTML comments.

This lint guards against honest mistakes (a number copied into prose that can drift from the result),
not against a determined forger, who can always edit the rendered report. What the report computes itself
(the plain box, every table, limitation and disclosure) comes from the result only.

``lint_markdown(text) -> list[str]`` lints a whole Markdown document: the plain-language parts (under a
``## Plain summary`` heading, up to the next level-two heading, and between ``<!-- plain:start -->`` and
``<!-- plain:end -->``) with ``plain_section=True``, the rest with ``plain_section=False``. Line numbers
are the document's.
"""

from __future__ import annotations

import re

__all__ = ["ALLOWED_FILTERS", "JARGON", "PLACEHOLDER", "PLAIN_HEADING", "lint_markdown", "lint_narrative"]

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
    (
        word,
        re.compile(
            r"(?<![\w])" + _SEP.join(re.escape(p) for p in re.split(rf"[{_DASHES} ]", word)) + r"(?![\w])",
            re.IGNORECASE,
        ),
    )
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


ALLOWED_FILTERS = ("num", "pct")
"""The only filters a narrative placeholder may use (the report's number formatters)."""
_NAME = r"[A-Za-z_][A-Za-z0-9_\-]*"
PLACEHOLDER = re.compile(
    rf"\{{\{{ *(?P<path>{_NAME}(?:\.(?:{_NAME}|\d+))*) *(?:\| *(?P<filter>num|pct) *)?\}}\}}"
)
"""The narrative placeholder grammar: ``{{ dotted.path }}``, ``{{ dotted.path | num }}`` or
``{{ dotted.path | pct }}``, spaces allowed inside the braces only. A path segment is a mapping key of the
dumped result (a name: a letter or underscore first) or an integer list index (not first)."""
_ANY_TAG = re.compile(r"\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}|\{\{|\}\}|\{%|%\}|\{#|#\}", re.DOTALL)
MARK = "\ue000"
_EMPHASIS = re.compile(r"[*_~`]")
_SIGN = r"[\d.,+\-\u2212%]"
_BEFORE = re.compile(rf"(?:{_SIGN}|\d[eE]|{MARK}){MARK}")
_AFTER = re.compile(rf"{MARK}(?:[\d+\-\u2212%]|[.,](?=[^\s)\]\"'’])|[eE][+\-]?\d|{MARK})")
_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_ENTITY = re.compile(r"&#[xX]?[0-9A-Fa-f]+;")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
PLAIN_MARKERS = ("<!-- plain:start -->", "<!-- plain:end -->")


def _line(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _placeholder_issues(text: str) -> list[str]:
    """The narrative grammar: placeholders, refused constructs and placeholder adjacency."""
    issues = []
    for m in _ANY_TAG.finditer(text):
        if not PLACEHOLDER.fullmatch(m.group(0)):
            issues.append(
                f"line {_line(text, m.start())}: {m.group(0)!r} is not a placeholder: write "
                "{{ dotted.path }} or {{ dotted.path | num }} / {{ dotted.path | pct }} (no literal, operator, "
                "whitespace control, other filter, statement or comment)"
            )
    for rx, what in ((_ZERO_WIDTH, "a zero-width character"), (_ENTITY, "a numeric character entity")):
        for m in rx.finditer(text):
            issues.append(f"line {_line(text, m.start())}: {what} {m.group(0)!r} could hide a typed number")
    for m in _HTML_COMMENT.finditer(text):
        if m.group(0) not in PLAIN_MARKERS:
            issues.append(f"line {_line(text, m.start())}: an HTML comment could hide or glue a typed number")
    for m in PLACEHOLDER.finditer(text):
        if m.start() and text[m.start() - 1] == "\\":
            issues.append(f"line {_line(text, m.start())}: a backslash before a placeholder")
    # adjacency, after Markdown emphasis and code markers are stripped (they render as nothing)
    marked = PLACEHOLDER.sub(lambda m: MARK + "\n" * m.group(0).count("\n"), text)
    lines = _EMPHASIS.sub("", marked).split("\n")
    for n, line in enumerate(lines, 1):
        for rx in (_BEFORE, _AFTER):
            for m in rx.finditer(line):
                issues.append(
                    f"line {n}: a digit, sign, point, comma, percent, exponent or another placeholder touches a "
                    f"placeholder ({m.group(0).replace(MARK, '{{ }}')!r}): the rendered number would be partly "
                    "hand-typed"
                )
    return issues


def _merge(*groups: list[str]) -> list[str]:
    out = list(dict.fromkeys(i for g in groups for i in g))
    return sorted(out, key=lambda s: int(s.split(":", 1)[0].split()[1]))


def lint_narrative(text: str, *, plain_section: bool = False) -> list[str]:
    """Lint prose; see the module documentation."""
    return _merge(
        _placeholder_issues(text), _lint_lines(list(enumerate(_masked_lines(text), 1)), plain_section)
    )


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
    return _merge(_placeholder_issues(text), _lint_lines(plain, True), _lint_lines(rest, False))
