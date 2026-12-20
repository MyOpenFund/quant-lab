"""The measures section of ``docs/METHODS.md``, generated from the registry so the page cannot drift.

``methods_markdown() -> str`` lists every registered measure with its family, whether it is
encoder-based, the baseline it requires, its algebra, its stated stability and its references, exactly as
``MeasureInfo`` states them (and as reports print them). ``update_methods_doc(path)`` rewrites the block between ``<!-- measures:start -->`` and ``<!-- measures:end -->`` in ``PATH``; a test
checks that ``docs/METHODS.md`` holds the current block.
"""

from __future__ import annotations

from pathlib import Path

from quant_lab.measures import list_measures

__all__ = ["END", "START", "methods_markdown", "update_methods_doc"]

START = "<!-- measures:start -->"
END = "<!-- measures:end -->"


def methods_markdown() -> str:
    """One subsection per registered measure, sorted by name."""
    blocks = []
    for m in list_measures():
        i = m.info
        lines = [
            f"### `{i.name}`",
            "",
            f"- Family: {i.family}{', encoder-based' if i.encoder_based else ', encoder-free'}",
            f"- Requires the baseline: {f'`{i.requires_baseline}`' if i.requires_baseline else 'none'}",
            f"- Algebra: {i.algebra}",
            f"- Stability: {i.stability}",
        ]
        params = getattr(m, "PARAMS", None)
        if params:
            lines.append(f"- Parameters: {', '.join(f'`{p}`' for p in sorted(params))}")
        if i.references:
            lines.append("- References:")
            lines += [f"  - {r}" for r in i.references]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def update_methods_doc(path: str | Path) -> None:
    """Replace the block between the markers in ``path`` with ``methods_markdown()``."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    head, _, rest = text.partition(START)
    _, _, tail = rest.partition(END)
    p.write_text(f"{head}{START}\n\n{methods_markdown()}\n\n{END}{tail}", encoding="utf-8", newline="\n")
