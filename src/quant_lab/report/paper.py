"""The academic report: a pure function of a result and an optional narrative.

``render_report(result, narrative=None) -> str`` and ``write_report(result, narrative, out_dir) -> Path``
(``out_dir/report.md``). The report holds, in this order:

1. a generated comment line and a blank line, then the **plain-language box** (line 3 of the file),
   rendered from ``Result.plain`` (question, answer, how confident, what it does not show): never typed;
2. the **title** (the study's label) with the run's label as a badge, and the run line;
3. the narrative's ``Plain summary`` when given;
4. ``## Abstract``, ``## Data``, ``## Method`` (each measure's algebra, stated and measured stability,
   the graph rule, graph diagnostics over the items, the tests, the decision rule, the inference legs),
   ``## Results`` (the tests with their statistic labels, the family decisions, the encoder split),
   ``## Robustness`` (null, Freedman–Lane, placebo, column cost, the dry run), ``## Limitations``
   (generated from the warnings, the analytic-p flags, power, the encoder split and the label),
   ``## Disclosure`` (encoder, researcher look-ahead, later knowledge, licences, the gate's record and
   its limits sentence for confirmatory labels, "Not investment advice"), ``## Reproducibility``
   (commit, snapshot, hashes, seeds, environment, command) and ``## References``.

A post-cutoff estimate below the inference minimum is never printed in a table with a p column: its
table cells read ``not tested`` and the value appears in prose only.

**Narrative.** Optional Markdown whose level-two headings name report sections: ``Plain summary``,
``Abstract``, ``Data``, ``Method``, ``Results``, ``Robustness``, ``Limitations`` (case-insensitive; text
before the first heading belongs to the abstract). Each section's text is placed before the generated
content of that section. Every number comes from a placeholder: ``{{ tests.<id>.<field> }}``,
``{{ plain.answer }}``, ``{{ study.question }}``, ``{{ design.n_rows }}``, ``{{ families.<name> }}``,
``{{ snapshot.snapshot_id }}``, ``{{ result.<any field> }}``, with the filters ``num`` (four significant
digits) and ``pct`` (a share as a percentage); nothing else is allowed in a placeholder (see
``quant_lab.report.lint``). Placeholders are filled by a small parser, not a template engine: a path
follows mapping keys and integer list indices of the dumped result only. Refusals: ``[narrative_lint]``
(the lint finds a hand-typed number, a construct outside the placeholder grammar, or jargon in the plain
summary), ``[bad_narrative]`` (an unknown or repeated section) and ``[bad_placeholder]`` (a missing
field, ``num``/``pct`` on a non-number, or a bare placeholder naming a mapping or a list).
"""

from __future__ import annotations

import re
from importlib.resources import files
from pathlib import Path
from typing import Any

import jinja2

from quant_lab.errors import QuantLabError
from quant_lab.report.lint import PLACEHOLDER, PLAIN_HEADING, lint_markdown
from quant_lab.report.tables import LRV_LABELS, METHOD_REFERENCES, num, pct, summary_rows, table
from quant_lab.stats._common import OVERSIZED_BELOW_PERIODS
from quant_lab.study.gate import LIMITS
from quant_lab.study.result import Result, TestRecord
from quant_lab.study.validate import CONFIRMATORY_LABELS

__all__ = ["NARRATIVE_SECTIONS", "REPORT_FILE", "render_report", "write_report"]

REPORT_FILE = "report.md"
NARRATIVE_SECTIONS = (PLAIN_HEADING, "Abstract", "Data", "Method", "Results", "Robustness", "Limitations")
NOT_ADVICE = "**Not investment advice.** These are research findings on historical data."
_CODE_PREFIX = re.compile(r"^\[[A-Za-z0-9_\-]+\]\s*")
WARNING_LEADS = {
    "power_not_computed": "No power was computed at a declared effect, so a negative result cannot be told "
    "from a test too weak to see the effect.",
    "low_power": "Power at the declared effect is below the floor.",
    "column_cost": "Rows dropped for columns a test does not use cost that test data (shared rows).",
    "lookahead_untested": "The dry run could not test a measure for look-ahead at any instant, so it was "
    "suspect.",
    "python_warning": "A library warned during the run.",
    "graph_degenerate": "Some graphs had fewer than three connected nodes; their measures are missing.",
    "selector_completed": "A reference selector returned fewer picks than asked and was completed.",
    "observation_before_event": "Some series observations precede their event on the same session.",
    "encoder_unresolved": "An encoder-based measure names no vector source: its encoder cannot be dated.",
    "dryrun_other_snapshot": "The dry run read other data than the run: its checks were made on another "
    "snapshot.",
    "series_ended": "Rows whose entity's own series ends inside a window: dropped rows mean survivorship (only "
    "entities that survived the window are kept); rows held as cash use the last observed price as the exit.",
    "item_not_known": "Rows whose document was published after the row's instant were left out: their text "
    "could not have been read when the row was decided.",
}


# --- narrative -------------------------------------------------------------------------------------


def _split_narrative(text: str) -> dict[str, str]:
    canonical = {s.lower(): s for s in NARRATIVE_SECTIONS}
    out: dict[str, list[str]] = {}
    current = "Abstract"
    for line in text.splitlines():
        if line.startswith("## "):
            name = line[3:].strip()
            if name.lower() not in canonical:
                raise QuantLabError(
                    "bad_narrative",
                    f"unknown narrative section {name!r}; use one of {list(NARRATIVE_SECTIONS)}",
                )
            current = canonical[name.lower()]
            if current in out and any(x.strip() for x in out[current]):
                raise QuantLabError("bad_narrative", f"narrative section {current!r} appears twice")
            out[current] = []
            continue
        if line.startswith("# "):
            raise QuantLabError(
                "bad_narrative", "the narrative has no title: the report's title is generated"
            )
        out.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in out.items() if "\n".join(v).strip()}


def _context(result: Result) -> dict[str, Any]:
    d = result.model_dump(mode="json", by_alias=True)
    return {
        "result": d,
        "tests": {t["test_id"]: t for t in d["tests"]},
        "families": d["families"],
        "plain": d["plain"],
        "study": d["study"],
        "design": d["design"],
        "snapshot": d["snapshot"],
        "label": d["label"],
    }


def _resolve(ctx: dict[str, Any], path: str) -> Any:
    """Follow a dotted path through mappings (keys) and lists (integer indices) only."""
    value: Any = ctx
    for seg in path.split("."):
        if isinstance(value, dict) and seg in value:
            value = value[seg]
        elif isinstance(value, list) and seg.isdigit() and int(seg) < len(value):
            value = value[int(seg)]
        else:
            raise QuantLabError("bad_placeholder", f"{{{{ {path} }}}}: no field {seg!r} in the result")
    return value


def _fill(ctx: dict[str, Any], match: re.Match) -> str:
    path, flt = match.group("path"), match.group("filter")
    value = _resolve(ctx, path)
    if flt is not None:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise QuantLabError(
                "bad_placeholder",
                f"{{{{ {path} | {flt} }}}}: {flt} needs a number, got {type(value).__name__}",
            )
        try:
            return (num if flt == "num" else pct)(value)
        except Exception as e:  # noqa: BLE001 - a formatter failing on a value: never a raw error
            raise QuantLabError(
                "bad_placeholder", f"{{{{ {path} | {flt} }}}}: {type(e).__name__}: {e}"
            ) from None
    if value is None:
        return "n/a"
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        raise QuantLabError(
            "bad_placeholder",
            f"{{{{ {path} }}}}: a placeholder names a single value, not a {type(value).__name__}",
        )
    return str(value)


def _render_narrative(result: Result, text: str) -> dict[str, str]:
    issues = lint_markdown(text)
    if issues:
        raise QuantLabError("narrative_lint", "; ".join(issues))
    sections = _split_narrative(text)
    ctx = _context(result)
    return {name: PLACEHOLDER.sub(lambda m: _fill(ctx, m), body) for name, body in sections.items()}


# --- sections --------------------------------------------------------------------------------------


def _code(x: Any) -> str:
    return f"`{x}`"


def _primary(result: Result) -> list[TestRecord]:
    primary = [t for t in result.tests if t.primary]
    if primary:
        return primary
    in_family = {v.test_id for fam in result.families.values() for v in fam}
    return [t for t in result.tests if t.test_id in in_family] or list(result.tests)


def _rule_text(result: Result) -> dict[str, Any]:
    rule = result.study.get("decision_rule")
    return rule if isinstance(rule, dict) else {}


def _abstract(result: Result) -> str:
    s, design = result.study, result.design
    primary = _primary(result)
    supported = [t for t in primary if t.verdict is not None and t.verdict.supported]
    sample = design.get("sample", {})
    question = result.plain.question
    return (
        f"This {result.label} run of the {s.get('design')} study {_code(s.get('id'))} asks: {question} "
        f"It estimates {len(result.tests)} test(s), {len(primary)} of them primary, on {design.get('n_rows')} "
        f"analysed rows ({sample.get('n_events_in_sample', 'n/a')} events in the sample) as known at "
        f"{s.get('as_of')}. {len(supported)} of {len(primary)} primary test(s) pass the decision rule; the "
        f'plain answer is "{result.plain.answer}".'
    )


def _inline(v: Any, depth: int = 0) -> str | None:
    """A short one-line form of a design setting, or None when it is too large to print."""
    if v is None:
        return "none"
    if isinstance(v, str | int | float | bool):
        return num(v)
    if depth > 1 or len(v) > 6:
        return None
    if isinstance(v, list):
        parts = [_inline(x, depth + 1) for x in v]
        return None if None in parts else "[" + ", ".join(parts) + "]"  # type: ignore[arg-type]
    if isinstance(v, dict):
        parts = [f"{k}: {_inline(x, depth + 1)}" for k, x in v.items()]
        return None if any(p.endswith(": None") for p in parts) else "; ".join(parts) or "none"
    return None


def _scalar_meta(meta: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for k, v in sorted(meta.items()):
        text = _inline(v)
        if text is None:
            text = f"{len(v)} entries" if hasattr(v, "__len__") else str(v)
        rows.append([k, text if text else "none"])
    return rows


def _data(result: Result) -> str:
    s, design, snap = result.study, result.design, result.snapshot
    parts = [
        (
            f"Every read goes through one point-in-time view at {s.get('as_of')}: a document, an observation "
            "or an event enters only once it was known."
        ),
        "**Sources and licences.**\n\n" + table(["Source", "Licence"], sorted(result.licences.items())),
        f"**Data snapshot** {_code(snap.get('snapshot_id'))}.\n\n"
        + table(
            ["Input", "Rows", "Latest known at", "sha256"],
            [
                [i["name"], i["rows"], i["max_known_at"] or "n/a", i["sha256"][:12]]
                for i in snap.get("inputs", [])
            ],
        ),
    ]
    sample = design.get("sample")
    if sample:
        rule = sample.get("rule", {})
        ents = rule.get("entities")
        parts.append(
            f"**Sample.** Rule: start {rule.get('start') or 'open'}, end {rule.get('end') or 'open'}, entities "
            f"{'all' if ents is None else ', '.join(ents)}. {sample.get('n_events_read')} events read, "
            f"{sample.get('n_events_in_sample')} in the sample (first {sample.get('first_event')}, last "
            f"{sample.get('last_event')}; years {', '.join(str(y) for y in sample.get('years', []))})."
        )
    dropped = design.get("dropped", {})
    parts.append(
        f"**Rows.** {design.get('n_rows')} rows analysed. Rows dropped, by reason (never filled):\n\n"
        + table(["Reason", "Rows"], sorted(dropped.items()))
    )
    if "n_members" in design:
        m = design["n_members"]
        parts.append(
            f"**Universe.** Point-in-time members per row: min {m['min']}, median {num(m['median'])}, "
            f"max {m['max']}."
        )
    meta = design.get("meta", {})
    if meta:
        parts.append("**Design.**\n\n" + table(["Setting", "Value"], _scalar_meta(meta)))
    if result.encoders:
        parts.append(
            "**Encoders.**\n\n"
            + table(
                ["Source", "Model", "Revision", "Effective cutoff", "Basis", "Card hash"],
                [
                    [
                        e["source"],
                        e["card"]["model_id"],
                        e["card"]["revision"],
                        e["effective_cutoff"],
                        e["cutoff_basis"],
                        e["card_hash"][:12],
                    ]
                    for e in result.encoders
                ],
            )
        )
    else:
        parts.append("**Encoders.** None: every measure is encoder-free.")
    return "\n\n".join(parts)


def _measure_block(col: str, m: dict[str, Any]) -> str:
    kind = m.get("family", "")
    if m.get("encoder_based"):
        kind += ", encoder-based"
    ms = m.get("measured_stability")
    measured = f"{num(ms['value'])} (measured: {ms['source']})" if ms else "not measured"
    params = ", ".join(f"`{k}={v}`" for k, v in sorted((m.get("params") or {}).items())) or "none"
    lines = [
        f"### {_code(col)}: {_code(m.get('measure'))} ({kind})",
        "",
        f"- Algebra: {m.get('algebra')}",
        f"- Stated stability: {m.get('stability')}",
        f"- Measured stability: {measured}",
        f"- Parameters: {params}",
    ]
    if m.get("requires_baseline"):
        lines.append(f"- Requires the baseline {_code(m['requires_baseline'])} among a test's controls")
    return "\n".join(lines)


def _graph_summaries(result: Result) -> str:
    blocks = []
    for col in sorted(result.graph_summaries):
        g = result.graph_summaries[col]
        items = g.get("items") or {}
        rows = summary_rows(items)
        hashes = ", ".join(_code(h) for h in g.get("rule_hashes", [])) or "none"
        head = (
            f"Measure column {_code(col)}: {g.get('n_items', len(items))} items; graph rule hashes {hashes}."
        )
        if rows:
            head += "\n\n" + table(["Diagnostic", "Items", "First", "Median", "Last", "Min", "Max"], rows)
        blocks.append(head)
    if not blocks:
        return "No measure recorded graph diagnostics."
    return (
        "Diagnostics recorded per item (in item order, which follows time for dated ids), summarised:\n\n"
        + "\n\n".join(blocks)
    )


def _legs(result: Result) -> list[str]:
    """The inference legs that ran in this result, described once each."""
    out = []
    if any(t.null_draws for t in result.tests):
        out.append(
            "*Random-text null*: the whole measure pipeline is rerun with every vector replaced by an "
            "independent random unit vector and every chunk's tokens by draws from the unigram pool of the "
            "documents visible at the view's date (keyed by chunk, text lengths kept); the empirical one-sided "
            "p is (1 + count) / (1 + draws), with its Monte Carlo standard error."
        )
    if any(t.freedman_lane and t.freedman_lane.get("n_draws") for t in result.tests):
        out.append(
            "*Freedman–Lane*: residuals of the reduced model are permuted (across events, or within periods "
            "for panels), on ranks for rank-based methods."
        )
    if any(t.placebo for t in result.tests):
        out.append(
            "*Date-shift placebo*: the target is recomputed on shifted sessions, excluding shifted days next "
            "to another event of the same type; two-sided p."
        )
    if any(t.encoder_split for t in result.tests):
        out.append(
            "*Encoder split*: every encoder-based test is re-estimated before and after its encoder's cutoff."
        )
    return out


def _ordering(result: Result) -> str:
    """What the gate proved about the order of the dry run, the registration and the data, or that no
    gate ran."""
    g, dr = result.prereg or {}, result.dryrun_ref or {}
    if not (g.get("commit_sha") and dr.get("commit_sha")):
        return "No gate checked the order of this dry run against a registration."
    return (
        f"The gate checked in git that the dry run's commit {_code(str(dr['commit_sha'])[:12])} "
        f"({dr.get('commit_time')}) is no later than the registration commit "
        f"{_code(str(g['commit_sha'])[:12])} ({g.get('commit_time')}), which is before the data snapshot "
        f"({g.get('snapshot_created_at')}), and that the three files are unchanged since."
    )


def _method(result: Result) -> str:
    parts = [
        (
            "**Measures.** Each measure states the algebraic object it computes and how it moves when its "
            "inputs move; a measured stability, when declared, says where it was measured."
        )
    ]
    parts += [_measure_block(col, m) for col, m in result.measures.items()]
    if result.graph:
        rule = result.graph["rule"]
        desc = ", ".join(f"`{k}={v}`" for k, v in sorted(rule.items()) if not isinstance(v, dict))
        parts.append(f"**Graph rule** {_code(result.graph['rule_hash'])}: {desc}.")
    else:
        parts.append("**Graph rule.** None declared.")
    parts.append("**Graph diagnostics over time.** " + _graph_summaries(result))
    parts.append(
        "**Tests.**\n\n"
        + table(
            [
                "Test",
                "Measure",
                "Target",
                "Controls",
                "Method",
                "Long-run variance",
                "Statistic",
                "Direction",
                "Primary",
            ],
            [
                [
                    t.test_id,
                    t.measure,
                    t.target,
                    ", ".join(t.controls) or "none",
                    t.method,
                    _lrv_label(t),
                    t.estimate_statistic,
                    t.direction,
                    t.primary,
                ]
                for t in result.tests
            ],
        )
    )
    if any(_lrv(t) == "ewc" for t in result.tests):
        parts.append(
            "**Long-run variance.** EWC (Lazarus, Lewis, Stock and Watson 2018; Müller 2004): the average of "
            "ν = ⌊0.4·T^(2/3)⌋ squared projections of the scores on Type II cosines, with Student's t(ν) "
            "critical values (fixed-b exact). It keeps the size of the t of a mean (Fama–MacBeth slopes, sort "
            "spreads) near its nominal level from about a dozen periods on; an OLS slope on fewer than 60 events "
            "stays oversized and is flagged (see docs/INFERENCE.md)."
        )
    families = ", ".join(
        f"{_code(f)} ({', '.join(v.test_id for v in vs)})" for f, vs in result.families.items()
    )
    rule = _rule_text(result)
    if rule:
        legs = (
            f"its analytic p is below {num(rule['analytic_alpha'])}, its random-text null p is below "
            f"{num(rule['null_alpha'])}, and it survives Benjamini–Hochberg at q {num(rule['bh_q'])} applied "
            "to the larger of its two p-values within each family"
        )
    else:
        legs = (
            "its analytic p and its random-text null p are both below their alphas and it survives "
            "Benjamini–Hochberg applied to the larger of the two within each family (this result does "
            "not record the alphas)"
        )
    parts.append(
        f"**Decision rule.** A test is supported when {legs}. Families: {families or 'none declared'}. A test "
        "outside every family is reported, not decided."
    )
    legs = _legs(result)
    if legs:
        parts.append("**Inference legs.** " + " ".join(legs))
    return "\n\n".join(parts)


def _oversized_cause(t: TestRecord) -> str:
    if (t.lrv or "nw_legacy") == "nw_legacy":
        return "a phase 1 Newey–West t"
    return "an OLS slope's HAC t (even with EWC or fixed-b Newey–West)"


def _p_max_text(result: Result, v) -> Any:
    """The decision table's larger p, marked "≤" when it is a clipped analytic p (fixed-b table bound)."""
    t = next((x for x in result.tests if x.test_id == v.test_id), None)
    if t is not None and t.p_bound and v.p_max is not None and v.p_max == t.p_analytic:
        return f"≤ {num(v.p_max)}"
    return v.p_max


def _lrv(t: TestRecord) -> str | None:
    """The test's long-run variance; results written before the long-run variance was recorded carry none and used Newey–West."""
    if t.method not in ("ols_hac", "fama_macbeth", "quantile_sorts"):
        return None
    return t.lrv or "nw_legacy"


def _lrv_label(t: TestRecord) -> str:
    lrv = _lrv(t)
    if lrv is None:
        return "none"
    nu = t.analytic.get("nu") if isinstance(t.analytic, dict) else None
    return LRV_LABELS[lrv].format(nu=nu if nu is not None else "n/a", lags=t.lags_used)


def _split_rows(t: TestRecord) -> tuple[list[list[Any]], str | None]:
    s = t.encoder_split
    assert s is not None
    rows, note = [], None
    for name, side in (("before", s.pre), ("after", s.post)):
        if side.inference:
            rows.append([name, side.n, side.n_rows, side.estimate, side.p, side.power])
        else:
            rows.append([name, side.n, side.n_rows, "not tested", "not tested", side.power])
            note = (
                f"After the cutoff, test {_code(t.test_id)} has {side.n} {s.unit} ({side.n_rows} rows), fewer "
                f"than the {s.min_post} needed for inference: its estimate, {num(side.estimate)}, is reported "
                "for information and not tested."
            )
    return rows, note


def _supported(t: TestRecord) -> Any:
    """The Supported cell: the decision, and each family's verdict when the test is in several."""
    if t.verdict is None:
        return "n/a"
    if len(t.verdicts) < 2:
        return t.verdict.supported
    return f"{t.verdict.supported} (" + "; ".join(f"{v.family}: {v.supported}" for v in t.verdicts) + ")"


def _results(result: Result) -> str:
    parts = [
        table(
            [
                "Test",
                "Statistic",
                "n",
                "Estimate",
                "Analytic p",
                "Null p",
                "Draws",
                "Null MC SE",
                "FL p",
                "FL statistic",
                "Placebo p",
                "Power",
                "Supported",
            ],
            [
                [
                    t.test_id,
                    t.estimate_statistic,
                    t.n,
                    t.estimate,
                    f"≤ {num(t.p_analytic)}" if t.p_bound else t.p_analytic,
                    t.p_null,
                    t.null_draws,
                    t.null_mc_se,
                    t.p_fl,
                    t.p_fl_statistic or "n/a",
                    t.p_placebo,
                    t.power,
                    _supported(t),
                ]
                for t in result.tests
            ],
        ),
        (
            "`n` counts events (event designs) or kept periods (panels). FL: Freedman–Lane; its statistic can "
            "differ from the estimate's (for quantile sorts it is the rank coefficient, not the spread)."
        ),
    ]
    if any(len(t.verdicts) > 1 for t in result.tests):
        parts[-1] += (
            " A test in several families is supported only if every family supports it; its cell "
            "lists each family's verdict."
        )
    if result.families:
        parts.append(
            "**Family decisions.**\n\n"
            + table(
                ["Family", "Test", "Supported", "Larger p", "BH", "Reason"],
                [
                    [v.family, v.test_id, v.supported, _p_max_text(result, v), v.bh, v.reason or "none"]
                    for vs in result.families.values()
                    for v in vs
                ],
            )
        )
    split = [t for t in result.tests if t.encoder_split is not None]
    for t in split:
        s = t.encoder_split
        rows, note = _split_rows(t)
        block = (
            f"**Encoder split of {_code(t.test_id)}** (encoder {s.encoder}, cutoff {s.cutoff}, "
            f"{pct(s.share_pre)} of rows on or before it):\n\n"
            + table(["Side", s.unit.capitalize(), "Rows", "Estimate", "p", "Power"], rows)
        )
        if note:
            block += "\n\n" + note
        parts.append(block)
    return "\n\n".join(parts)


def _robustness(result: Result) -> str:
    items = []
    for t in result.tests:
        bits = []
        nl = t.null or {}
        if nl.get("n_draws"):
            bits.append(
                f"random-text null over {nl['n_draws']} draws ({nl.get('n_nan', 0)} missing), one-sided p "
                f"{num(t.p_null)} (Monte Carlo SE {num(t.null_mc_se)}), seed {nl.get('seed')}"
            )
        else:
            bits.append(f"no random-text null ({nl.get('reason', 'not run')})")
        fl = t.freedman_lane or {}
        if fl.get("n_draws"):
            bits.append(
                f"Freedman–Lane over {fl['n_draws']} permutations on {fl.get('scale')}, p {num(t.p_fl)} "
                f"for the {t.p_fl_statistic}"
            )
        elif fl:
            bits.append(f"no Freedman–Lane ({fl.get('reason')})")
        pl = t.placebo
        if pl:
            shifts = pl.get("shifts") or []
            bits.append(
                f"date-shift placebo over {len(shifts)} shifts up to ±{pl.get('max_shift')} sessions "
                f"(excluding days within {pl.get('exclusion_within')} of a same-type event), two-sided "
                f"p {num(t.p_placebo)}"
            )
        if t.column_cost:
            bits.append(
                "rows removed by columns it does not use: "
                + ", ".join(f"{c} {n}" for c, n in t.column_cost.items())
            )
        items.append(f"- {_code(t.test_id)}: " + "; ".join(bits) + ".")
    parts = ["\n".join(items)]
    dr = result.dryrun_ref
    if dr:
        crit = dr.get("criteria") or {}
        parts.append(
            f"**Dry run** {_code(dr.get('path'))} (sha256 {_code(str(dr.get('sha256'))[:12])}): verdict "
            f"{dr.get('verdict')}, made on analysis {_code(str(dr.get('analysis_hash'))[:12])} with seed "
            f"{dr.get('seed')} and criteria "
            + ", ".join(f"{k} {num(v)}" for k, v in sorted(crit.items()))
            + ". The whole study ran on random text with the real market data. "
            + _ordering(result)
        )
    else:
        parts.append("**Dry run.** None is attached to this result.")
    if result.selector_completions:
        parts.append(f"**Reference selectors.** {len(result.selector_completions)} completion record(s).")
    return "\n\n".join(parts)


def _limitations(result: Result) -> str:
    items = []
    if result.label not in CONFIRMATORY_LABELS:
        items.append(
            f"This is a{'n' if result.label[0] in 'aeiou' else ''} {result.label} run, not "
            "pre-registered: it cannot confirm the hypothesis."
        )
    for t in result.tests:
        if t.analytic_p_oversized:
            unit = "events" if t.method == "ols_hac" else "periods"
            items.append(
                f"`analytic_p_oversized`: the analytic p of test {_code(t.test_id)} rests on {t.n} {unit}, fewer "
                f"than {OVERSIZED_BELOW_PERIODS}; {_oversized_cause(t)} over so few {unit} rejects too often (see the "
                "size table in docs/INFERENCE.md), so the decision also requires the random-text null."
            )
    for t in _primary(result):
        if t.power is None:
            items.append(f"Power of primary test {_code(t.test_id)} at its declared effect: not computed.")
        else:
            items.append(f"Power of primary test {_code(t.test_id)} at its declared effect: {num(t.power)}.")
    for t in result.tests:
        s = t.encoder_split
        if s is None:
            continue
        if s.share_pre:
            items.append(
                f"Encoder look-ahead: {pct(s.share_pre)} of the rows of test {_code(t.test_id)} are on or "
                f"before the cutoff of {s.encoder} ({s.cutoff}); the encoder may have read about them."
            )
        if not s.post.inference:
            items.append(
                f"Test {_code(t.test_id)} has too few {s.unit} after the encoder's cutoff for inference "
                f"({s.post.n}, fewer than {s.min_post})."
            )
    for w in result.warnings:
        lead = WARNING_LEADS.get(w.code, "")
        if w.origin == "validator":
            lead = f"The validator found a problem (recorded, not enforced, in a {result.label} run)."
        msg = _CODE_PREFIX.sub("", w.message)
        times = f" ({w.count} times)" if w.count > 1 else ""
        items.append(f"`{w.code}`: {lead + ' Message: ' if lead else ''}{msg}{times}")
    if result.ex_post_metadata:
        items.append("Read with later knowledge: " + "; ".join(result.ex_post_metadata) + ".")
    return "\n".join(f"- {i}" for i in items) if items else "None recorded."


def _disclosure(result: Result) -> str:
    parts = [f"**Encoder.** {result.disclosure}"]
    anchors = {c: [d for d in ds if d] for c, ds in result.anchors_authored_at.items()}
    if any(anchors.values()):
        parts.append(
            "**Researcher look-ahead.** Hand-written anchors, authored at: "
            + "; ".join(f"{_code(c)} {', '.join(ds)}" for c, ds in anchors.items() if ds)
            + "."
        )
    else:
        parts.append("**Researcher look-ahead.** No measure uses hand-written anchors.")
    if result.ex_post_metadata:
        parts.append(
            "**Later knowledge.** Read with later knowledge on purpose: "
            + "; ".join(result.ex_post_metadata)
            + "."
        )
    else:
        parts.append("**Later knowledge.** No input was read with later knowledge.")
    parts.append("**Licences.** " + "; ".join(f"{k}: {v}" for k, v in sorted(result.licences.items())) + ".")
    if result.label in CONFIRMATORY_LABELS:
        g = result.prereg
        if g:
            where = g.get("remote_branch") or "not pushed"
            parts.append(
                f"**Registration.** Pre-registration {_code(g.get('prereg_path'))} (hash "
                f"{_code(str(g.get('prereg_hash'))[:12])}) registered in commit {_code(str(g.get('commit_sha'))[:12])} "
                f"at {g.get('commit_time')} ({where}), before the data snapshot of {g.get('snapshot_created_at')}; "
                f"dry run committed in {_code(str(g.get('dryrun_commit_sha'))[:12])} at "
                f"{g.get('dryrun_commit_time')}, no later than the registration. "
                f"Limits of the gate: {g.get('limits', LIMITS)}."
            )
        else:
            parts.append(
                f"**Registration.** No gate record is attached to this result. Limits of the gate: {LIMITS}."
            )
    parts.append(NOT_ADVICE)
    return "\n\n".join(parts)


def _command(result: Result) -> str:
    g = result.prereg
    if result.label in CONFIRMATORY_LABELS and g:
        extra = " --allow-unpushed" if result.label == "confirmatory-local" else ""
        return f"quant-lab run {g.get('prereg_path')} --confirmatory --draws {g.get('null_draws')}{extra}"
    draws = max((t.null_draws for t in result.tests), default=0)
    return f"quant-lab run <study file> --draws {draws}"


def _reproducibility(result: Result) -> str:
    g = result.prereg or {}
    env = result.environment
    packages = ", ".join(f"{k} {v}" for k, v in env.get("packages", {}).items())
    seeds = "; ".join(
        f"{k}: null {v.get('null')}, Freedman–Lane {v.get('freedman_lane')}"
        for k, v in result.seeds.get("tests", {}).items()
    )
    lines = [
        f"- Run {_code(result.run_id)}, created {result.created_at}, label {_code(result.label)}.",
        f"- Study analysis hash {_code(result.study.get('analysis_hash'))}.",
    ]
    if g:
        lines.append(
            f"- Pre-registration hash {_code(g.get('prereg_hash'))}; registration commit "
            f"{_code(g.get('commit_sha'))}."
        )
    else:
        lines.append("- No registration commit (not a gated run).")
    lines += [
        f"- Data snapshot {_code(result.snapshot.get('snapshot_id'))}.",
        f"- Root seed {result.seeds.get('root')}; per test: {seeds or 'none'}.",
        f"- Environment: {env.get('implementation')} {env.get('python')}; {packages}.",
        f"- Command: {_code(_command(result))}.",
        "",
        (
            "The same study on the same snapshot with the same seeds gives the same result, except its run id "
            "and creation time."
        ),
    ]
    return "\n".join(lines)


def _references(result: Result) -> str:
    refs: set[str] = set()
    for m in result.measures.values():
        refs.update(m.get("references") or [])
    for t in result.tests:
        refs.update(METHOD_REFERENCES.get(t.method, ()))
        if _lrv(t):
            refs.update(METHOD_REFERENCES[f"lrv_{_lrv(t)}"])
        if t.freedman_lane and t.freedman_lane.get("n_draws"):
            refs.update(METHOD_REFERENCES["freedman_lane"])
        if t.null_draws or t.placebo:
            refs.update(METHOD_REFERENCES["empirical_p"])
        if t.power is not None:
            refs.update(METHOD_REFERENCES["power"])
    if result.families:
        refs.update(METHOD_REFERENCES["benjamini_hochberg"])
    return "\n".join(f"{i}. {r}." for i, r in enumerate(sorted(refs), 1)) if refs else "None."


# --- assembly --------------------------------------------------------------------------------------


def _template() -> jinja2.Template:
    env = jinja2.Environment(
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
        undefined=jinja2.StrictUndefined,
    )
    source = files("quant_lab.report").joinpath("templates", "academic.md.j2").read_text(encoding="utf-8")
    return env.from_string(source)


def render_report(result: Result, narrative: str | None = None) -> str:
    """The report's Markdown; see the module documentation."""
    if not isinstance(result, Result):
        raise QuantLabError("bad_result", f"result must be a Result, got {type(result).__name__}")
    text = _render_narrative(result, narrative) if narrative else {}
    generated = {
        "Abstract": _abstract(result),
        "Data": _data(result),
        "Method": _method(result),
        "Results": _results(result),
        "Robustness": _robustness(result),
        "Limitations": _limitations(result),
        "Disclosure": _disclosure(result),
        "Reproducibility": _reproducibility(result),
        "References": _references(result),
    }
    sections = [
        (name, "\n\n".join(x for x in (text.get(name), body) if x)) for name, body in generated.items()
    ]
    return _template().render(
        run_id=result.run_id,
        plain=result.plain,
        title=result.study.get("label") or result.study.get("id"),
        label=result.label,
        study_id=result.study.get("id"),
        created_at=result.created_at,
        summary=text.get(PLAIN_HEADING),
        sections=sections,
    )


def write_report(result: Result, narrative: Path | None, out_dir: Path) -> Path:
    """Render the report (with ``narrative``, a Markdown file, when given) to ``out_dir/report.md``."""
    text = None
    if narrative is not None:
        try:
            text = Path(narrative).read_text(encoding="utf-8")
        except OSError as e:
            raise QuantLabError(
                "bad_narrative", f"cannot read narrative {Path(narrative).name!r}: {type(e).__name__}"
            ) from None
    md = render_report(result, text)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / REPORT_FILE
    path.write_text(md, encoding="utf-8", newline="\n")
    return path
