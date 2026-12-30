"""The ``quant-lab`` command.

Exit codes: ``0`` ok; ``1`` an error, a refusal (a gate refusal, a validation problem, a suspect dry run,
a lint finding) or a usage error, with ``quant-lab: [code] message`` on stderr; ``3`` degraded data: the
run finished and wrote its result, but its plain answer is ``not enough data`` (a primary test without
a decision or an estimate, too few events or periods after an encoder's cutoff for inference, power
below the floor at the declared effect, or too many skipped periods). A missing power computation alone
is not degraded data (panel methods have none): the report lists it under limitations. ``backtest run``
exits ``3`` too, after writing the run directory, when the run's decision lists degraded reasons
(``degraded_reasons``: the ``not_enough_data`` reasons, ``[degraded_data]`` on stderr, then ``bankrupt``,
``[bankrupt]``, then ``net_leg_reference_bankrupt``, ``[reference_bankrupt]``, then ``net_leg_exposure_clamped``,
``[exposure_clamped]``, then ``not_recorded``, ``[not_recorded]``: a run recorded in no search ledger, so
``--ledger off`` exits ``3``), and so does ``backtest dryrun`` (its real run's decision) when its verdict is ``clean``;
``--degraded-ok`` on either exits ``0`` and prints those lines as warnings. A ``suspect`` dry run exits ``1``
(``[dryrun_suspect]``) after writing ``dryrun.json``.

A study or pre-registration argument may be a file or a folder (its ``prereg.yaml`` when present, else
its ``study.yaml``); a file is recognised by its ``schema``. Relative paths in the study's source configs
are resolved from the study file's folder. Default locations, next to the study or pre-registration:
``snapshot/`` (``snapshot create``), ``dryrun/dryrun.json`` (``dryrun``), ``runs/exploratory/``,
``runs/confirmatory/`` and ``runs/null/`` (``run``, ``null``). Commit ``study.yaml``, ``prereg.yaml`` and
``dryrun/dryrun.json``, push, then take the snapshot and run ``run prereg.yaml --confirmatory``.

Subcommands (``quant-lab <command> --help`` for the options):

- ``sources check STUDY``: builds every source, lists its refused rows and reads it through the
  point-in-time view at the study's ``as_of``; prints a JSON summary; exit 1 on any problem;
- ``snapshot create STUDY`` / ``snapshot verify STUDY``: writes the data snapshot manifest, or checks the
  sources against it;
- ``embed STUDY --source NAME --card CARD --out DIR``: embeds every chunk of a text source with the
  sentence-transformers model of an encoder card (YAML or JSON) and saves the embedding set (needs the
  ``[embed]`` extra);
- ``dryrun STUDY|PREREG``: the random-text dry run (with a pre-registration, bound to it as the gate
  requires); exit 1 when the verdict is ``suspect``;
- ``run STUDY`` (exploratory) / ``run PREREG --confirmatory`` (gate, then run; ``--allow-unpushed`` for a
  ``confirmatory-local`` run); prints the result path;
- ``null STUDY --draws N``: the random-text null of every test (an exploratory run in ``runs/null``,
  resumable from its checkpoints, ``--workers`` threads); prints each test's null p, draws and Monte
  Carlo SE as JSON;
- ``prereg check PREREG`` (the gate without the run) / ``prereg hash PREREG`` (the analysis hash);
- ``report RESULT [--narrative FILE]`` / ``report lint FILE [--plain]`` (``report lint`` has its own parser,
  so ``report`` keeps its positional ``RESULT``);
- ``power``: Fisher-z power at ``--effect`` and ``--n``, the ``--n`` needed for ``--target`` power, or the
  power of a pre-registration's assumed effect at its expected n;
- ``schema [study|prereg|result|strategy]``: the JSON schemas, each with its name as ``$id``; ``strategy``
  prints the three of a strategy backtest (the sheet, the backtest result, the journal line), and the bare
  ``schema`` prints every one;
- ``backtest recap|run|answer|status|show|journal check|validate|explain|dryrun|report``: strategy backtests (see "Strategy
  backtests" in ``docs/BACKTEST.md``); ``backtest show RUN_DIR [--ledger PATH|off]`` prints a completed run's result read
  later (``read_result``: the plain line prefixed with the conclusion at the run and today, then "Šidák p on today's
  count X (on the count then Y; at the run: recorded Z by <route>)", the conclusion at the run and on today's count,
  the decision, ``since`` and the notices), exit 1 on an error or a directory not ``completed``;
- ``backtest recap SHEET [--data DIR] [--format md|json] [--ledger PATH|off]`` (``quant_lab.brief``): what a run would
  do, in one page ending with a question; with ``--data``, ``SHEET`` is a draft completed with the defaults and written
  in that frozen folder. ``backtest answer RUN_DIR``: the short answer of a completed run;
- ``data freeze --out DIR (--file FILE [--columns NAME=COLUMN ...] [--instruments A,B] | --instruments A,B
  [--mode auto|store|live]) [--start DAY] [--end DAY]``: finds prices, writes them once into ``DIR`` in the format
  a sheet reads (``quant_lab.connect``) and prints the coverage as JSON; exit 3 when an instrument is missing;
- ``guide [--topic idea|results]``: prints a guide for language-model clients (package data ``quant_lab/guides``):
  ``idea``, from an idea to a test (``from_idea_to_test.md``); ``results``, the default, what to say of a result
  (``for_llm_clients.md``);
- ``graph-rule compare VECTORS... --rule JSON ...``: ``compare_rules`` on each vector set (an embedding
  set directory or a ``.npy`` array) and, per rule, the aggregation over the sets: the median, minimum
  and maximum of ``edge_jaccard`` (sets where it is NaN are left out and counted in ``jaccard_nan_sets``)
  and the mean of the structure columns (``giant_share``, ``isolates_share``, ``components_per_100``) and
  the count of sets whose rule fell back.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import shutil
import sys
from datetime import date
from pathlib import Path
from typing import Any, Literal, NoReturn

import numpy as np
import yaml

from quant_lab.backtest import (
    FAMILY_WHOLE_LEDGER,
    RUN_FILES,
    RunOptions,
    build_sheet_catalog,
    check_journal,
    dry_run_sheet,
    explain_sheet,
    load_sheet,
    read_result,
    read_status,
    resolve_ledger,
    run_backtest,
    sheet_hash_status,
    strategy_schemas,
    validate_sheet,
)
from quant_lab.backtest.instruments import Disclosure
from quant_lab.backtest.jobs import (
    STATUS_FILE,
    check_clearable,
    clear_run_files,
    observed_status,
    run_lock,
    scrub_paths,
    write_status,
)
from quant_lab.backtest.sheet import load_sheet_raw
from quant_lab.brief import answer_markdown, complete, recap, short_answer, write_sheet
from quant_lab.connect import freeze_file, freeze_market, live_estimate, load_frozen
from quant_lab.connect.freeze import EARLIER_FILE, FREEZE_FILE, PRICES_FILE
from quant_lab.data.snapshot import create_snapshot, read_snapshot, verify_snapshot
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.embed import SentenceTransformerEncoder, embed
from quant_lab.encode.store import load_embedding_set, save_embedding_set
from quant_lab.errors import QuantLabError
from quant_lab.graph.build import compare_rules
from quant_lab.graph.rule import GraphRule
from quant_lab.pit.view import PointInTimeView
from quant_lab.report import lint_markdown, lint_narrative, write_report
from quant_lab.sources.base import EventSource, ExitSource, MarketSource, TextSource, VectorSource
from quant_lab.stats import n_required, power_at
from quant_lab.study.catalog import build_catalog
from quant_lab.study.confirm import run_confirmatory
from quant_lab.study.dryrun import DRYRUN_FILE, dry_run, dry_run_prereg
from quant_lab.study.gate import check_gate
from quant_lab.study.prereg import PREREG_SCHEMA, Prereg, load_prereg, study_path
from quant_lab.study.result import Result, load_result
from quant_lab.study.runner import RESULT_FILE, run_study
from quant_lab.study.spec import StudySpec, load_study
from quant_lab.study.validate import MIN_CONFIRMATORY_NULL_DRAWS

__all__ = ["EXIT_DEGRADED", "EXIT_ERROR", "EXIT_OK", "main"]

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_DEGRADED = 3
PROG = "quant-lab"


class _Parser(argparse.ArgumentParser):
    """argparse with usage errors as ``[usage]`` and exit code 1 (argparse's own is 2)."""

    def error(self, message: str) -> NoReturn:
        raise QuantLabError("usage", f"{message} (see {self.prog} --help)")


# --- loading ---------------------------------------------------------------------------------------


class Loaded:
    def __init__(self, spec: StudySpec, study_file: Path, prereg: Prereg | None, prereg_file: Path | None):
        self.spec, self.study_file, self.prereg, self.prereg_file = spec, study_file, prereg, prereg_file

    @property
    def folder(self) -> Path:
        return (self.prereg_file or self.study_file).parent

    def catalog(self) -> Any:
        return build_catalog(self.spec, self.study_file.parent)


def _resolve(path: Path) -> Path:
    if path.is_dir():
        for name in ("prereg.yaml", "study.yaml"):
            if (path / name).is_file():
                return path / name
        raise QuantLabError("bad_study", f"folder {path.name!r} holds no prereg.yaml or study.yaml")
    return path


def _load(path: Path) -> Loaded:
    path = _resolve(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise QuantLabError("bad_study", f"cannot read {path.name!r}: {type(e).__name__}") from None
    if isinstance(raw, dict) and raw.get("schema") == PREREG_SCHEMA:
        prereg = load_prereg(path)
        return Loaded(prereg.study_spec, study_path(path, prereg), prereg, path)
    return Loaded(load_study(path), path, None, None)


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, default=str))


def _finite(x: Any) -> Any:
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, np.floating | np.integer | np.bool_):
        return _finite(x.item())
    return x


def _degraded(result: Result) -> int:
    if result.plain.answer == "not enough data":
        print(
            f"{PROG}: [degraded_data] the answer is 'not enough data': {result.plain.confidence}",
            file=sys.stderr,
        )
        return EXIT_DEGRADED
    return EXIT_OK


# --- subcommands -----------------------------------------------------------------------------------


def _sources_check(args: argparse.Namespace) -> int:
    loaded = _load(args.study)
    catalog = loaded.catalog()
    view = PointInTimeView(catalog, loaded.spec.as_of)
    out: dict[str, Any] = {}
    failed = False
    for name in catalog.names():
        src = catalog.get(name)
        entry: dict[str, Any] = {"licence": str(getattr(src, "licence", "unspecified"))}
        problems = list(src.problems()) if hasattr(src, "problems") else []
        try:
            entry["inputs"] = [i.name for i in src.fingerprint()]
            if isinstance(src, VectorSource):
                es = src.load()
                entry.update(kind="vectors", rows=len(es.chunk_ids), encoder=es.card.model_id)
            elif isinstance(src, TextSource):
                docs = view.documents(name)
                entry.update(
                    kind="documents",
                    documents=len(docs),
                    chunks=len(view.chunks(name, [d.doc_id for d in docs])) if docs else 0,
                )
            elif isinstance(src, MarketSource):
                entry.update(
                    kind="series", series={s: len(view.series(name, s).df) for s in src.series_ids()}
                )
            elif isinstance(src, EventSource):
                entry.update(kind="events", events=sum(len(view.events(name, t)) for t in src.event_types()))
            elif isinstance(src, ExitSource):
                entry.update(kind="exits", rows=len(src.exit_rows()))
        except QuantLabError as e:
            if not problems:
                problems.append(f"{e.code}: {e.message}")
        entry["problems"] = problems
        failed = failed or bool(problems)
        out[name] = entry
    _print_json(out)
    if failed:
        bad = sorted(n for n, e in out.items() if e["problems"])
        raise QuantLabError("sources_invalid", f"sources with problems: {bad}")
    return EXIT_OK


def _snapshot_dir(args: argparse.Namespace, loaded: Loaded) -> Path:
    return args.snapshot if args.snapshot is not None else loaded.folder / "snapshot"


def _snapshot_create(args: argparse.Namespace) -> int:
    loaded = _load(args.study)
    snap = create_snapshot(loaded.catalog(), _snapshot_dir(args, loaded))
    print(f"snapshot {snap.snapshot_id}")
    return EXIT_OK


def _snapshot_verify(args: argparse.Namespace) -> int:
    loaded = _load(args.study)
    snap = read_snapshot(_snapshot_dir(args, loaded))
    verify_snapshot(snap, loaded.catalog())
    print(f"snapshot {snap.snapshot_id} verified")
    return EXIT_OK


def _read_card(path: Path) -> EncoderCard:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise QuantLabError("bad_card", f"cannot read card {path.name!r}: {type(e).__name__}") from None
    if not isinstance(raw, dict):
        raise QuantLabError("bad_card", f"card {path.name!r} is not a mapping")
    raw = {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in raw.items()}
    return EncoderCard.from_dict(raw)


def _embed(args: argparse.Namespace) -> int:
    loaded = _load(args.study)
    card = _read_card(args.card)
    src = loaded.catalog().get(args.source)
    if not isinstance(src, TextSource):
        raise QuantLabError("bad_source", f"source {args.source!r} is not a text source")
    encoder = SentenceTransformerEncoder(card, device=args.device, batch_size=args.batch_size)
    es = embed(src.chunks(), card, encoder, role=args.role)
    save_embedding_set(es, args.out)
    print(args.out)
    return EXIT_OK


def _dryrun(args: argparse.Namespace) -> int:
    loaded = _load(args.study)
    out = args.out if args.out is not None else loaded.folder / "dryrun"
    kwargs = {"null_draws": args.draws, "workers": args.workers}
    if loaded.prereg is not None:
        r = dry_run_prereg(loaded.prereg, loaded.catalog(), out, **kwargs)
    else:
        r = dry_run(loaded.spec, loaded.catalog(), out, **kwargs)
    print(out / DRYRUN_FILE)
    if r.verdict != "clean":
        raise QuantLabError("dryrun_suspect", "the dry run is suspect: " + "; ".join(r.failing))
    return EXIT_OK


def _run(args: argparse.Namespace) -> int:
    loaded = _load(args.study)
    if args.confirmatory:
        if loaded.prereg is None or loaded.prereg_file is None:
            raise QuantLabError("bad_prereg", "--confirmatory needs a pre-registration file, not a study")
        out = args.out if args.out is not None else loaded.folder / "runs" / "confirmatory"
        snapshot = read_snapshot(_snapshot_dir(args, loaded))
        dryrun = args.dryrun if args.dryrun is not None else loaded.folder / "dryrun" / DRYRUN_FILE
        result = run_confirmatory(
            loaded.prereg_file,
            loaded.catalog(),
            out,
            snapshot=snapshot,
            dryrun_path=dryrun,
            null_draws=args.draws,
            allow_unpushed=args.allow_unpushed,
            workers=args.workers,
        )
    else:
        spec = loaded.prereg.study_for_run() if loaded.prereg is not None else loaded.spec
        out = args.out if args.out is not None else loaded.folder / "runs" / "exploratory"
        result = run_study(
            spec, loaded.catalog(), out, label="exploratory", null_draws=args.draws, workers=args.workers
        )
    print(out / RESULT_FILE)
    return _degraded(result)


def _null(args: argparse.Namespace) -> int:
    loaded = _load(args.study)
    out = args.out if args.out is not None else loaded.folder / "runs" / "null"
    spec = loaded.prereg.study_for_run() if loaded.prereg is not None else loaded.spec
    result = run_study(
        spec, loaded.catalog(), out, label="exploratory", null_draws=args.draws, workers=args.workers
    )
    _print_json(
        {
            t.test_id: {
                "estimate": _finite(t.estimate),
                "statistic": t.estimate_statistic,
                "p_null": _finite(t.p_null),
                "null_draws": t.null_draws,
                "null_mc_se": _finite(t.null_mc_se),
                "n_nan": t.null.get("n_nan"),
                "seed": t.null.get("seed"),
            }
            for t in result.tests
        }
    )
    return EXIT_OK


def _prereg_check(args: argparse.Namespace) -> int:
    loaded = _load(args.prereg)
    if loaded.prereg is None or loaded.prereg_file is None:
        raise QuantLabError("bad_prereg", f"{args.prereg.name!r} is not a pre-registration")
    gate = check_gate(
        loaded.prereg_file,
        read_snapshot(_snapshot_dir(args, loaded)),
        loaded.prereg_file.parent,
        args.dryrun if args.dryrun is not None else loaded.folder / "dryrun" / DRYRUN_FILE,
        loaded.catalog(),
        allow_unpushed=args.allow_unpushed,
        null_draws=args.draws,
    )
    print(gate)
    return EXIT_OK


def _prereg_hash(args: argparse.Namespace) -> int:
    print(load_prereg(_resolve(args.prereg)).analysis_hash)
    return EXIT_OK


def _report(args: argparse.Namespace) -> int:
    result = load_result(args.result)
    out = args.out if args.out is not None else args.result.parent
    print(write_report(result, args.narrative, out))
    return EXIT_OK


def _report_lint(args: argparse.Namespace) -> int:
    try:
        text = args.file.read_text(encoding="utf-8")
    except OSError as e:
        raise QuantLabError("bad_narrative", f"cannot read {args.file.name!r}: {type(e).__name__}") from None
    issues = lint_narrative(text, plain_section=True) if args.plain else lint_markdown(text)
    for issue in issues:
        print(f"{args.file.name}: {issue}")
    if issues:
        raise QuantLabError("lint_failed", f"{len(issues)} finding(s) in {args.file.name!r}")
    return EXIT_OK


def _power(args: argparse.Namespace) -> int:
    if args.prereg is not None:
        pr = load_prereg(_resolve(args.prereg))
        effect, n = pr.power.assumed_effect, pr.power.expected_n
        _print_json(
            {
                "effect": effect,
                "n": n,
                "alpha": args.alpha,
                "controls": args.controls,
                "power": power_at(n, effect, args.alpha, args.controls, not args.two_sided),
            }
        )
        return EXIT_OK
    if args.effect is None or (args.n is None) == (args.target is None):
        raise QuantLabError("usage", "power needs --prereg, or --effect with exactly one of --n and --target")
    if args.n is not None:
        p = power_at(args.n, args.effect, args.alpha, args.controls, not args.two_sided)
        _print_json(
            {"effect": args.effect, "n": args.n, "alpha": args.alpha, "controls": args.controls, "power": p}
        )
    else:
        n = n_required(args.effect, args.alpha, args.target, args.controls, not args.two_sided)
        _print_json(
            {
                "effect": args.effect,
                "power": args.target,
                "alpha": args.alpha,
                "controls": args.controls,
                "n_required": n,
            }
        )
    return EXIT_OK


def _schema(args: argparse.Namespace) -> int:
    schemas = {
        "quant-lab/study/v1": StudySpec.model_json_schema(by_alias=True),
        "quant-lab/prereg/v1": Prereg.model_json_schema(by_alias=True),
        "quant-lab/result/v1": Result.model_json_schema(by_alias=True),
    }
    schemas = {name: {"$id": name, **body} for name, body in schemas.items()}  # each schema names itself
    if args.which == "strategy":
        _print_json(strategy_schemas())
    elif args.which:
        _print_json(schemas[f"quant-lab/{args.which}/v1"])
    else:
        schemas.update(strategy_schemas())
        _print_json(schemas)
    return EXIT_OK


def _vector_set(path: Path) -> np.ndarray:
    if path.is_dir():
        return np.asarray(load_embedding_set(path).vectors)
    try:
        return np.load(path, allow_pickle=False)
    except (OSError, ValueError) as e:
        raise QuantLabError("bad_vector", f"cannot read vectors {path.name!r}: {type(e).__name__}") from None


def _rule(text: str) -> GraphRule:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        raise QuantLabError("bad_rule", f"--rule is not JSON: {text!r}") from None
    if not isinstance(raw, dict):
        raise QuantLabError("bad_rule", f"--rule must be a JSON object: {text!r}")
    try:
        return GraphRule(**raw)
    except TypeError as e:
        raise QuantLabError("bad_rule", str(e)) from None


def _compare(args: argparse.Namespace) -> int:
    rules = [_rule(r) for r in args.rule]
    df = compare_rules(
        [_vector_set(p) for p in args.vectors],
        rules,
        rng=np.random.default_rng(args.seed),
        B=args.draws,
        frac=args.frac,
    )
    rows = [{k: _finite(v) for k, v in r.items()} for r in df.to_dict(orient="records")]
    by_rule = []
    for rule in rules:
        mine = df[df["rule_hash"] == rule.rule_hash]
        jac = mine["edge_jaccard"].dropna().to_numpy(float)
        by_rule.append(
            {
                "rule": rule.rule,
                "rule_hash": rule.rule_hash,
                "describe": rule.describe(),
                "n_sets": len(mine),
                "jaccard_nan_sets": int(mine["edge_jaccard"].isna().sum()),
                "edge_jaccard_median": _finite(float(np.median(jac))) if len(jac) else None,
                "edge_jaccard_min": _finite(float(jac.min())) if len(jac) else None,
                "edge_jaccard_max": _finite(float(jac.max())) if len(jac) else None,
                "giant_share_mean": _finite(float(mine["giant_share"].mean())),
                "isolates_share_mean": _finite(float(mine["isolates_share"].mean())),
                "components_per_100_mean": _finite(float(mine["components_per_100"].mean())),
                "rule_fallback_sets": int(mine["rule_fallback"].astype(bool).sum()),
            }
        )
    _print_json({"rows": rows, "by_rule": by_rule, "draws": args.draws, "frac": args.frac, "seed": args.seed})
    return EXIT_OK


# --- backtest --------------------------------------------------------------------------------------------

# A look-ahead test that compared nothing informative (every tested decision skipped or without a finite
# score) exits 0 with a warning, not 1 [OURS: nothing read ahead was seen, but little was compared; the
# result discloses lookahead_vacuous].
VACUOUS_LOOKAHEAD_EXIT = EXIT_OK
# A journal file with an unreadable line (cut, edited into invalid JSON) is a failed check, named
# ``readable`` [OURS: a client gets one signal for a journal that does not check].
UNREADABLE_CHECK = "readable"
# A complete run whose decision lists degraded reasons (``degraded_reasons``: the ``not_enough_data`` reasons, then
# ``bankrupt``, then ``net_leg_reference_bankrupt``, then ``net_leg_exposure_clamped``, then ``not_recorded``;
# exploratory runs included) exits ``EXIT_DEGRADED`` after every file is written, one stderr line each, in that
# order: ``quant-lab: [degraded_data] ...`` for the data reasons (phase 1's line), ``[bankrupt] ...``,
# ``[reference_bankrupt] ...``, ``[exposure_clamped] ...`` and ``[not_recorded] ...`` (``--ledger off``): "the run
# cannot answer" is not a success [OURS]. ``--degraded-ok`` exits
# ``EXIT_OK`` instead and prints the same lines as warnings (``quant-lab: warning [<code>] ...``). An error exit (a
# failed look-ahead test or journal check, a suspect dry run) takes precedence either way.
DEGRADED_CODE = "degraded_data"
BANKRUPT_CODE = "bankrupt"
REFERENCE_BANKRUPT_REASON = "net_leg_reference_bankrupt"  # evaluate.REFERENCE_BANKRUPT_REASON (a test checks)
REFERENCE_BANKRUPT_CODE = "reference_bankrupt"
EXPOSURE_CLAMPED_REASON = "net_leg_exposure_clamped"  # evaluate.EXPOSURE_CLAMPED_REASON (a test checks)
EXPOSURE_CLAMPED_CODE = "exposure_clamped"
NOT_RECORDED_REASON = (
    "not_recorded"  # evaluate.NOT_RECORDED_REASON (a test checks); its line has the same code
)


def _degraded_reasons(decision: dict | None) -> list[str]:
    """``decision["degraded_reasons"]``; a decision written without it (an older result) gives its
    ``not_enough_data`` reasons."""
    d = decision or {}
    if "degraded_reasons" in d:
        return list(d["degraded_reasons"] or [])
    return list(d.get("not_enough_data") or [])


def _degraded_lines(decision: dict | None, where: str, net_leg: dict | None = None) -> list[tuple[str, str]]:
    """``(code, message)`` per degraded line of ``decision`` (``where`` names the result: "the result's
    decision"), in the order of ``degraded_reasons``: ``degraded_data`` for the data reasons, ``bankrupt``,
    ``reference_bankrupt`` (a net leg whose matched reference went bankrupt first; its date from ``net_leg``, the
    result's block) and ``exposure_clamped`` (a book beyond the matched book's bound; its raw exposure)."""
    reasons = _degraded_reasons(decision)
    out = []
    own = (BANKRUPT_CODE, REFERENCE_BANKRUPT_REASON, EXPOSURE_CLAMPED_REASON, NOT_RECORDED_REASON)
    data = [r for r in reasons if r not in own]
    if data:
        out.append((DEGRADED_CODE, f"the data cannot answer: {data} (see {where})"))
    if BANKRUPT_CODE in reasons:
        bk = (decision or {}).get("bankrupt") or {}
        msg = (f"the capital fell to zero on {bk.get('session')} (on_bankrupt {bk.get('mode')}): the run cannot "
               "answer")  # fmt: skip
        out.append((BANKRUPT_CODE, f"{msg} (see {where})"))
    nl = net_leg or {}
    if REFERENCE_BANKRUPT_REASON in reasons:
        on = nl.get("reference_bankrupt") or "an unknown session"
        msg = f"the matched reference went bankrupt on {on}: the net leg cannot judge"
        out.append((REFERENCE_BANKRUPT_CODE, f"{msg} (see {where})"))
    if EXPOSURE_CLAMPED_REASON in reasons:
        raw = nl.get("exposure_raw")
        what = "an exposure" if raw is None else f"the exposure {raw:g}x"
        msg = f"{what} is beyond the matched book's bound: the net leg cannot judge"
        out.append((EXPOSURE_CLAMPED_CODE, f"{msg} (see {where})"))
    if NOT_RECORDED_REASON in reasons:
        msg = ("the run is recorded in no search ledger (--ledger off): nothing counts the variants tried, so "
               "the rule is never attainable")  # fmt: skip
        out.append((NOT_RECORDED_REASON, f"{msg} (see {where})"))
    return out


def _report_degraded(
    decision: dict | None, where: str, net_leg: dict | None = None, *, degraded_ok: bool = False
) -> int:
    """Print the degraded lines of ``decision`` (``_degraded_lines``) and return ``EXIT_DEGRADED``, or ``EXIT_OK``
    when it lists no degraded reason; with ``degraded_ok`` the lines are warnings and the code ``EXIT_OK``."""
    lines = _degraded_lines(decision, where, net_leg)
    for code, msg in lines:
        if degraded_ok:
            _warn(code, msg)
        else:
            print(f"{PROG}: [{code}] {scrub_paths(msg)}", file=sys.stderr)
    return EXIT_DEGRADED if lines and not degraded_ok else EXIT_OK


# ``--ledger off`` records nothing; any other value is the ledger directory (``./off`` names a folder "off").
LEDGER_OFF = "off"


def _ledger_arg(text: str) -> Path | Literal[False]:
    return False if text == LEDGER_OFF else Path(text)


# ``backtest run --workers`` defaults to this many processes at most, fewer on a smaller machine; the library's
# ``RunOptions.workers`` stays 1 [OURS: the null budget of 200 draws in 10 minutes is stated at 4 workers].
DEFAULT_MAX_WORKERS = 4


def default_workers() -> int:
    """``min(DEFAULT_MAX_WORKERS, os.cpu_count())``, 1 when the count is unknown."""
    return min(DEFAULT_MAX_WORKERS, os.cpu_count() or 1)


def _workers_arg(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be an integer of at least 1, got {text!r}")
    return n


def _ledger_shown(arg: Path | Literal[False] | None, base: Path) -> str:
    """Where the run was recorded, without an absolute path: ``off``, ``environment`` (``QUANT_LAB_LEDGER``),
    ``home`` (``~/.quant-lab/ledger/``) or the given directory as ``_shown`` prints it."""
    if arg is False:
        return LEDGER_OFF
    if arg is None:
        return "environment" if os.environ.get("QUANT_LAB_LEDGER") else "home"
    return _shown(arg, base)


def _warn(code: str, message: str) -> None:
    print(f"{PROG}: warning [{code}] {scrub_paths(message)}", file=sys.stderr)


def _shown(path: Path, base: Path) -> str:
    """``path`` relative to ``base`` when inside it, else its name: no absolute path is printed."""
    try:
        return Path(path).resolve().relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return Path(path).name


def _run_dir_shown(out: Path, base: Path) -> str:
    """The run directory as the next command can take it: relative to the current directory when inside it, else as
    given when that is relative. Any other is ``_shown`` from the sheet's folder: no absolute path is printed."""
    with contextlib.suppress(ValueError):
        return out.resolve().relative_to(Path.cwd().resolve()).as_posix()
    return _shown(out, base) if out.is_absolute() else out.as_posix()


def _codes(notices) -> list[str]:
    return sorted({n.code for n in notices})


def _failed_before_run(out: Path, e: BaseException) -> None:
    """An error before ``run_backtest`` starts, with the run directory known: under the directory's lock, write
    a ``failed`` status, then remove an earlier run's other files. Nothing is written when another run holds
    the directory, when it holds run files without a quant-lab status, or when the status cannot be written
    (the error raised is the run's)."""
    error = str(e) if isinstance(e, QuantLabError) else f"{type(e).__name__}: {e}"
    with contextlib.suppress(Exception):
        if not out.exists() or out.is_dir():
            out.mkdir(parents=True, exist_ok=True)
            with run_lock(out):
                check_clearable(out)
                write_status(out, "failed", "decisions", 0, 0, error)
                clear_run_files(out, keep=(STATUS_FILE,))


def _refuse_sheet_inside(sheet_path: Path, out: Path) -> None:
    """``[bad_out_dir]`` when the input sheet is one of the run files of ``out``: the run would remove it."""
    p = Path(sheet_path).resolve()
    if p.parent == Path(out).resolve() and p.name in RUN_FILES:
        raise QuantLabError(
            "bad_out_dir", f"the sheet {p.name!r} is a run file of the run directory: a run there would remove "
            "it; give another --out, or copy the sheet out of it",
        )  # fmt: skip


def _frozen_beside(sheet, base: Path) -> tuple[Any, tuple[Disclosure, ...]]:
    """The frozen folder the sheet reads its prices from, wherever the sheet lies, else None; and what the result says of
    it (``frozen_not_checked``, also warned here). ``[frozen_changed]`` when
    it moved since its recap could be shown, ``[not_frozen]`` when a new freeze stopped there and left the earlier
    prices. A ``prices.parquet`` in a folder no freeze wrote is a plain file."""
    found, said = None, ()
    for source in sheet.sources.values():
        path = source.config.get("path")
        if not isinstance(path, str) or Path(path).name != PRICES_FILE:
            continue
        given = base / path
        for folder in dict.fromkeys(
            (given.parent, given.resolve().parent)
        ):  # a link beside or into the folder
            if (folder / FREEZE_FILE).exists() or (folder / EARLIER_FILE).exists():
                frozen = load_frozen(folder)
                found = frozen if found is None else found
        if (
            found is None and sheet.brief is not None
        ):  # a sheet a recap wrote, and nothing to check its prices with
            unchecked = Disclosure(
                "frozen_not_checked",
                f"no {FREEZE_FILE} beside {PRICES_FILE}: the prices may not be those of the recap",
            )
            _warn(unchecked.code, unchecked.message)
            said = (unchecked,)
    return found, said


def _default_out(base: Path, command: str, sheet) -> Path:
    """``runs/<command>/<sheet id>/`` next to the sheet; ``[bad_option]`` for an id that is not a plain file name, before
    anything is written."""
    if sheet.id == ".." or Path(sheet.id).name != sheet.id or not sheet.id.isprintable():
        raise QuantLabError("bad_option", "the sheet's id cannot name a folder: change it, or give --out")
    return base / "runs" / command / sheet.id


def _backtest_run(args: argparse.Namespace) -> int:
    base = args.sheet.parent
    out = args.out
    if out is not None:
        _refuse_sheet_inside(args.sheet, out)
    try:
        sheet = load_sheet(args.sheet)
    except BaseException as e:
        if out is not None:
            _failed_before_run(out, e)
        raise
    if out is None:
        out = _default_out(base, "backtest", sheet)
        _refuse_sheet_inside(args.sheet, out)
    try:
        frozen, data_disclosures = _frozen_beside(sheet, base)
        catalog = build_sheet_catalog(sheet, base)
    except BaseException as e:
        _failed_before_run(out, e)
        raise
    workers = default_workers() if args.workers is None else args.workers
    options = RunOptions(
        out_dir=out, lookahead=False if args.no_lookahead else None, ledger=args.ledger, workers=workers,
        null_estimate=args.null_estimate, data_disclosures=data_disclosures,
    )  # fmt: skip
    res = run_backtest(sheet, catalog, options=options)
    if frozen is not None and out.resolve() != frozen.folder.resolve():  # what the report says of the data
        shutil.copyfile(frozen.folder / FREEZE_FILE, out / FREEZE_FILE)
    result = res.result
    check = check_journal(out)  # the files as written: result.json binds journal.jsonl
    lookahead = res.lookahead
    not_enough = list((result.decision or {}).get("not_enough_data") or [])
    degraded = _degraded_reasons(result.decision)
    _print_json(
        {
            "run_dir": _run_dir_shown(out, base),
            "files": list(RUN_FILES),
            "state": read_status(out)["state"],
            "run_id": result.run_id,
            "label": result.label,
            "sheet": {"id": sheet.id, "sheet_hash": res.sheet_hash},
            "data_fingerprint": res.data_fingerprint,
            "decisions": len(res.decision_lines),
            "workers": workers,
            "not_enough_data": not_enough,
            "degraded_reasons": degraded,
            "lookahead": lookahead.status,
            "lookahead_box": lookahead.box_text(),
            "journal": {
                "ok": check.ok,
                "lines": check.n_lines,
                "last_hash": check.last_hash,
                "failed": sorted(k for k, v in check.checks.items() if not v.ok),
            },
            "answer": result.plain.answer,
            "conclusion": _conclusion_summary(result.conclusion, journal_ok=check.ok),
            **({"exits": result.plain.exits_text} if result.exits is not None else {}),
            "curves": {
                "booking_final": _finite(result.curves.booking_final),
                "attribution_final": _finite(result.curves.attribution_final),
            },
            "ledger": {
                "dir": _ledger_shown(args.ledger, base),
                "recorded": res.ledger["recorded"],
                "run_id": res.ledger["run_id"],
                "route": res.ledger.get("route"),
                "prefix_hash": res.ledger["prefix_hash"],
            },
            "search": _search_summary(result.search),
            "costs": {
                "break_even_bp": (result.costs or {}).get("break_even_bp"),
                "loses_before_costs": (result.costs or {}).get("loses_before_costs"),
            },
            "warnings": _codes(result.warnings),
            "disclosures": _codes(result.disclosures),
            **({"null_estimate": res.evaluation.null_estimate} if args.null_estimate else {}),
        }
    )
    failed = []
    if lookahead.status == "failed":
        failed.append(QuantLabError("lookahead_failed", lookahead.box_text()))
    if not check.ok:
        bad = sorted(k for k, v in check.checks.items() if not v.ok)
        failed.append(QuantLabError("journal_check_failed", f"the written journal fails {bad}"))
    for e in failed[:-1]:
        print(f"{PROG}: {scrub_paths(str(e))}", file=sys.stderr)
    if failed:
        raise failed[-1]
    code = EXIT_OK
    if lookahead.status == "vacuous":
        _warn("lookahead_vacuous", lookahead.box_text())
        code = VACUOUS_LOOKAHEAD_EXIT
    if _report_degraded(result.decision, "the result's decision", result.net_leg,
                        degraded_ok=args.degraded_ok) == EXIT_DEGRADED:  # fmt: skip
        code = EXIT_DEGRADED
    return code


def _conclusion_summary(block: dict | None, *, journal_ok: bool = True) -> dict:
    """The run summary's two answers: ``label``, ``status``, ``gain`` (the gain line, ``plain.gain_text``) and
    ``text`` (the conclusion sentence, ``plain.conclusion_text``); the rest is in ``result.json``. A written journal
    that fails the check made after the result was written (``journal_ok`` false) cannot answer, whatever the result
    says (rule 4 of the daily review of 2026-12-24: the result was bound before the journal went wrong)."""
    from quant_lab.backtest.conclusion import REASONS, TEMPLATES, as_booked

    block = block or {}
    out = {
        "label": block.get("label"),
        "status": block.get("status"),
        "gain": (block.get("gain") or {}).get("text"),
        "text": block.get("text"),
    }
    codes = [r.get("code") for r in block.get("reasons") or [] if isinstance(r, dict)]
    if not journal_ok and out["status"] is not None and "journal_check_failed" not in codes:
        sentence, _field, fix = REASONS["journal_check_failed"]
        said = f"{sentence} ({fix})"
        read_ahead = (
            "lookahead_failed" in codes
        )  # keep its sentence, then the journal's (as conclude orders them)
        text = (f"{str(out['text']).rstrip('.')}; {said}." if read_ahead and isinstance(out["text"], str)
                else f"Cannot answer: {said}.")  # fmt: skip
        gain = out["gain"]
        if isinstance(gain, str):
            ahead = TEMPLATES["gain.read_ahead"]
            rest = gain.removeprefix(ahead)
            rest = as_booked(rest)
            gain = (ahead if gain.startswith(ahead) else "") + TEMPLATES["gain.journal_broken"] + rest
        out.update(status="cannot_answer", text=text, gain=gain)
    return out


GUIDES = {"idea": "from_idea_to_test.md", "results": "for_llm_clients.md"}
"""The guides for language-model clients by topic, package data under ``quant_lab/guides``."""


def _day_arg(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a day: write 2024-01-31") from None


def _names_arg(text: str) -> list[str]:
    return [t.strip() for t in text.split(",") if t.strip()]


def _column_arg(text: str) -> tuple[str, str]:
    name, eq, column = text.partition("=")
    if not (name and eq and column):
        raise argparse.ArgumentTypeError(f"{text!r}: write name=column, for example close=Dernier")
    return name, column


def _data_freeze(args: argparse.Namespace) -> int:
    """Freeze prices and print the coverage; exit 3 when an instrument is missing."""
    if args.file is not None:
        if args.mode is not None:
            raise QuantLabError("usage", "--mode is for --instruments read without --file")
        frozen = freeze_file(
            args.file,
            args.out,
            start=args.start,
            end=args.end,
            columns=dict(args.columns or ()),
            instruments=args.instruments,
            currency=args.currency or "USD",
            calendar=args.calendar or "XNYS",
            trust_splits=args.trust_splits,
        )
    else:
        if args.instruments is None:
            raise QuantLabError("usage", "give --file or --instruments")
        if args.columns or args.currency or args.calendar or args.trust_splits:
            raise QuantLabError(
                "usage", "--columns, --currency, --calendar and --trust-splits are for --file"
            )
        if args.start is None or args.end is None:
            raise QuantLabError("usage", "--instruments needs --start and --end")
        mode = args.mode or "auto"
        n = len(args.instruments)
        wait = live_estimate(n)
        if mode == "live" and n > wait.fits_now:
            beyond = f"; {wait.beyond_month} go beyond this month's allowance" if wait.beyond_month else ""
            _warn(
                "slow_live_read",
                f"{wait.fits_now} of {n} instruments fit in the first hour on a free key, all of them in about "
                f"{wait.minutes} minutes{beyond}",
            )
        frozen = freeze_market(
            args.instruments,
            args.start,
            args.end,
            args.out,
            mode=mode,
            progress=lambda done, total: print(f"{PROG}: {done}/{total} read", file=sys.stderr),
        )
    _print_json(
        {
            "sha256": frozen.sha256,
            "sources": frozen.sources,
            "instruments": frozen.instruments,
            "entities": frozen.entities,
            "coverage": [dataclasses.asdict(c) for c in frozen.coverage],
            "notes": frozen.notes,
        }
    )
    return EXIT_OK if all(c.found for c in frozen.coverage) and frozen.coverage else EXIT_DEGRADED


def guide_text(topic: str = "results") -> str:
    """A guide for language-model clients that drive the commands for a user (``quant-lab guide --topic``)."""
    from importlib.resources import files

    return files("quant_lab").joinpath("guides", GUIDES[topic]).read_text(encoding="utf-8")


def _guide(args: argparse.Namespace) -> int:
    sys.stdout.write(guide_text(args.topic))
    return EXIT_OK


def _search_summary(search: dict | None) -> dict:
    """The run summary's search counts: ``recorded`` (whether the run is in a search ledger), the ledger's
    variants, the family (``"*"`` when it is the whole ledger) and its variants, and N_eff (``None`` each when
    the run is not in a ledger)."""
    counts = (search or {}).get("counts")
    trials = (search or {}).get("trials") or {}
    if not counts:
        return {
            "recorded": False,
            "ledger_variants": None,
            "family": None,
            "family_variants": None,
            "n_eff": None,
        }
    family = counts.get("family")
    return {
        "recorded": True,
        "ledger_variants": counts.get("ledger_variants"),
        "family": FAMILY_WHOLE_LEDGER if family is None else family,  # counted in the whole ledger
        "family_variants": counts.get("family_variants"),
        "n_eff": trials.get("n_eff"),
    }


def _backtest_dryrun(args: argparse.Namespace) -> int:
    """``dry_run_sheet`` into ``--out`` (default ``runs/dryrun/<sheet id>/`` next to the sheet) with the default
    criteria; a summary as JSON. Exit 1 (``[dryrun_suspect]``) on a suspect verdict, after ``dryrun.json`` is
    written; else 3 when the real run's decision lists degraded reasons (``[degraded_data]`` for the
    ``not_enough_data`` reasons, ``[bankrupt]``, ``[reference_bankrupt]``, ``[exposure_clamped]``), 0 with
    ``--degraded-ok``; else 0."""
    from quant_lab.backtest import load_strategy_result

    base = args.sheet.parent
    sheet = load_sheet(args.sheet)
    out = args.out if args.out is not None else _default_out(base, "dryrun", sheet)
    catalog = build_sheet_catalog(sheet, base)
    workers = default_workers() if args.workers is None else args.workers
    d = dry_run_sheet(sheet, catalog, out, sheet_path=args.sheet, workers=workers, ledger=args.ledger)
    result = load_strategy_result(out / "run" / "result.json")
    not_enough = list((result.decision or {}).get("not_enough_data") or [])
    degraded = _degraded_reasons(result.decision)
    _print_json(
        {
            "dir": _shown(out, base),
            "files": ["dryrun.json", "status.json", "run/"],
            "sheet": {"id": sheet.id, "sheet_hash": d.sheet_hash},
            "data_fingerprint": d.data_fingerprint,
            "verdict": d.verdict,
            "failing": [scrub_paths(f) for f in d.failing],
            "legs": {k: v["status"] for k, v in d.legs.items()},
            "criteria": d.criteria,
            "workers": workers,
            "not_enough_data": not_enough,
            "degraded_reasons": degraded,
            "ledger": {**d.ledger, "dir": _ledger_shown(args.ledger, base)},
            "timings": d.timings,
        }
    )
    if d.verdict == "suspect":
        raise QuantLabError("dryrun_suspect", "the dry run is suspect: " + "; ".join(d.failing))
    return _report_degraded(
        result.decision, "the run's decision", result.net_leg, degraded_ok=args.degraded_ok
    )


def _backtest_validate(args: argparse.Namespace) -> int:
    """``validate_sheet`` as JSON on stdout (paths scrubbed); with errors, then ``[sheet_invalid]``."""
    ledger = args.ledger if args.ledger is False else resolve_ledger(args.ledger)  # a missing ledger is empty
    v = validate_sheet(args.sheet, confirmatory=args.confirmatory, ledger=ledger)
    print(scrub_paths(json.dumps(v.to_dict(), indent=2, sort_keys=True, allow_nan=False, default=str)))
    if not v.ok:
        codes = sorted({p.code for p in v.errors})
        err = QuantLabError("sheet_invalid", f"the sheet has {len(v.errors)} error(s): {codes}")
        err.problems = tuple(v.errors)  # the stderr object lists them, as for a sheet that does not parse
        raise err
    return EXIT_OK


def _backtest_explain(args: argparse.Namespace) -> int:
    """``explain_sheet`` as JSON with the sheet's id and hash, or (``--text``) its text alone; ``--with-data``
    builds the sheet's sources (paths relative to the sheet) so the text states the period's mean cash rate."""
    sheet = load_sheet(args.sheet)
    catalog = build_sheet_catalog(sheet, Path(args.sheet).parent) if args.with_data else None
    ex = explain_sheet(sheet, catalog=catalog)
    if args.text:
        sys.stdout.write(ex.text)
    else:
        h, note = sheet_hash_status(sheet)
        head = {"id": sheet.id, "sheet_hash": h} | ({} if note is None else {"sheet_hash_note": note})
        _print_json({"sheet": head, **ex.to_dict()})
    return EXIT_OK


def _usual_ledger() -> bool:
    """``QUANT_LAB_LEDGER_IS_HOME=1``: the ledger this machine is told to use is its usual one."""
    return os.environ.get("QUANT_LAB_LEDGER_IS_HOME") == "1"


def _backtest_recap(args: argparse.Namespace) -> int:
    """The recap of a sheet beside its frozen data, or (``--data``) of a draft: completed, written in that folder and
    named on stderr (Markdown) or in ``sheet_file`` (JSON). It runs nothing."""
    if args.data is None:
        sheet, frozen, name = load_sheet(args.sheet), load_frozen(args.sheet.parent), args.sheet.name
    else:
        frozen, draft = load_frozen(args.data), load_sheet_raw(args.sheet)
        if not isinstance(draft, dict) or not isinstance(draft.get("id"), str):
            raise QuantLabError(
                "draft_incomplete", "give the idea a name: id is missing (keep it for its versions)"
            )
        sheet = complete(draft, frozen, idea_id=draft["id"])
    said = recap(sheet, frozen, ledger=args.ledger, usual_ledger=_usual_ledger())
    if args.data is not None:
        name = write_sheet(sheet, frozen).name
    if args.format == "json":
        _print_json({"sheet_file": name, **said.to_dict()})
    else:
        sys.stdout.write(said.to_markdown())
        print(f"{PROG}: sheet to run after a yes: {name}, in the data folder", file=sys.stderr)
    return EXIT_OK


def _backtest_answer(args: argparse.Namespace) -> int:
    said = short_answer(args.dir, usual_ledger=_usual_ledger())
    if args.format == "md":
        sys.stdout.write(answer_markdown(said))
    else:
        _print_json(said)
    return EXIT_OK


def _backtest_status(args: argparse.Namespace) -> int:
    """``observed_status`` as JSON; exit 1 when the run failed (an interrupted run included), else 0, so a
    client polling a run reads the outcome from the exit code."""
    body = observed_status(args.dir)
    _print_json(body)
    return EXIT_ERROR if body["state"] == "failed" else EXIT_OK


def _backtest_show(args: argparse.Namespace) -> int:
    ledger = "off" if args.ledger is False else args.ledger
    _print_json(read_result(args.dir, ledger=ledger).to_dict())
    return EXIT_OK


def _backtest_journal_check(args: argparse.Namespace) -> int:
    if args.sheet is not None and not args.with_data:
        raise QuantLabError("usage", "--sheet goes with --with-data")
    try:
        check = check_journal(args.dir, sheet_path=args.sheet, with_data=args.with_data)
    except QuantLabError as e:
        if e.code != "bad_journal":
            raise
        body = {
            "ok": False,
            "with_data": args.with_data,
            "n_lines": None,
            "last_hash": None,
            "checks": {UNREADABLE_CHECK: {"ok": False, "detail": scrub_paths(str(e))}},
            "failed": [UNREADABLE_CHECK],
        }
    else:
        body = {
            "ok": check.ok,
            "with_data": args.with_data,
            "n_lines": check.n_lines,
            "last_hash": check.last_hash,
            "checks": {k: v.model_dump(mode="json") for k, v in sorted(check.checks.items())},
            "failed": sorted(k for k, v in check.checks.items() if not v.ok),
        }
    _print_json(body)
    if not body["ok"]:
        raise QuantLabError("journal_check_failed", f"the journal fails {body['failed']}")
    return EXIT_OK


def _backtest_report(args: argparse.Namespace) -> int:
    from quant_lab.report.backtest import write_backtest_report_summary

    formats = ("md", "html") if args.format == "both" else (args.format,)
    body = write_backtest_report_summary(args.dir, args.out, formats)
    body["missing"] = {k: scrub_paths(v) for k, v in body["missing"].items()}
    _print_json(body)
    return EXIT_OK


def _json_errors(fn, unexpected: str | None = None):
    """A backtest command: an error also prints ``{code, message, problems}`` as JSON on stderr (after the
    coded line ``main`` prints), absolute paths replaced by ``<path>``. With ``unexpected``, an exception that
    is not a ``QuantLabError`` becomes ``[<unexpected>] <type>: <message>``, its paths scrubbed."""

    def wrapped(args: argparse.Namespace) -> int:
        try:
            try:
                return fn(args)
            except Exception as e:
                if unexpected is None or isinstance(e, QuantLabError):
                    raise
                raise QuantLabError(unexpected, scrub_paths(f"{type(e).__name__}: {e}")) from e
        except QuantLabError as e:
            problems = [
                dataclasses.asdict(p) for p in getattr(e, "problems", ()) if dataclasses.is_dataclass(p)
            ]
            body = {"code": e.code, "message": e.message, "problems": problems}
            e.json_detail = scrub_paths(json.dumps(body, indent=2, sort_keys=True, default=str))
            e.coded_line = scrub_paths(str(e))
            raise

    return wrapped


# --- the parser ------------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    p = _Parser(
        prog=PROG, description="Point-in-time tests of whether dated text tells markets something new."
    )
    sub = p.add_subparsers(dest="command", required=True, parser_class=_Parser, metavar="COMMAND")

    def draws(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--draws",
            type=int,
            default=MIN_CONFIRMATORY_NULL_DRAWS,
            help=f"random-text null draws (default {MIN_CONFIRMATORY_NULL_DRAWS})",
        )

    sources = sub.add_parser("sources", help="check the study's sources").add_subparsers(
        dest="action", required=True, parser_class=_Parser
    )
    sp = sources.add_parser("check", help="validate sources and their point-in-time reads")
    sp.add_argument("study", type=Path)
    sp.set_defaults(fn=_sources_check)

    snap = sub.add_parser("snapshot", help="data snapshot manifest").add_subparsers(
        dest="action", required=True, parser_class=_Parser
    )
    for name, fn in (("create", _snapshot_create), ("verify", _snapshot_verify)):
        sp = snap.add_parser(name, help=f"{name} the snapshot of the study's sources")
        sp.add_argument("study", type=Path)
        sp.add_argument("--snapshot", type=Path, default=None, help="snapshot folder (default: snapshot/)")
        sp.set_defaults(fn=fn)

    sp = sub.add_parser("embed", help="embed a text source with an encoder card (extra [embed])")
    sp.add_argument("study", type=Path)
    sp.add_argument("--source", required=True)
    sp.add_argument("--card", type=Path, required=True)
    sp.add_argument("--out", type=Path, required=True)
    sp.add_argument("--device", default="cpu")
    sp.add_argument("--batch-size", type=int, default=32)
    sp.add_argument("--role", default="document")
    sp.set_defaults(fn=_embed)

    sp = sub.add_parser("dryrun", help="random-text dry run; writes dryrun.json")
    sp.add_argument("study", type=Path)
    sp.add_argument("--out", type=Path, default=None, help="output folder (default: dryrun/)")
    sp.add_argument("--workers", type=int, default=1)
    draws(sp)
    sp.set_defaults(fn=_dryrun)

    sp = sub.add_parser("run", help="exploratory run, or gated confirmatory run of a pre-registration")
    sp.add_argument("study", type=Path)
    sp.add_argument("--confirmatory", action="store_true")
    sp.add_argument(
        "--allow-unpushed", action="store_true", help="label confirmatory-local instead of refusing"
    )
    sp.add_argument("--out", type=Path, default=None)
    sp.add_argument("--snapshot", type=Path, default=None, help="snapshot folder (default: snapshot/)")
    sp.add_argument("--dryrun", type=Path, default=None, help="dry-run file (default: dryrun/dryrun.json)")
    sp.add_argument("--workers", type=int, default=1)
    draws(sp)
    sp.set_defaults(fn=_run)

    sp = sub.add_parser("null", help="random-text null of every test (resumable)")
    sp.add_argument("study", type=Path)
    sp.add_argument("--out", type=Path, default=None)
    sp.add_argument("--workers", type=int, default=1)
    draws(sp)
    sp.set_defaults(fn=_null)

    pre = sub.add_parser("prereg", help="pre-registration tools").add_subparsers(
        dest="action", required=True, parser_class=_Parser
    )
    sp = pre.add_parser("check", help="the confirmatory gate, without running")
    sp.add_argument("prereg", type=Path)
    sp.add_argument("--snapshot", type=Path, default=None)
    sp.add_argument("--dryrun", type=Path, default=None)
    sp.add_argument("--allow-unpushed", action="store_true")
    draws(sp)
    sp.set_defaults(fn=_prereg_check)
    sp = pre.add_parser("hash", help="the pre-registration's analysis hash")
    sp.add_argument("prereg", type=Path)
    sp.set_defaults(fn=_prereg_hash)

    sp = sub.add_parser(
        "report", help="academic report of a result; 'report lint FILE [--plain]' lints prose"
    )
    sp.add_argument("result", type=Path)
    sp.add_argument("--narrative", type=Path, default=None)
    sp.add_argument("--out", type=Path, default=None, help="output folder (default: the result's)")
    sp.set_defaults(fn=_report)

    sp = sub.add_parser("power", help="power planning (Fisher z)")
    sp.add_argument("--effect", type=float, default=None, help="assumed correlation")
    sp.add_argument("--n", type=int, default=None)
    sp.add_argument("--target", type=float, default=None, help="target power: prints the n required")
    sp.add_argument("--controls", type=int, default=0)
    sp.add_argument("--alpha", type=float, default=0.05)
    sp.add_argument("--two-sided", action="store_true")
    sp.add_argument("--prereg", type=Path, default=None)
    sp.set_defaults(fn=_power)

    sp = sub.add_parser(
        "schema", help="JSON schemas of the study, pre-registration, result and strategy backtest files"
    )
    sp.add_argument("which", nargs="?", choices=["study", "prereg", "result", "strategy"])
    sp.set_defaults(fn=_schema)

    gr = sub.add_parser("graph-rule", help="graph rule tools").add_subparsers(
        dest="action", required=True, parser_class=_Parser
    )
    sp = gr.add_parser("compare", help="compare graph rules on stability and structure")
    sp.add_argument("vectors", type=Path, nargs="+", help="embedding set folders or .npy arrays")
    sp.add_argument(
        "--rule",
        action="append",
        required=True,
        help='a GraphRule as JSON, e.g. {"rule": "quantile", "q": 0.97}; repeat for each rule',
    )
    sp.add_argument("--draws", type=int, default=20, help="subsamples per set (B)")
    sp.add_argument("--frac", type=float, default=0.8)
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(fn=_compare)

    data = sub.add_parser("data", help="price data for a backtest").add_subparsers(
        dest="action", required=True, parser_class=_Parser
    )
    sp = data.add_parser(
        "freeze",
        help="find prices, write them once into a folder a sheet can read, and print the coverage; exit 3 when an "
        "instrument is missing",
    )
    sp.add_argument(
        "--out", type=Path, required=True, help="the folder to write (prices.parquet, freeze.json)"
    )
    sp.add_argument("--file", type=Path, default=None, help="your own prices, .csv or .parquet")
    sp.add_argument(
        "--instruments",
        type=_names_arg,
        default=None,
        help="comma-separated names (SPY,QQQ); with --file, the ones to keep, or the name of the file's only one",
    )
    sp.add_argument(
        "--mode", choices=("auto", "store", "live"), default=None, help="where to read (default: auto)"
    )
    sp.add_argument("--start", type=_day_arg, default=None, help="first day; with --file, default: all")
    sp.add_argument("--end", type=_day_arg, default=None, help="last day; with --file, default: all")
    sp.add_argument(
        "--columns", type=_column_arg, nargs="+", default=None, metavar="NAME=COLUMN",
        help="with --file, the file's own column names (close=Dernier date=Date)",
    )  # fmt: skip
    sp.add_argument("--currency", default=None, help="with --file without a currency column (default: USD)")
    sp.add_argument("--calendar", default=None, help="with --file, the trading calendar (default: XNYS)")
    sp.add_argument(
        "--trust-splits",
        action="store_true",
        help="with --file, take a split as written though its closes deny it",
    )
    sp.set_defaults(fn=_json_errors(_data_freeze, unexpected="freeze_failed"))

    sp = sub.add_parser("guide", help="the guides for language-model clients (how to ask, show and offer)")
    sp.add_argument(
        "--topic",
        choices=sorted(GUIDES),
        default="results",
        help="idea: from an idea to a test; results: what to say of a result (default)",
    )
    sp.set_defaults(fn=_guide)

    bt = sub.add_parser(
        "backtest",
        help="strategy backtests: recap, run, answer, status, show, journal check, validate, explain, dryrun, report",
    ).add_subparsers(dest="action", required=True, parser_class=_Parser)

    def json_flag(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--json", action="store_true", help="accepted; the output is always JSON")

    def degraded_ok_flag(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--degraded-ok",
            action="store_true",
            help="exit 0 when the decision is degraded (not enough data, a bankruptcy), printing the reasons as "
            "warnings; a failed look-ahead test, journal check or suspect dry run still exits 1",
        )

    sp = bt.add_parser("run", help="run a strategy sheet into a run directory")
    sp.add_argument("sheet", type=Path)
    sp.add_argument(
        "--out",
        type=Path,
        default=None,
        help="run directory (default: runs/backtest/<sheet id>/ beside the sheet)",
    )
    sp.add_argument("--no-lookahead", action="store_true", help="skip the look-ahead test")
    sp.add_argument(
        "--ledger",
        type=_ledger_arg,
        default=None,
        metavar="PATH|off",
        help="search ledger directory, or 'off' to record nothing (default: QUANT_LAB_LEDGER, else "
        "~/.quant-lab/ledger/)",
    )
    sp.add_argument(
        "--workers",
        type=_workers_arg,
        default=None,
        metavar="N",
        help=f"processes for the look-ahead reruns and the null draws (default: min({DEFAULT_MAX_WORKERS}, the "
        "CPU count))",
    )
    sp.add_argument(
        "--null-estimate",
        action="store_true",
        help="time one null draw and print the null legs' run-time estimate (a sheet without null draws; "
        "never written to the result)",
    )
    degraded_ok_flag(sp)
    json_flag(sp)
    sp.set_defaults(fn=_json_errors(_backtest_run, unexpected="run_failed"))
    sp = bt.add_parser(
        "recap", help="what a sheet would run, in one page ending with a question; runs nothing"
    )
    sp.add_argument("sheet", type=Path, help="a sheet beside its frozen data, or a draft with --data")
    sp.add_argument(
        "--data", type=Path, default=None, metavar="DIR",
        help="a folder written by data freeze: complete the draft with the defaults and write the sheet there",
    )  # fmt: skip
    sp.add_argument("--format", choices=("md", "json"), default="md", help="default: md")
    sp.add_argument(
        "--ledger",
        type=_ledger_arg,
        default=None,
        metavar="PATH|off",
        help="search ledger the try number is counted in, or 'off' (default: QUANT_LAB_LEDGER, else "
        "~/.quant-lab/ledger/)",
    )
    sp.set_defaults(fn=_json_errors(_backtest_recap, unexpected="recap_failed"))
    sp = bt.add_parser("answer", help="the short answer of a completed run")
    sp.add_argument("dir", type=Path)
    sp.add_argument("--format", choices=("md", "json"), default="json", help="default: json")
    json_flag(sp)
    sp.set_defaults(fn=_json_errors(_backtest_answer, unexpected="answer_failed"))
    sp = bt.add_parser("status", help="the status file of a run directory; exit 1 when the run failed")
    sp.add_argument("dir", type=Path)
    json_flag(sp)
    sp.set_defaults(fn=_json_errors(_backtest_status))
    sp = bt.add_parser("show", help="a completed run's result read later, with the runs recorded since")
    sp.add_argument("dir", type=Path)
    sp.add_argument(
        "--ledger",
        type=_ledger_arg,
        default=None,
        metavar="PATH|off",
        help="search ledger to read, or 'off' to read none (default: QUANT_LAB_LEDGER, else ~/.quant-lab/ledger/)",
    )
    json_flag(sp)
    sp.set_defaults(fn=_json_errors(_backtest_show, unexpected="show_failed"))
    journal = bt.add_parser("journal", help="journal tools").add_subparsers(
        dest="journal_action", required=True, parser_class=_Parser
    )
    sp = journal.add_parser("check", help="check a run directory's journal")
    sp.add_argument("dir", type=Path)
    sp.add_argument("--with-data", action="store_true", help="re-derive growths and fills from the data")
    sp.add_argument("--sheet", type=Path, default=None, help="the run's sheet (with --with-data)")
    json_flag(sp)
    sp.set_defaults(fn=_json_errors(_backtest_journal_check))
    sp = bt.add_parser("validate", help="a sheet's errors, warnings and open questions; exit 1 on errors")
    sp.add_argument("sheet", type=Path)
    sp.add_argument("--confirmatory", action="store_true", help="add what a confirmatory run will require")
    sp.add_argument(
        "--ledger",
        type=_ledger_arg,
        default=None,
        metavar="PATH|off",
        help="search ledger whose variants count as tries in can_conclude, or 'off' to read none (one try; "
        "default: QUANT_LAB_LEDGER, else ~/.quant-lab/ledger/)",
    )
    json_flag(sp)
    sp.set_defaults(fn=_json_errors(_backtest_validate, unexpected="validate_failed"))
    sp = bt.add_parser("explain", help="a sheet restated in plain language")
    sp.add_argument("sheet", type=Path)
    fmt = sp.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="the default: JSON with the text and its sections")
    fmt.add_argument("--text", action="store_true", help="print the plain text alone")
    sp.add_argument(
        "--with-data",
        action="store_true",
        help="read the sheet's sources to state the period's mean cash rate",
    )
    sp.set_defaults(fn=_json_errors(_backtest_explain, unexpected="explain_failed"))
    sp = bt.add_parser("dryrun", help="the dry run of a sheet; writes dryrun.json; exit 1 when suspect")
    sp.add_argument("sheet", type=Path)
    sp.add_argument(
        "--out", type=Path, default=None, help="dry-run directory (default: runs/dryrun/<sheet id>/)"
    )
    sp.add_argument(
        "--workers",
        type=_workers_arg,
        default=None,
        metavar="N",
        help=f"processes for the look-ahead reruns and the null draws (default: min({DEFAULT_MAX_WORKERS}, the "
        "CPU count))",
    )
    sp.add_argument(
        "--ledger",
        type=_ledger_arg,
        default=None,
        metavar="PATH|off",
        help="search ledger of the real run, or 'off' to record nothing (default: QUANT_LAB_LEDGER, else "
        "~/.quant-lab/ledger/)",
    )
    degraded_ok_flag(sp)
    json_flag(sp)
    sp.set_defaults(fn=_json_errors(_backtest_dryrun, unexpected="dryrun_failed"))
    sp = bt.add_parser("report", help="the Markdown and HTML report of a completed run directory")
    sp.add_argument("dir", type=Path)
    sp.add_argument("--out", type=Path, default=None, help="output directory (default: the run directory)")
    sp.add_argument("--format", choices=("md", "html", "both"), default="both", help="default: both")
    json_flag(sp)
    sp.set_defaults(fn=_json_errors(_backtest_report, unexpected="report_failed"))
    return p


def _lint_parser() -> argparse.ArgumentParser:
    p = _Parser(
        prog=f"{PROG} report lint",
        description="Lint prose: hand-typed numbers, and jargon in plain-language parts.",
    )
    p.add_argument("file", type=Path)
    p.add_argument("--plain", action="store_true", help="lint the whole file as a plain-language section")
    p.set_defaults(fn=_report_lint)
    return p


def main(argv: list[str] | None = None) -> int:
    """Run the command; returns the exit code (see the module documentation)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        lint = argv[:2] == ["report", "lint"]
        args = _lint_parser().parse_args(argv[2:]) if lint else _parser().parse_args(argv)
        return args.fn(args)
    except SystemExit as e:  # --help
        return int(e.code or 0) if isinstance(e.code, int | None) else EXIT_ERROR
    except QuantLabError as e:
        print(f"{PROG}: {getattr(e, 'coded_line', None) or e}", file=sys.stderr)
        detail = getattr(e, "json_detail", None)
        if detail is not None:
            print(detail, file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
