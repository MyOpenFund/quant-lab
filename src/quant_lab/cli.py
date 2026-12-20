"""The ``quant-lab`` command.

Exit codes: ``0`` ok; ``1`` an error, a refusal (a gate refusal, a validation problem, a suspect dry run,
a lint finding) or a usage error, with ``quant-lab: [code] message`` on stderr; ``3`` degraded data: the
run finished and wrote its result, but its plain answer is ``not enough data`` (a primary test without
a decision or an estimate, too few events or periods after an encoder's cutoff for inference, power
below the floor at the declared effect, or too many skipped periods). A missing power computation alone
is not degraded data (panel methods have none): the report lists it under limitations.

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
- ``schema [study|prereg|result]``: the JSON schemas, each with its name as ``$id``;
- ``graph-rule compare VECTORS... --rule JSON ...``: ``compare_rules`` on each vector set (an embedding
  set directory or a ``.npy`` array) and, per rule, the aggregation over the sets: the median, minimum
  and maximum of ``edge_jaccard`` (sets where it is NaN are left out and counted in ``jaccard_nan_sets``)
  and the mean of the structure columns (``giant_share``, ``isolates_share``, ``components_per_100``) and
  the count of sets whose rule fell back.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import yaml

from quant_lab.data.snapshot import create_snapshot, read_snapshot, verify_snapshot
from quant_lab.encode.cards import EncoderCard
from quant_lab.encode.embed import SentenceTransformerEncoder, embed
from quant_lab.encode.store import load_embedding_set, save_embedding_set
from quant_lab.errors import QuantLabError
from quant_lab.graph.build import compare_rules
from quant_lab.graph.rule import GraphRule
from quant_lab.pit.view import PointInTimeView
from quant_lab.report import lint_markdown, lint_narrative, write_report
from quant_lab.sources.base import EventSource, MarketSource, TextSource, VectorSource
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
    if args.which:
        _print_json(schemas[f"quant-lab/{args.which}/v1"])
    else:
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

    sp = sub.add_parser("schema", help="JSON schemas of the study, pre-registration and result files")
    sp.add_argument("which", nargs="?", choices=["study", "prereg", "result"])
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
        print(f"{PROG}: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
