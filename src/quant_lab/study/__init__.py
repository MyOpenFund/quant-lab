"""Studies: the declarative spec, the catalog it describes, its validator, the runner, the result schema,
the dry run, the pre-registration, the confirmatory gate and the gated confirmatory run."""

from quant_lab.study.catalog import build_catalog
from quant_lab.study.confirm import run_confirmatory
from quant_lab.study.dryrun import DryRunResult, dry_run, dry_run_prereg
from quant_lab.study.gate import LIMITS, GateResult, check_gate
from quant_lab.study.prereg import Prereg, load_prereg
from quant_lab.study.result import PlainBox, Result, TestRecord, load_result
from quant_lab.study.runner import run_study
from quant_lab.study.spec import StudySpec, analysis_hash, load_study
from quant_lab.study.validate import Problem, validate_study

__all__ = [
    "LIMITS",
    "DryRunResult",
    "GateResult",
    "PlainBox",
    "Prereg",
    "Problem",
    "Result",
    "StudySpec",
    "TestRecord",
    "analysis_hash",
    "build_catalog",
    "check_gate",
    "dry_run",
    "dry_run_prereg",
    "load_prereg",
    "load_result",
    "load_study",
    "run_confirmatory",
    "run_study",
    "validate_study",
]
