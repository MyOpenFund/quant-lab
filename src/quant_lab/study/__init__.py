"""Studies: the declarative spec, its validator, the runner, the result schema, the dry run, the
pre-registration and the confirmatory gate (spec §5.10–§5.12)."""

from quant_lab.study.dryrun import DryRunResult, dry_run, dry_run_prereg
from quant_lab.study.gate import LIMITS, GateResult, check_gate
from quant_lab.study.prereg import Prereg, load_prereg
from quant_lab.study.result import PlainBox, Result, TestRecord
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
    "check_gate",
    "dry_run",
    "dry_run_prereg",
    "load_prereg",
    "load_study",
    "run_study",
    "validate_study",
]
