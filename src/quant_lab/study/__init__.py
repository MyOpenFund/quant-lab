"""Studies: the declarative spec, its validator, the runner and the result schema (spec §5.10–§5.12)."""

from quant_lab.study.result import PlainBox, Result, TestRecord
from quant_lab.study.runner import run_study
from quant_lab.study.spec import StudySpec, analysis_hash, load_study
from quant_lab.study.validate import Problem, validate_study

__all__ = [
    "PlainBox",
    "Problem",
    "Result",
    "StudySpec",
    "TestRecord",
    "analysis_hash",
    "load_study",
    "run_study",
    "validate_study",
]
