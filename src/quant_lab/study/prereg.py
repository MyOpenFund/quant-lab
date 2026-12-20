"""The pre-registration: a YAML file, schema ``quant-lab/prereg/v1``.

A pre-registration names a study and adds what the study alone does not fix: the decision rule, the power
assumptions and an optional prospective arm. Fields (unknown keys refused at every level):

- ``schema`` (``"quant-lab/prereg/v1"``);
- ``study``: the study YAML file, a **relative** path from the pre-registration's folder (an absolute
  path, or one starting with ``~``, is ``[bad_prereg]``: it would tie the registration to one host);
- ``decision_rule``: ``{analytic_alpha, null_alpha, bh_q}`` (register: 0.05, 0.05, 0.10);
- ``power``: ``{assumed_effect, expected_n}``: the assumed effect (a correlation in (-1, 1) without 0)
  and the expected number of analysed rows. The dry run compares the executed sample with
  ``expected_n`` (``dry_run(..., expected_n=...)``);
- ``prospective``: ``{enabled}`` (default false). When enabled, the gate requires every event of the
  sample to become known strictly after the registration commit and labels the run ``prospective``;
- ``id`` and ``description``: optional prose, not hashed.

``load_prereg(path)`` reads the file (``yaml.safe_load``), validates it (any error is ``[bad_prereg]``),
loads the study with ``load_study`` and binds it. ``Prereg.analysis_hash`` is the sha256 of the canonical
JSON (sorted keys, no spaces, UTF-8) of ``{"study": <the study's analysis hash>, "decision_rule": ...,
"power": ..., "prospective": ...}``; reading it before a study is bound is ``[prereg_unbound]``.

**Which decision rule runs.** The pre-registration's. A study that sets its own ``decision_rule``
explicitly (the key present in its file) must set the same values, otherwise ``[decision_rule_conflict]``
at load time: two declared rules would leave the reader guessing which one decided. A study that does not
set one carries the register defaults, which are replaced by the pre-registration's in
``Prereg.study_for_run()``. The study's own analysis hash (the one the dry run records) is always computed
on the study file as written.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator

from quant_lab.errors import QuantLabError
from quant_lab.study.spec import DecisionRuleSpec, StudySpec, analysis_hash, load_study

__all__ = ["PREREG_SCHEMA", "PowerSpec", "Prereg", "ProspectiveSpec", "load_prereg"]

PREREG_SCHEMA = "quant-lab/prereg/v1"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class PowerSpec(_Strict):
    assumed_effect: float
    expected_n: int = Field(ge=1)

    @field_validator("assumed_effect")
    @classmethod
    def _effect(cls, v: float) -> float:
        if not (math.isfinite(v) and 0.0 < abs(v) < 1.0):
            raise ValueError("assumed_effect is a correlation in (-1, 1) without 0")
        return v


class ProspectiveSpec(_Strict):
    enabled: bool = False


def _is_absolute(path: str) -> bool:
    return PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute() or path.startswith("~")


class Prereg(_Strict):
    """A pre-registration; see the module documentation."""

    schema_: Literal["quant-lab/prereg/v1"] = Field(alias="schema")
    id: str | None = None
    description: str | None = None
    study: str = Field(min_length=1)
    decision_rule: DecisionRuleSpec = Field(default_factory=DecisionRuleSpec)
    power: PowerSpec
    prospective: ProspectiveSpec = Field(default_factory=ProspectiveSpec)

    _spec: StudySpec | None = PrivateAttr(default=None)

    @field_validator("study")
    @classmethod
    def _relative(cls, v: str) -> str:
        if _is_absolute(v):
            raise ValueError("study must be a path relative to the pre-registration's folder")
        return v

    def bind(self, spec: StudySpec) -> Prereg:
        """A copy bound to ``spec`` (the study this pre-registration names), after the rule check."""
        if not isinstance(spec, StudySpec):
            raise QuantLabError("bad_prereg", f"bind needs a StudySpec, got {type(spec).__name__}")
        if "decision_rule" in spec.model_fields_set and spec.decision_rule != self.decision_rule:
            raise QuantLabError(
                "decision_rule_conflict",
                f"the study declares the decision rule {spec.decision_rule.model_dump()} and the "
                f"pre-registration {self.decision_rule.model_dump()}; the pre-registration's runs, so remove "
                "the study's or make them equal",
            )
        out = self.model_copy()
        out._spec = spec
        return out

    @property
    def study_spec(self) -> StudySpec:
        if self._spec is None:
            raise QuantLabError(
                "prereg_unbound", "no study is bound to this pre-registration (use load_prereg)"
            )
        return self._spec

    def study_for_run(self) -> StudySpec:
        """The bound study with the pre-registration's decision rule (the rule that runs)."""
        return self.study_spec.model_copy(update={"decision_rule": self.decision_rule})

    def canonical(self) -> dict[str, Any]:
        """The blocks the analysis hash covers."""
        return {
            "study": analysis_hash(self.study_spec),
            "decision_rule": self.decision_rule.model_dump(mode="json"),
            "power": self.power.model_dump(mode="json"),
            "prospective": self.prospective.model_dump(mode="json"),
        }

    @property
    def analysis_hash(self) -> str:
        text = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_prereg(path: str | Path) -> Prereg:
    """Read and validate a pre-registration file without loading its study."""
    p = Path(path)
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise QuantLabError(
            "bad_prereg", f"cannot read pre-registration {p.name!r}: {type(e).__name__}"
        ) from None
    if not isinstance(raw, dict):
        raise QuantLabError("bad_prereg", f"pre-registration {p.name!r} is not a mapping")
    try:
        return Prereg.model_validate(raw)
    except ValidationError as e:
        lines = [f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()]
        raise QuantLabError("bad_prereg", f"pre-registration {p.name!r}: " + "; ".join(lines)) from None


def study_path(prereg_path: str | Path, prereg: Prereg) -> Path:
    """The study file a pre-registration names, resolved from the pre-registration's folder."""
    return Path(prereg_path).parent / prereg.study


def load_prereg(path: str | Path) -> Prereg:
    """Read a pre-registration, load the study it names and bind it (see the module documentation)."""
    pr = read_prereg(path)
    return pr.bind(load_study(study_path(path, pr)))
