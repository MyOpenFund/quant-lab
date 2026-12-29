"""The strategy sheet ``quant-lab/strategy/v1``: one declarative YAML file per strategy variant.

``parse_sheet(raw)`` resolves ``${ENV}`` in source ``config`` blocks only (an unset variable is
``[missing_env]``) and validates; every refusal is a ``SheetError`` (``[bad_sheet]``) carrying
``problems``: ``SheetProblem(path, code, message, fix)``, one per field, so a client (the MCP, an LLM)
can say which key to change and how. Features of a later version are refused with code
``not_yet_supported``.

``sheet_hash`` identifies a variant: the sha256 of the canonical JSON (sorted keys, no spaces, UTF-8) of
the sheet with its defaults filled, without ``label``, ``description`` and every source's ``config`` (so a
host path never identifies a variant; the data fingerprint identifies the data). ``booking_hash`` covers
only the blocks that decide the booked event stream (period, sources, instruments, cash, universe,
schedule, execution). ``variant_hash`` is what makes the search ledger count another trial: the sheet's
non-default leaves, without the evaluation fields that only change a result's precision or display
(``VARIANT_HASH_EXCLUDED``), bound to ``VARIANT_REVISION``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    StringConstraints,
    Tag,
    ValidationError,
    WithJsonSchema,
    model_validator,
)
from pydantic_core import PydanticCustomError

from quant_lab.errors import QuantLabError
from quant_lab.sources.registry import Catalog
from quant_lab.study.catalog import build_sources
from quant_lab.study.spec import SourceSpec, resolve_env

__all__ = [
    "COMMON_DATES_FLOOR",
    "EW_EXPOSURE_MAX",
    "FAMILY_WHOLE_LEDGER",
    "SHEET_EXAMPLES",
    "STRATEGY_SCHEMA",
    "VARIANT_HASH_EXCLUDED",
    "VARIANT_REVISION",
    "BriefSpec",
    "EqualWeightSpec",
    "NetLegSpec",
    "SearchSpec",
    "SheetError",
    "SheetProblem",
    "StrategySheet",
    "TimeShiftSpec",
    "booking_hash",
    "build_sheet_catalog",
    "canonical_sheet",
    "collect_sheet",
    "counts_as_try",
    "effective_useful_gain",
    "load_sheet",
    "load_sheet_raw",
    "non_default_leaves",
    "parse_sheet",
    "raised_useful_gain",
    "sheet_hash",
    "sheet_hash_status",
    "variant_fields",
    "variant_hash",
    "verified_sheet_hash",
]

STRATEGY_SCHEMA = "quant-lab/strategy/v1"

FAMILY_WHOLE_LEDGER = "*"
"""The ``family`` value that counts the whole search ledger (``family: null`` follows the family default)."""
Name = Annotated[str, Field(min_length=1)]
HHMM_PATTERN = r"^([01]\d|2[0-3]):[0-5]\d$"
HHMM = Annotated[str, Field(pattern=HHMM_PATTERN)]


def _time_or_close(v: Any) -> Any:
    if v == "close" or (isinstance(v, str) and re.fullmatch(HHMM_PATTERN, v)):
        return v
    raise PydanticCustomError(
        "time_or_close", "use close or a quoted HH:MM (00:00 to 23:59), got {value!r}", {"value": v}
    )


TimeOrClose = Annotated[
    str,
    BeforeValidator(_time_or_close),
    WithJsonSchema({"anyOf": [{"const": "close"}, {"type": "string", "pattern": HHMM_PATTERN}]}),
]
"""``close`` or a local ``HH:MM``: one problem for a mistyped value, whichever form was meant."""
UTCDatetime = Annotated[AwareDatetime, AfterValidator(lambda d: d.astimezone(UTC))]
"""Aware datetimes are normalised to UTC, so the hash does not depend on the offset written."""


def _number_to_str(v: Any) -> Any:
    return str(v) if isinstance(v, int | float) and not isinstance(v, bool) else v


def _bool_to_on_off(v: Any) -> Any:
    return ("on" if v else "off") if isinstance(v, bool) else v  # YAML reads a bare on / off as a bool


MARGIN_MAX_MINUTES = 720
"""[OURS] The largest ``schedule.close_margin``: half a day, so a decision stays on its session's evening."""


def _false_to_off(v: Any) -> Any:
    return "off" if v is False else v  # YAML reads a bare off as false; a bare on (true) stays refused


Version = Annotated[str, BeforeValidator(_number_to_str), Field(min_length=1)]
OnOff = Annotated[Literal["on", "off"], BeforeValidator(_bool_to_on_off)]


@dataclass(frozen=True)
class SheetProblem:
    """One refusal: the dotted ``path`` of the field, a ``code``, a message and, when known, the ``fix``."""

    path: str
    code: str
    message: str
    fix: str | None = None


class SheetError(QuantLabError):
    """``[bad_sheet]`` with the list of ``problems``."""

    def __init__(self, problems: list[SheetProblem] | tuple[SheetProblem, ...], where: str = "sheet") -> None:
        self.problems = tuple(problems)
        text = "; ".join(f"{p.path or '(sheet)'}: {p.message}" for p in self.problems)
        super().__init__("bad_sheet", f"{where}: {text}")

    def __reduce__(self):
        return (type(self), (self.problems,))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True, allow_inf_nan=False)


# --- blocks -------------------------------------------------------------------------------------------------
# Every field carries a description (and, where it helps, examples) for ``quant-lab schema strategy``; neither
# enters ``model_dump``, so no hash depends on them.


class SheetSource(SourceSpec):
    """A phase 1 source: a connector ``kind`` and ``name`` and its ``config``."""

    kind: Name = Field(description="The connector kind, as in a study (e.g. files).", examples=["files"])
    name: Name = Field(
        description="The connector's name within its kind (e.g. series, documents).", examples=["series"]
    )
    config: dict[str, Any] = Field(
        default_factory=dict,
        description="The connector's configuration (paths relative to the sheet's folder); ${ENV} placeholders "
        "are allowed here only. Not part of the sheet hash.",
        examples=[{"path": "data/series.csv"}],
    )


class PeriodSpec(_Strict):
    """The decisions' range and the instant the data is read as of."""

    start: date = Field(description="The first decision date (ISO date).", examples=["2015-01-01"])
    end: date = Field(description="The last decision date (ISO date).", examples=["2019-12-31"])
    as_of: UTCDatetime = Field(
        description="The instant the catalog is read as of (aware datetime, stored in UTC): nothing known later "
        "is read, and booking runs on to it.",
        examples=["2020-01-31T00:00:00Z"],
    )

    @model_validator(mode="after")
    def _order(self) -> PeriodSpec:
        if self.start > self.end:
            raise ValueError("start must not be after end")
        return self


class _ClassCommon(_Strict):
    source: Name = Field(description="The declared source the class reads.", examples=["mkt"])
    currency: Name = Field(description="The class's currency (one currency per sheet).", examples=["USD"])
    cost_bp: float | None = Field(
        default=None,
        ge=0.0,
        description="Trading cost in basis points of the traded value; none means no cost (disclosed no_costs).",
        examples=[5],
    )
    entities: list[Name] | None = Field(
        default=None,
        description="The entities the class admits; none admits every entity of its series.",
        examples=[["AAPL", "MSFT"]],
    )
    rebase_min_sessions: int = Field(
        default=20,
        ge=2,
        description="A series where one update rewrites at least this many past sessions by a common factor is "
        "refused as re-based.",
    )
    rebase_tolerance: float = Field(
        default=1e-6,
        gt=0.0,
        description="The relative tolerance of the common factor in the re-basing check.",
    )
    prices_stop_share: Annotated[
        Annotated[float, Field(gt=0.0, le=1.0)] | Literal["off"] | None, BeforeValidator(_false_to_off)
    ] = Field(
        default=None,
        description="This class's price-stop share (see universe.delisting.prices_stop_share): none uses the "
        "universe's, off disables the refusal for the class.",
    )
    resume_beyond_bound: Literal["new_instrument", "reverse"] = Field(
        default="new_instrument",
        description="A name that prints again after reuse_after_sessions without a price: a new instrument (a "
        "reused id: the delisting exit stands), or the old one resumed (the reversal is booked, as for a "
        "suspension; for sources whose ids are permanent).",
    )
    non_session_rows: Literal["refuse", "drop"] = Field(
        default="refuse",
        description="A close, level or return on a day that is not a session of the calendar: refused, or "
        "dropped and disclosed (a dividend or split there moves to the next session in both modes).",
    )


class PriceClass(_ClassCommon):
    """Raw closes with corporate actions; growths are total returns."""

    kind: Literal["price"] = Field(description="Raw closes plus dividends and splits.")
    close: Name = Field(description="The series id of the raw (never re-based) closes.", examples=["close"])
    dividends: Name | None = Field(
        default=None,
        description="The series id of cash dividends by ex-date; none counts no dividend.",
        examples=["dividends"],
    )
    splits: Name | None = Field(
        default=None, description="The series id of split factors by ex-date; none applies no split.",
        examples=["splits"],
    )  # fmt: skip
    dividend_basis: Literal["post_split", "pre_split"] = Field(
        default="post_split",
        description="post_split: a dividend is scaled by the splits between the mark and its ex-date; "
        "pre_split: it is taken as written.",
    )


class IndexClass(_ClassCommon):
    """A level never re-based; growths are level ratios."""

    kind: Literal["index"] = Field(description="An index level.")
    level: Name = Field(description="The series id of the level.", examples=["tr"])


class ReturnClass(_ClassCommon):
    """Producer returns; a growth is 1 + r."""

    kind: Literal["return"] = Field(description="Producer per-session returns.")
    returns: Name = Field(description="The series id of the returns (decimal).", examples=["returns"])


InstrumentClass = Annotated[PriceClass | IndexClass | ReturnClass, Field(discriminator="kind")]


RATE_MAX_AGE_DAYS = 220
"""The default of ``cash.rate.max_age_days`` [OURS]: a quarterly value dated the first day of its quarter is
replaced when the next quarter's is published, two quarters later (184 days at most) plus about five weeks."""

VOL_MIN_RETURNS = 20
"""The default fewest returns behind an ``inverse_vol`` weight [OURS]: a volatility on 20 returns has a standard
error of about 16 % (``1 / sqrt(2 (n - 1))``), on 2 returns about 70 %."""


class RateSpec(_Strict):
    """The annualised cash rate series."""

    source: Name = Field(description="The declared source of the rate.", examples=["mkt"])
    series_id: Name = Field(description="The rate's series id.", examples=["rate"])
    entity: Name | None = Field(default=None, description="The rate's entity in that series, if keyed.",
                                examples=["cash"])  # fmt: skip
    units: Literal["percent", "decimal"] = Field(
        default="percent",
        description="How the annualised rate is quoted: percent (5 = 5 %) or decimal (0.05).",
    )
    max_age_days: int = Field(
        default=RATE_MAX_AGE_DAYS,
        ge=1,
        description="A rate dated more than this many calendar days before a close is not used there: cash earns "
        "nothing (disclosed). The default lets a quarterly series through.",
    )


class CashSpec(_Strict):
    """Cash, financing and the starting equity."""

    rate: RateSpec | None = Field(
        default=None,
        description="The annualised rate cash earns (actual/365); none earns nothing (disclosed).",
    )
    short_borrow_bp: float = Field(
        default=25.0, ge=0.0, description="Basis points a year paid on the value of short positions."
    )
    financing_spread_bp: float = Field(
        default=50.0, ge=0.0, description="Basis points a year above the rate paid on negative cash."
    )
    initial_equity: float = Field(default=1.0, gt=0.0, description="The starting equity.")


class StaticUniverse(_Strict):
    """A fixed list of entities."""

    entities: list[Name] = Field(min_length=1, description="The entities, by permanent id.",
                                 examples=[["A", "B", "C"]])  # fmt: skip
    selected_at: UTCDatetime | None = Field(
        default=None,
        description="When the list was drawn up; without one on or before period.start the run discloses "
        "survivorship_static.",
        examples=["2014-12-31T00:00:00Z"],
    )


class MembersUniverse(_Strict):
    """A point-in-time membership series."""

    source: Name = Field(description="The declared source of the membership series.", examples=["mkt"])
    series_id: Name = Field(description="The membership series id.", examples=["members"])


class DelistingReturn(_Strict):
    """The return booked when a name is closed as delisted."""

    long: float = Field(default=-0.30, gt=-1.0, description="The return applied to a long position.")
    short: float = Field(default=0.0, gt=-1.0, description="The return applied to a short position.")


class TakeoverReturn(_Strict):
    """The return booked for a takeover whose own return was not measured."""

    long: float = Field(default=0.0, gt=-1.0, description="The return applied to a long position.")
    short: float = Field(default=0.0, gt=-1.0, description="The return applied to a short position.")


class ExitsSpec(_Strict):
    """A table saying why each share left the market, read only when an exit is booked."""

    source: Name = Field(
        description="The declared source of the table (kind files, name exits).", examples=["exits"]
    )
    match_sessions: int = Field(
        default=5, ge=0, description="How many sessions a row's exit_day may be from the last price for its "
        "reason to be used, at most stale_sessions; its measured return needs the exact day.",
    )  # fmt: skip
    takeover_return: TakeoverReturn = Field(
        default_factory=TakeoverReturn,
        description="The return booked for a takeover without a usable measured return (0: paid at the last price).",
    )
    unexplained_stops: Literal["refuse", "disclose"] = Field(
        default="refuse",
        description="Prices that stop without a matching row while a later price or row shows that the share had not "
        "left (missing prices, a suspension): the run is refused, or books delisting_return and names the shares.",
    )


class DelistingSpec(_Strict):
    """When a name that stops printing is closed, and at what return."""

    stale_sessions: int = Field(
        default=5, ge=1, description="Sessions without a price after which a name is closed as delisted."
    )
    delisting_return: DelistingReturn = Field(
        default_factory=DelistingReturn, description="The return booked at the delisting close."
    )
    prices_stop_share: float | None = Field(
        default=0.9, gt=0.0, le=1.0, description="When at least this share of a class's live names goes stale "
        "within a window of stale_sessions + 1 closes, the run is refused as a price file that stops (prices_stop); "
        "none books them as delistings.",
    )  # fmt: skip
    reuse_after_sessions: int = Field(
        default=60, ge=2, description="A name that prints again after at least this many sessions without a "
        "price is a new instrument (its id was reused); at least stale_sessions + 2.",
    )  # fmt: skip
    implausible_growth: float = Field(
        default=5.0, gt=1.0, description="A single booked growth above this factor, or below its inverse, with no "
        "split in its segment is disclosed (implausible_growth: a reused id, a missing split, a bad print).",
    )  # fmt: skip
    names_stopped_together: int = Field(
        default=3, ge=2, description="At least this many names of a class going stale with one last price on one "
        "close are disclosed (names_stopped_together: a file or a feed that stops for part of a class?).",
    )  # fmt: skip
    sparse_share: float = Field(
        default=0.9, gt=0.0, le=1.0, description="The share of a class's names printing sparsely that refuses the "
        "run (sparse_prints) when the class has no price-stop share (prices_stop_share none or off).",
    )  # fmt: skip
    exits: ExitsSpec | None = Field(
        default=None,
        description="A table of exits (takeover, move, failure, unknown) with their returns; none books every exit "
        "at delisting_return.",
    )


class UniverseSpec(_Strict):
    """Which names a decision may hold."""

    static: StaticUniverse | None = Field(default=None, description="A fixed list (exactly one of static and "
                                          "members).")  # fmt: skip
    members: MembersUniverse | None = Field(
        default=None, description="A point-in-time membership series (exactly one of static and members)."
    )
    min_size: int = Field(
        default=1, ge=1, description="A decision with fewer priced names is skipped and the holdings kept."
    )
    delisting: DelistingSpec = Field(default_factory=DelistingSpec, description="The delisting policy.")

    @model_validator(mode="after")
    def _one(self) -> UniverseSpec:
        if (self.static is None) == (self.members is None):
            raise ValueError("declare exactly one of static or members")
        return self


class ScheduleSpec(_Strict):
    """The decision dates and time."""

    calendar: Name = Field(default="XNYS", description="The trading calendar (one per sheet).",
                           examples=["XNYS"])  # fmt: skip
    daily: Literal[True] | None = Field(default=None, description="Decide at every session.")
    weekly: Literal["mon", "tue", "wed", "thu", "fri"] | None = Field(
        default=None, description="Decide on this weekday each week.", examples=["tue"]
    )
    monthly: Literal["first", "last"] | None = Field(
        default=None, description="Decide on the first or last session of each month."
    )
    roll: Literal["next", "previous"] = Field(
        default="next", description="Weekly only: a weekday that is not a session rolls to the next or the "
        "previous session.",
    )  # fmt: skip
    time: TimeOrClose = Field(
        default="close", description="The decision time: close (each session's close, early closes included, "
        "plus close_margin) or a local time of the calendar (HH:MM, quoted).",
        examples=["close", "16:00"],
    )  # fmt: skip
    close_margin: Count = Field(
        default=0, ge=0, le=MARGIN_MAX_MINUTES, description="Minutes after the close a time: close decision is taken (a close "
        "published within the margin is seen); with time: close only.",
    )  # fmt: skip

    @model_validator(mode="after")
    def _one(self) -> ScheduleSpec:
        if sum(x is not None for x in (self.daily, self.weekly, self.monthly)) != 1:
            raise ValueError("declare exactly one of daily, weekly or monthly")
        return self


class ModelRef(_Strict):
    """A registered model and its parameters."""

    name: Name = Field(description="The model's registered name.", examples=["momentum", "measure_score"])
    version: Version = Field(
        description="The model's version (a number is read as a string).", examples=["1"]
    )
    params: dict[str, Any] = Field(
        default_factory=dict, description="The model's parameters, validated by the model.",
        examples=[{"lookback": 126, "skip": 21}],
    )  # fmt: skip


class EverySpec(_Strict):
    """Refit every n decisions."""

    every: int = Field(ge=1, description="Refit the model every this many decisions.", examples=[4])


class SignalSpec(_Strict):
    """The model that scores the universe at each decision."""

    model: ModelRef = Field(description="The scoring model.")
    inputs: list[Name] = Field(
        default_factory=list,
        description="Inputs listed for the record; the model reads the view and what its parameters name.",
    )
    refit: Literal["never"] | EverySpec = Field(
        default="never",
        description="never: fit once at the first decision; {every: n}: refit every n decisions.",
    )
    train_window: None = Field(default=None, description="A later version adds it; leave it unset.")


class _Empty(_Strict):
    pass


class QuantileRule(_Strict):
    """Bucket the scores; hold the top and bottom buckets."""

    n: int = Field(ge=2, description="The number of buckets.", examples=[5])
    long: Literal["top", "bottom", "none"] = Field(default="top", description="The bucket held long.")
    short: Literal["top", "bottom", "none"] = Field(default="bottom", description="The bucket held short.")


class TopKRule(_Strict):
    """Hold the k largest scores long and the short_k smallest short."""

    k: int = Field(ge=1, description="Names held long, the largest scores.", examples=[10])
    short_k: int = Field(default=0, ge=0, description="Names held short, the smallest scores (0: none).")


class ThresholdRule(_Strict):
    """Hold the names whose score crosses a level."""

    long_above: float | None = Field(default=None, description="Long the names scoring above it; none: no "
                                     "long leg.")  # fmt: skip
    short_below: float | None = Field(
        default=None, description="Short the names scoring below it; none: no short leg."
    )


RULES = ("rank", "quantile", "top_k", "threshold", "score", "slots")


class PortfolioSpec(_Strict):
    """How scores become target weights: exactly one rule, then weighting, caps and exposures."""

    rank: _Empty | None = Field(default=None, description="Weights proportional to the demeaned ranks: {}.")
    quantile: QuantileRule | None = Field(default=None, description="Bucket sort.",
                                          examples=[{"n": 5, "long": "top", "short": "bottom"}])  # fmt: skip
    top_k: TopKRule | None = Field(default=None, description="The k largest and short_k smallest scores.")
    threshold: ThresholdRule | None = Field(default=None, description="Scores above and below levels.")
    score: _Empty | None = Field(default=None, description="Weights proportional to the raw scores: {}.")
    slots: _Empty | None = Field(
        default=None,
        description="One equal slot per name of the universe: {}. A name's weight is its score (between -1 and 1) "
        "times gross over the number of names; unused slots stay in cash.",
    )
    weighting: Literal["equal", "score", "inverse_vol"] = Field(
        default="equal",
        description="Weights inside a leg: equal, by absolute score, or by inverse volatility.",
    )
    vol_lookback: int = Field(
        default=63, ge=2, description="Sessions of returns behind inverse_vol weighting."
    )
    vol_min_returns: int | None = Field(
        default=None,
        ge=2,
        description="The fewest returns inside vol_lookback that give a name an inverse_vol weight; a name with "
        "fewer gets no position (disclosed). Default: 20, or half of vol_lookback when that is less.",
        examples=[20],
    )
    max_weight: float | None = Field(
        default=None,
        gt=0.0,
        description="The largest absolute weight of one name; the excess is redistributed.",
    )
    gross: float = Field(default=1.0, gt=0.0, description="Long plus short exposure, as a share of equity.")
    net: float | None = Field(
        default=None,
        description="Long minus short exposure; default: the gross without a short leg, 0 with one.",
    )
    long_only: bool = Field(default=False, description="Drop every short leg.")

    @model_validator(mode="after")
    def _one(self) -> PortfolioSpec:
        if sum(getattr(self, r) is not None for r in RULES) != 1:
            raise ValueError(f"declare exactly one rule among {', '.join(RULES)}")
        if self.slots is not None:  # what a slot never reads would only make another variant of the same test
            unread = ("weighting", "net", "max_weight", "vol_lookback", "vol_min_returns")
            moved = [k for k in unread if getattr(self, k) != type(self).model_fields[k].default]
            if moved:
                raise ValueError(
                    f"slots gives each name gross over the number of names, times its score: remove {', '.join(moved)}"
                )
        return self

    @property
    def rule(self) -> str:
        return next(r for r in RULES if getattr(self, r) is not None)

    @property
    def min_vol_returns(self) -> int:
        """``vol_min_returns``, or its default: ``VOL_MIN_RETURNS``, or half of ``vol_lookback`` (rounded up, at
        least 2) when that is less."""
        if self.vol_min_returns is not None:
            return self.vol_min_returns
        return max(2, min(VOL_MIN_RETURNS, (self.vol_lookback + 1) // 2))


class AvailabilityBlock(_Strict):
    """When a known row becomes tradable."""

    cutoff_local: TimeOrClose = Field(
        default="close", description="A row known at or after this instant on a session day is usable from the "
        "next session: close (the session's close) or a local time (HH:MM, quoted; the close when earlier).",
    )  # fmt: skip
    lag_sessions: int = Field(default=0, ge=0, description="Extra sessions before a row is tradable.")


class ExecutionSpec(_Strict):
    """Availability, fill rule and executor."""

    availability: AvailabilityBlock = Field(default_factory=AvailabilityBlock, description="The availability "
                                            "rule.")  # fmt: skip
    fill: Literal["next_close"] = Field(
        default="next_close", description="Orders fill at the first close known after the decision."
    )
    executor: Name = Field(default="default", description="The registered executor.")
    unfilled: Literal["carry_closed", "cancel"] = Field(
        default="carry_closed", description="An order still unfilled at the next decision whose session has "
        "closed (its price not yet known): carry_closed keeps it pending; cancel cancels it as unfilled.",
    )  # fmt: skip


class BenchmarkRef(_Strict):
    """An entity of a declared instrument class."""

    instrument: Name = Field(description="The declared instrument class holding the benchmark.",
                             examples=["idx"])  # fmt: skip
    entity: Name = Field(description="The benchmark entity's id.", examples=["spx"])


class HypothesisSpec(_Strict):
    """What the run must show. ``alpha`` and ``active_return`` name their ``benchmark``; ``signal_link`` takes
    none (``[benchmark_unused]``); ``metric`` hypotheses come in a later version (``not_yet_supported``)."""

    quantity: Literal["excess_return", "alpha", "active_return", "signal_link"] = Field(
        description="excess_return: the return above cash; alpha: its intercept on the benchmark (same-day and "
        "one-day-lagged); active_return: the return minus the benchmark's; signal_link: the mean rank "
        "correlation of scores and next returns (one entity: the Amihud-Hurvich slope)."
    )
    benchmark: BenchmarkRef | None = Field(
        default=None, description="Required by alpha and active_return; refused on signal_link."
    )
    direction: Literal["greater", "less", "two_sided"] = Field(
        description="The side of the threshold tested."
    )
    threshold: float = Field(
        default=0.0,
        description="The value the quantity is compared with: a return per session, or a mean rank correlation or slope for signal_link.",
    )


NULL_DRAWS_MIN = 20
"""The fewest null draws a sheet may ask for: with B draws the smallest empirical p is 1/(1 + B), and
p < 0.05 needs B >= 20 (1/20 = 0.05 is not below 0.05)."""


def _enough_draws(v: int) -> int:
    if v < NULL_DRAWS_MIN:
        raise PydanticCustomError(
            "null_draws_too_few",
            "{draws} draws cannot give a null p below 0.05 (the smallest p is 1/(1 + draws))",
            {"draws": v},
        )
    return v


def _no_bool(v: Any) -> Any:
    if isinstance(v, bool):  # pydantic reads true as 1: a YAML bool is not a count
        raise PydanticCustomError("int_type", "a count must be a whole number, not {value}", {"value": v})
    return v


Draws = Annotated[int, BeforeValidator(_no_bool), AfterValidator(_enough_draws)]
Count = Annotated[int, BeforeValidator(_no_bool)]


def _no_bool_number(v: Any) -> Any:
    # pydantic reads true as 1.0 and "0.5" as 0.5: a YAML bool or a quoted string is not a number
    if isinstance(v, bool | str):
        raise PydanticCustomError("float_type", "a number, not {value}", {"value": v})
    return v


Number = Annotated[float, BeforeValidator(_no_bool_number)]


class TimeShiftSpec(_Strict):
    """The time-shift null's reach: the independent shifts it needs, the margin of its gap and the most
    offsets it enumerates (evenly spaced, both ends kept, when more fit)."""

    min_independent: Count = Field(
        default=20, ge=2, description="The fewest independent shifts (the span over the gap) the time shift "
        "needs; fewer is not_enough_data.",
    )  # fmt: skip
    margin_sessions: Count = Field(
        default=20, ge=0, description="Sessions added to the model's look-back and horizon in the gap between "
        "two shifts.",
    )  # fmt: skip
    max_offsets: Count = Field(
        default=500, ge=20, description="The most offsets the time shift enumerates; more are thinned evenly, "
        "both ends kept. At least min_independent. Another value is a new try.",
    )  # fmt: skip

    @model_validator(mode="after")
    def _enough_offsets(self) -> TimeShiftSpec:
        if self.max_offsets < self.min_independent:
            raise ValueError(
                f"max_offsets ({self.max_offsets}) must be at least min_independent ({self.min_independent})"
            )
        return self


class NullsSpec(_Strict):
    """The null legs. ``draws`` unset runs no null (``nulls: not_run``, disclosed). ``kind: auto`` picks the
    relabelling null or the time shift from the universe; ``random_text`` adds the random-text leg for models
    that read text (``off`` skips it), with ``random_text_draws`` draws (default ``draws``)."""

    draws: Draws | None = Field(
        default=None, description="Null draws (at least 20; the relabelling can pass only from 200, a number no sheet lowers); "
        "none runs no null.",
        examples=[200],
    )  # fmt: skip
    kind: Literal["auto", "relabel", "time_shift"] = Field(
        default="auto",
        description="auto: relabelling when the median universe has at least 10 names, the time shift "
        "otherwise; or force relabel or time_shift.",
    )
    random_text: Annotated[Literal["auto", "off"], BeforeValidator(_bool_to_on_off)] = Field(
        default="auto", description="auto: a random-text leg when the model reads text; off: none."
    )
    random_text_draws: Draws | None = Field(
        default=None, description="Draws of the random-text leg (at least 20); default: draws."
    )
    time_shift: TimeShiftSpec = Field(
        default_factory=TimeShiftSpec,
        description="The time shift's independent shifts, gap margin and offsets.",
    )


class EncoderFreeSpec(_Strict):
    """The measure that scores the encoder-free sibling."""

    measure: Name = Field(description="The registered measure.", examples=["novelty.terms"])
    measure_params: dict[str, Any] = Field(default_factory=dict, description="The measure's parameters.")


class EncoderFreeBaseline(_Strict):
    """The encoder-free sibling of a text or graph signal: the same strategy scored by ``measure``."""

    encoder_free: EncoderFreeSpec = Field(description="The encoder-free measure.")


def _baseline_kind(v: Any) -> str:
    return "encoder free" if isinstance(v, Mapping) else "baseline name"  # tags with a space: never a path


Baseline = Annotated[
    Annotated[Literal["equal_weight"], Tag("baseline name")] | Annotated[EncoderFreeBaseline, Tag("encoder free")],
    Discriminator(_baseline_kind),
]  # fmt: skip


EW_EXPOSURE_MAX = 10.0
"""The largest absolute net exposure a sheet may give the equal-weight baseline: a sanity bound, not a model
[OURS]."""

_EW_WORDS = ("target_mean", "realised_mean", "declared")


def _ew_exposure(v: Any) -> Any:
    """One problem per bad exposure, at its path: a word, or a finite number within the bound (a quoted number
    is refused, so no string escapes the bound)."""
    if isinstance(v, str):
        if v not in _EW_WORDS:
            raise PydanticCustomError(
                "literal_error", "the exposure is a number or one of {words}, not {value}",
                {"words": ", ".join(_EW_WORDS), "value": repr(v)},
            )  # fmt: skip
        return v
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise PydanticCustomError(
            "float_type", "the exposure is a number or one of {words}, not {value}",
            {"words": ", ".join(_EW_WORDS), "value": repr(v)},
        )  # fmt: skip
    v = float(v)
    if not math.isfinite(v):
        raise PydanticCustomError(
            "finite_number", "the exposure must be a finite number, not {value}", {"value": v}
        )
    if abs(v) > EW_EXPOSURE_MAX:
        raise PydanticCustomError(
            "exposure_out_of_range", "the exposure {value} is outside [-{bound}, {bound}]",
            {"value": v, "bound": EW_EXPOSURE_MAX},
        )  # fmt: skip
    return v


class EqualWeightSpec(_Strict):
    """The net exposure the equal-weight baseline is held at."""

    exposure: Annotated[
        Literal["target_mean", "realised_mean", "declared"] | float, BeforeValidator(_ew_exposure)
    ] = Field(
        default="target_mean",
        description="target_mean: the strategy's mean target net exposure (each target weighted by the sessions "
        "it is held); realised_mean: its realised net exposure (evaluation.equal_weight.realised); declared: the "
        "portfolio's "
        f"declared net; or a number within +-{EW_EXPOSURE_MAX:g}.",
        examples=["target_mean", 1.0],
    )
    cash_below: Number = Field(
        default=0.05, ge=0.0, description="An absolute exposure below this holds the baseline at cash (no "
        "portfolio is built).",
    )  # fmt: skip
    realised: Literal["equity_weighted", "mean_of_ratios"] = Field(
        default="equity_weighted",
        description="How the realised net exposure is measured over the live sessions: equity_weighted (the sum "
        "of net exposure over the sum of booking equity) or mean_of_ratios (the mean of the per-session ratios, "
        "fragile when the equity collapses).",
    )
    target_gap: Number = Field(
        default=0.05, ge=0.0, description="A gap between the mean target and the realised net exposure above this "
        "is disclosed (exposure_target_realised_gap): unfilled orders or skipped decisions.",
    )  # fmt: skip


class NetLegSpec(_Strict):
    """What a long-biased book's net leg is judged against."""

    against: Literal["equal_weight", "alpha", "cash"] = Field(
        default="equal_weight",
        description="equal_weight: the equal-weight book at the strategy's mean target exposure (net_leg.match); alpha: the "
        "benchmark regression's intercept (needs a benchmark); cash: the excess return alone.",
    )
    exposure_threshold: Number = Field(
        default=0.2, ge=0.0, le=1.0, description="The net leg applies when the book's net exposure (the mean "
        "target net exposure by default, net_leg.match) differs from the registered quantity's reference exposure "
        "by more than this (at most 1); a plain leg beyond 0.2 is corrected over the family's variants whatever "
        "this value.",
    )  # fmt: skip
    match: Literal["target_mean", "realised"] = Field(
        default="target_mean",
        description="The net exposure the matched book is held at: target_mean (the targets' net weights, each "
        "weighted by the sessions it is held) or realised (evaluation.equal_weight.realised, which drifts with "
        "the market between decisions and leaves a beta in the judged series; not for timing books).",
    )


COMMON_DATES_FLOOR = 30
"""The smallest common-dates minimum a sheet may set [OURS]: the standard error of a correlation near 0 is about
``1 / sqrt(n)``, 0.18 at 30 dates; at a few dates every correlation is about +-1, so a lower minimum would let a
sheet buy a small N_eff."""


class SearchSpec(_Strict):
    """The fewest common dates a pair of stored statistic series needs to enter the average correlation."""

    common_dates_session: Count = Field(
        default=252, ge=COMMON_DATES_FLOOR, description="Common dates for a pair of per-session series."
    )
    common_dates_decision: Count = Field(
        default=60, ge=COMMON_DATES_FLOOR, description="Common dates for a pair of per-decision series."
    )
    ledger_family_ratio: Number = Field(
        default=5.0, ge=1.0, description="A ledger with at least this many times the family's variants (and more "
        "than the family) is disclosed with its whole-ledger correction beside the family's.",
    )  # fmt: skip


USEFUL_GAIN_DEFAULT = 0.01
"""``evaluation.useful_gain``'s default: one percent a year above the reference [OURS]. A sheet at this value is
never refused for a threshold above it (``[useful_gain_below_threshold]`` reads a value moved from it)."""


def effective_useful_gain(sheet: StrategySheet) -> float:
    """The useful gain a conclusion uses: ``evaluation.useful_gain``, raised to the hypothesis threshold a year
    when the threshold lies on the hypothesis' side of zero (``greater`` above it, ``less`` below it, either for
    ``two_sided``), so no useful gain is never claimed inside the threshold [OURS]; the sheet's value for
    ``signal_link``, without a hypothesis, and for a threshold on the other side (a non-inferiority margin)."""

    h = sheet.hypothesis
    return raised_useful_gain(
        float(sheet.evaluation.useful_gain),
        None if h is None else h.model_dump(mode="json"),
    )


def raised_useful_gain(useful_gain: float, hypothesis: Mapping[str, Any] | None) -> float:
    """``effective_useful_gain`` on a useful gain and a hypothesis as stored (``quantity``, ``direction``,
    ``threshold``): a result read later applies the same rule to its stored hypothesis."""
    from quant_lab.backtest.metrics import PERIODS_PER_YEAR

    ug = float(useful_gain)
    h = hypothesis or {}
    if not h or h.get("quantity") == "signal_link":
        return ug
    t = float(h.get("threshold") or 0.0)
    d = h.get("direction") or "greater"
    side = abs(t) if d == "two_sided" else t if d == "greater" else -t
    return max(ug, side * PERIODS_PER_YEAR) if side > 0.0 else ug


class EvaluationSpec(_Strict):
    """What a run reports beside its metrics. ``predictive_se`` is the SE(beta) part of the one-entity
    Amihud-Hurvich slope (``ols``, the paper's; or ``ewc``); ``benchmark`` is for runs without a hypothesis
    (alpha, active return and correlation reported); a hypothesis names its own."""

    metrics: list[Name] | None = Field(
        default=None, description="Metrics listed for the record; the result reports every metric."
    )
    baselines: list[Baseline] = Field(
        default_factory=list,
        description="Baselines run beside the strategy, each once: equal_weight, {encoder_free: {measure, "
        "measure_params}}.",
        examples=[["equal_weight"]],
    )
    nulls: NullsSpec = Field(default_factory=NullsSpec, description="The null legs.")
    predictive_se: Literal["ols", "ewc"] = Field(
        default="ols", description="One-entity signal_link: the SE(beta) part of the slope's SE (ols: the "
        "paper's; ewc).",
    )  # fmt: skip
    benchmark: BenchmarkRef | None = Field(
        default=None, description="A reporting benchmark for runs without a hypothesis."
    )
    lookahead_check: OnOff = Field(default="on", description="Run the look-ahead test after the run.")
    lookahead_cuts: int = Field(default=3, ge=1, description="Cut decisions the look-ahead test reruns at.")
    on_bankrupt: Literal["stop", "continue"] = Field(
        default="stop", description="stop: from the session the capital falls to zero, the book is floored at "
        "zero and every statistic is cut there; continue: the booked path as it is, flagged.",
    )  # fmt: skip
    ruin_level: Number = Field(
        default=0.0, ge=0.0, lt=1.0, description="Flag the first session whose equity falls this share below "
        "its running peak (0: off). A flag only.",
    )  # fmt: skip
    equal_weight: EqualWeightSpec = Field(
        default_factory=EqualWeightSpec, description="The exposure of the equal-weight baseline."
    )
    net_leg: NetLegSpec = Field(
        default_factory=NetLegSpec, description="The reference and the threshold of the net leg."
    )
    search: SearchSpec = Field(
        default_factory=SearchSpec, description="The common dates the search ledger's correlations need."
    )
    useful_gain: Number = Field(
        default=USEFUL_GAIN_DEFAULT, ge=0.0, description="The smallest gain worth having, a return a year above "
        "the reference (0.01: one percent a year); a gain shown to lie below it is no useful gain. Not used by "
        "signal_link.",
    )  # fmt: skip


SHEET_EXAMPLES: tuple[dict[str, Any], ...] = (
    {
        "schema": "quant-lab/strategy/v1",
        "id": "price-momentum",
        "label": "Synthetic price momentum",
        "question": "Do the past half-year's winners beat its losers over the next week?",
        "family": "price-momentum",
        "seed": 7,
        "period": {"start": "2010-01-01", "end": "2019-12-31", "as_of": "2020-01-31T00:00:00Z"},
        "sources": {
            "mkt": {
                "kind": "files",
                "name": "series",
                "config": {"path": "data/series.csv", "licence": "CC0-1.0 (synthetic)"},
            }
        },
        "instruments": {
            "stock": {
                "kind": "price",
                "source": "mkt",
                "currency": "USD",
                "close": "close",
                "dividends": "dividends",
                "splits": "splits",
                "cost_bp": 5,
            }
        },
        "cash": {"rate": {"source": "mkt", "series_id": "rate", "entity": "cash", "units": "percent"}},
        "universe": {"members": {"source": "mkt", "series_id": "members"}},
        "schedule": {"weekly": "tue"},
        "signal": {"model": {"name": "momentum", "version": "1", "params": {"lookback": 126, "skip": 21}}},
        "portfolio": {"quantile": {"n": 5, "long": "top", "short": "bottom"}},
        "hypothesis": {"quantity": "excess_return", "direction": "greater"},
        "evaluation": {"baselines": ["equal_weight"], "nulls": {"draws": 200}},
    },
    {
        "schema": "quant-lab/strategy/v1",
        "id": "filing-novelty",
        "label": "Filing novelty",
        "question": "Do firms whose filings change most beat those whose filings change least?",
        "period": {"start": "2015-01-01", "end": "2019-12-31", "as_of": "2020-03-31T00:00:00Z"},
        "sources": {
            "mkt": {"kind": "files", "name": "series", "config": {"path": "data/series.csv"}},
            "text": {"kind": "files", "name": "documents", "config": {"path": "data/documents.jsonl"}},
        },
        "instruments": {
            "stock": {"kind": "price", "source": "mkt", "currency": "USD", "close": "close", "cost_bp": 10},
            "idx": {"kind": "index", "source": "mkt", "currency": "USD", "level": "level"},
        },
        "universe": {"members": {"source": "mkt", "series_id": "members"}},
        "schedule": {"monthly": "last"},
        "signal": {
            "model": {
                "name": "measure_score",
                "version": "1",
                "params": {"measure": "novelty.terms", "text_source": "text", "doc_type": "filing"},
            }
        },
        "portfolio": {"quantile": {"n": 5, "long": "top", "short": "bottom"}},
        "hypothesis": {
            "quantity": "alpha",
            "direction": "greater",
            "benchmark": {"instrument": "idx", "entity": "spx"},
        },
        "evaluation": {"nulls": {"draws": 200}, "baselines": ["equal_weight"]},
    },
)
"""The examples of the published schema (the price example's sheet first); each parses."""


Metric = Literal[
    "cagr",
    "volatility",
    "max_drawdown",
    "sharpe_naive",
    "sortino",
    "calmar",
    "hit_rate",
    "turnover_annual",
    "costs",
]  # keys of ``metrics.performance_metrics``


def _once_each(v: tuple) -> tuple:
    twice = sorted({x for x in v if v.count(x) > 1})
    if twice:
        raise ValueError(f"name each figure once: {', '.join(twice)}")
    return v


REASON_MAX = 1000
"""The longest ``brief.reason``, in characters [OURS: a few sentences, shown whole in the recap and the report]."""


class BriefSpec(_Strict):
    """What the person asked for, for the recap and the report. It describes the test and never changes it: no hash
    reads it."""

    reason: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=REASON_MAX)] | None
    ) = Field(
        default=None,
        description="Why the idea should work, in the person's words; none: no reason was given.",
    )
    asked_for: Annotated[tuple[Metric, ...], AfterValidator(_once_each)] = Field(
        default=("cagr", "volatility"), min_length=1, description="The figures shown first, in this order.",
        examples=[["cagr", "max_drawdown"]],
    )  # fmt: skip
    decided: dict[str, Literal["person", "default"]] = Field(
        default_factory=dict,
        description="Who chose each value, by its dotted path in the sheet.",
        examples=[{"period.start": "person", "portfolio.gross": "default"}],
    )


class StrategySheet(_Strict):
    """A strategy variant. Frozen; read it, never mutate it."""

    model_config = ConfigDict(json_schema_extra={"examples": [dict(e) for e in SHEET_EXAMPLES]})

    schema_: Literal["quant-lab/strategy/v1"] = Field(alias="schema", description="The sheet's schema id.")
    id: Name = Field(description="The strategy's id (also the default run directory name).",
                     examples=["price-momentum"])  # fmt: skip
    label: str = Field(description="A short human label; not part of the sheet hash.")
    question: str = Field(description="The question the strategy asks, in plain words.")
    family: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = Field(
        default=None,
        description="The search family whose variants the multiple-testing correction counts (stripped, "
        'case-sensitive); "*" (quoted in YAML): the whole search ledger; none: the sheet id (the whole '
        "ledger's count is printed beside it).",
        examples=["price-momentum", "*"],
    )
    seed: int = Field(default=0, ge=0, description="The seed every random draw of the run derives from.")
    description: str | None = Field(default=None, description="Free text; not part of the sheet hash.")
    period: PeriodSpec = Field(description="The decisions' range and the data's as-of instant.")
    sources: dict[Name, SheetSource] = Field(description="The data sources, by name.")
    instruments: dict[Name, InstrumentClass] = Field(
        min_length=1, description="The instrument classes, by name."
    )
    cash: CashSpec = Field(default_factory=CashSpec, description="The cash rate, financing costs and equity.")
    universe: UniverseSpec = Field(description="The universe: static or members, minimum size, delisting.")
    schedule: ScheduleSpec = Field(description="When decisions are taken.")
    signal: SignalSpec = Field(description="The model that scores the names.")
    portfolio: PortfolioSpec = Field(description="How scores become target weights.")
    execution: ExecutionSpec = Field(default_factory=ExecutionSpec, description="Availability and fills.")
    hypothesis: HypothesisSpec | None = Field(
        default=None, description="What the run must show; none: every quantity is an indication."
    )
    target: None = Field(default=None, description="A later version adds training targets; leave it unset.")
    evaluation: EvaluationSpec = Field(
        default_factory=EvaluationSpec, description="Baselines, nulls, benchmark and the look-ahead test."
    )
    brief: BriefSpec | None = Field(
        default=None, description="What the person asked for; not part of any hash."
    )


# --- later-version features ----------------------------------------------------------------------------

_LATER = "a later version adds it; remove it for now"


def _later_features(raw: Mapping[str, Any]) -> list[SheetProblem]:
    out = []

    def add(path: str, what: str) -> None:
        out.append(SheetProblem(path, "not_yet_supported", f"{what} is not supported yet", _LATER))

    inst = raw.get("instruments")
    if isinstance(inst, Mapping):
        currencies = set()
        for name, c in inst.items():
            if isinstance(c, Mapping):
                if c.get("kind") == "yield":
                    add(f"instruments.{name}.kind", "kind: yield")
                if c.get("currency") is not None:
                    currencies.add(c.get("currency"))
        if len(currencies) > 1:
            add("instruments", f"more than one currency ({', '.join(sorted(map(str, currencies)))})")
    for block, key, what in (
        ("schedule", "on_events", "schedule.on_events"),
        ("universe", "documents", "a documents universe"),
        ("portfolio", "vol_target", "portfolio.vol_target"),
        ("portfolio", "turnover_cap", "portfolio.turnover_cap"),
    ):
        b = raw.get(block)
        if isinstance(b, Mapping) and key in b:
            add(f"{block}.{key}", what)
    hyp = raw.get("hypothesis")
    if isinstance(hyp, Mapping):
        if hyp.get("quantity") == "metric":
            add("hypothesis.quantity", "quantity: metric")
        if "metric" in hyp:
            add("hypothesis.metric", "hypothesis.metric")
    if raw.get("target") is not None:
        add("target", "a training target (labels)")
    sig = raw.get("signal")
    if isinstance(sig, Mapping) and sig.get("train_window") is not None:
        add("signal.train_window", "signal.train_window")
    ex = raw.get("execution")
    if isinstance(ex, Mapping) and ex.get("fill") == "next_open":
        add("execution.fill", "fill: next_open")
    return out


_FIXES = {
    "extra_forbidden": "remove this key or check its spelling (unknown keys are refused)",
    "missing": "add this key",
    "literal_error": "use one of the allowed values",
    "string_type": 'write it as a quoted string (YAML reads 16:00 as a number: quote it, "16:00")',
    "string_pattern_mismatch": 'use the format shown, e.g. "16:00" for a time (HH:MM, 00:00 to 23:59)',
    "timezone_aware": "add a UTC offset, e.g. 2021-01-31T00:00:00Z",
    "finite_number": "use a finite number (no .inf or .nan)",
    "union_tag_invalid": "set kind to one of the allowed kinds",
    "union_tag_not_found": "add a kind key",
    "value_error": "see the message",
    "greater_than": "use a larger value",
    "greater_than_equal": "use a larger value",
    "less_than": "use a smaller value",
    "float_type": "use a number, e.g. 0.5 (for equal_weight.exposure, also target_mean, realised_mean or declared)",
    "exposure_out_of_range": f"use a number within -{EW_EXPOSURE_MAX:g} and {EW_EXPOSURE_MAX:g}",
    "less_than_equal": "use a smaller value",
    "too_short": "add at least one item",
    "int_parsing": "use a whole number",
    "int_from_float": "use a whole number",
    "int_type": "use a whole number",
    "string_too_short": "use a non-empty name",
    "time_or_close": 'write close, or a time quoted as a string, e.g. "16:00" (YAML reads 16:00 unquoted as a '
    "number)",
    "null_draws_too_few": f"use at least {NULL_DRAWS_MIN} draws (200 for the relabelling to pass), or remove the key",
}


def _real_path(raw: Any, loc: tuple) -> str:
    """The dotted path of an error, following the raw mapping: pydantic's union branch names and tags are
    dropped, user keys are kept even when they look like a tag (a class named ``index``)."""
    parts: list[str] = []
    cur = raw
    for i, x in enumerate(loc):
        key = "schema" if x == "schema_" else x
        if (
            isinstance(cur, Mapping)
            and key in cur
            or isinstance(cur, list)
            and isinstance(key, int)
            and key < len(cur)
        ):
            parts.append(str(key))
            cur = cur[key]
        elif i == len(loc) - 1 and isinstance(key, str) and key.isidentifier():
            parts.append(key)  # a missing or unknown key at the end of the path
    return ".".join(parts)


def _problems(e: ValidationError, raw: Any) -> list[SheetProblem]:
    out = [
        SheetProblem(_real_path(raw, err["loc"]), err["type"], err["msg"], _FIXES.get(err["type"]))
        for err in e.errors()
    ]
    out.sort(key=lambda p: -p.path.count("."))  # a union failure: the most specific branch first
    return out


def _problem(path: str, code: str, message: str, fix: str) -> SheetProblem:
    return SheetProblem(path, code, message, fix)


def _benchmark_checks(s: StrategySheet) -> list[SheetProblem]:
    out = []
    h, ev = s.hypothesis, s.evaluation
    for path, b in (("hypothesis.benchmark", h and h.benchmark), ("evaluation.benchmark", ev.benchmark)):
        if b is not None and b.instrument not in s.instruments:
            out.append(
                _problem(
                    f"{path}.instrument",
                    "unknown_instrument",
                    f"{b.instrument!r} is not a declared instrument class",
                    f"use one of {sorted(s.instruments)}",
                )
            )
    if h is not None and h.quantity in ("alpha", "active_return") and h.benchmark is None:
        out.append(
            _problem(
                "hypothesis.benchmark",
                "missing",
                f"{h.quantity} is measured against a benchmark",
                "add benchmark: {instrument: <a declared class>, entity: <its id>}",
            )
        )
    if h is not None and h.quantity == "signal_link" and h.benchmark is not None:
        out.append(
            _problem(
                "hypothesis.benchmark",
                "benchmark_unused",
                "signal_link tests the scores against the next-period returns; no benchmark enters it",
                "remove hypothesis.benchmark, or test alpha or active_return against it",
            )
        )
    if h is not None and ev.benchmark is not None:
        out.append(
            _problem(
                "evaluation.benchmark",
                "benchmark_misplaced",
                "evaluation.benchmark is for runs without a hypothesis; a hypothesis names its own benchmark",
                "move it to hypothesis.benchmark (signal_link takes none), or remove it",
            )
        )
    return out


_RETURN_QUANTITIES = ("excess_return", "alpha", "active_return")
"""The hypothesis quantities that are returns: the useful gain applies to them, not to signal_link."""


def _evaluation_checks(s: StrategySheet) -> list[SheetProblem]:
    out = []
    n = s.evaluation.nulls
    if n.random_text_draws is not None and (n.draws is None or n.random_text == "off"):
        why = "random_text is off" if n.random_text == "off" else "no null runs without nulls.draws"
        out.append(
            _problem(
                "evaluation.nulls.random_text_draws",
                "random_text_draws_unused",
                f"random_text_draws is set but {why}",
                "remove random_text_draws, or set nulls.draws (and random_text: auto)",
            )
        )
    ev = s.evaluation
    if (
        ev.net_leg.against == "alpha"
        and ev.benchmark is None
        and (s.hypothesis is None or s.hypothesis.benchmark is None)
    ):
        out.append(
            _problem(
                "evaluation.net_leg.against",
                "benchmark_missing",
                "the alpha net leg is the intercept on a benchmark, and the sheet names none",
                "name a benchmark (hypothesis.benchmark, or evaluation.benchmark without a hypothesis), or use "
                "against: equal_weight",
            )
        )
    h = s.hypothesis
    # [OURS] refused only away from its default: a sheet at the default keeps loading whatever its threshold,
    # written out in full or not (a run directory's sheet.yaml writes every default; the significance test
    # already asks for more than the threshold)
    if h is not None and h.quantity in _RETURN_QUANTITIES and float(ev.useful_gain) != USEFUL_GAIN_DEFAULT:
        from quant_lab.backtest.metrics import PERIODS_PER_YEAR

        floor = abs(float(h.threshold)) * PERIODS_PER_YEAR
        if float(ev.useful_gain) < floor:
            out.append(
                _problem(
                    "evaluation.useful_gain",
                    "useful_gain_below_threshold",
                    f"useful_gain {ev.useful_gain:g} a year is below the hypothesis threshold, {abs(h.threshold):g} "
                    f"a session or {floor:g} a year ({PERIODS_PER_YEAR} sessions): a gain the test cannot tell from "
                    "the threshold would count as useful",
                    f"raise evaluation.useful_gain to at least {floor:g}, or lower hypothesis.threshold",
                )
            )
    seen = []
    for i, b in enumerate(s.evaluation.baselines):
        if b in seen:
            out.append(
                _problem(
                    f"evaluation.baselines.{i}",
                    "duplicate_baseline",
                    "this baseline is listed twice",
                    "remove the repeated entry",
                )
            )
        seen.append(b)
        if isinstance(b, EncoderFreeBaseline):
            try:
                json.dumps(b.encoder_free.measure_params, allow_nan=False)
            except ValueError:
                out.append(
                    _problem(
                        f"evaluation.baselines.{i}.encoder_free.measure_params",
                        "finite_number",
                        "a measure parameter is not finite",
                        _FIXES["finite_number"],
                    )
                )
    return out


def _has_path(node: Any, path: str) -> bool:
    """Whether the dotted ``path`` leads to a field of ``node`` (at its default or not) or to a key of a mapping.
    A user's name may hold a dot, so every key that starts the path is tried."""
    if isinstance(node, BaseModel):
        below = {info.alias or name: getattr(node, name) for name, info in type(node).model_fields.items()}
    elif isinstance(node, Mapping):
        below = node
    else:
        return False
    return any(
        path == k or (path.startswith(f"{k}.") and _has_path(v, path[len(k) + 1 :])) for k, v in below.items()
    )


def _brief_checks(s: StrategySheet) -> list[SheetProblem]:
    if s.brief is None:
        return []
    params = "signal.model.params."
    out = []
    for path in s.brief.decided:
        if _has_path(s, path):
            continue
        if path.startswith(params):  # a parameter the sheet leaves out, at the model's own default
            m = s.signal.model
            try:
                dumped = _params_dump(m.name, m.version, m.params)
            except QuantLabError:  # params the model refuses are reported where it is built
                continue
            if dumped is None or _has_path(
                dumped, path[len(params) :]
            ):  # None: the model is not installed here
                continue
        out.append(
            _problem(
                "brief.decided", "unknown_path", f"the sheet has no field {path!r}",
                "name a field by its dotted path in the sheet, e.g. period.start",
            )
        )  # fmt: skip
    return out


def _rule_checks(s: StrategySheet) -> list[SheetProblem]:
    """The position form of the ``rule`` model (+1, -1, 0) under a portfolio rule that would hold something else than
    its words say, or nothing ever."""
    m = s.signal.model
    if (m.name, m.version) != ("rule", "1"):
        return []
    try:
        p = _params_dump(m.name, m.version, m.params)
    except QuantLabError:  # refused params are reported where the model is built
        return []
    if p["score"] is not None:
        return []
    from quant_lab.backtest.portfolio import has_short_leg

    pf, short = s.portfolio, has_short_leg(s.portfolio)
    buys, sells = p["long_when"] is not None, p["short_when"] is not None
    why = None
    if pf.rule in ("rank", "quantile", "top_k"):
        why = f"{pf.rule} ranks names against one another, so it can hold one the formulas say to sell or to leave"
    elif pf.rule == "threshold":
        above, below = pf.threshold.long_above, pf.threshold.short_below
        if buys and above is None:
            why = "without long_above, a buy is never held"
        elif above is not None and (above < 0 or (buys and above >= 1)):
            why = f"long_above {above:g} buys a name without a signal (0), or never buys one with a buy (1)"
        elif short and (below > 0 or (sells and below <= -1)):
            why = f"short_below {below:g} sells a name without a signal (0), or never sells one with a sell (-1)"
    if (
        why is None and short and pf.net is not None
    ):  # the two sides get (gross + net) / 2 and (gross - net) / 2
        if sells and pf.net >= pf.gross:
            why = f"net {pf.net:g} at gross {pf.gross:g} leaves nothing for short positions, so a sell is never held"
        elif buys and pf.net <= -pf.gross:
            why = f"net {pf.net:g} at gross {pf.gross:g} leaves nothing for long positions, so a buy is never held"
        if why is not None:
            return [
                _problem(
                    "portfolio.net", "rule_not_held", f"long_when and short_when score a name 1, -1 or 0; {why}",
                    "remove net or bring it strictly between -gross and gross, or use slots: {} (without net)",
                )
            ]  # fmt: skip
    if why is not None:
        return [
            _problem(
                "portfolio", "rule_not_held", f"long_when and short_when score a name 1, -1 or 0; {why}",
                "use slots: {} (each name held as its signal says), or give the rule model a score to rank by",
            )
        ]  # fmt: skip
    if not buys and not short:
        return [
            _problem(
                "portfolio", "never_trades", "the signal only sells (no long_when) and the portfolio holds no short "
                "position, so the sheet can never trade",
                "add a long_when, or allow short positions (long_only: false, and short_below for threshold)",
            )
        ]  # fmt: skip
    return []


def _cross_checks(s: StrategySheet) -> list[SheetProblem]:
    out = _benchmark_checks(s) + _evaluation_checks(s) + _brief_checks(s) + _rule_checks(s)
    if s.id == FAMILY_WHOLE_LEDGER:
        out.append(
            _problem(
                "id", "reserved_id", f"{FAMILY_WHOLE_LEDGER!r} is reserved: as a family it names the whole ledger, "
                "and an undeclared family is the sheet id",
                "give the strategy another id",
            )
        )  # fmt: skip
    refs = [(f"instruments.{name}.source", c.source) for name, c in s.instruments.items()]
    if s.cash.rate is not None:
        refs.append(("cash.rate.source", s.cash.rate.source))
    if s.universe.members is not None:
        refs.append(("universe.members.source", s.universe.members.source))
    if s.universe.delisting.exits is not None:
        refs.append(("universe.delisting.exits.source", s.universe.delisting.exits.source))
    for path, src in refs:
        if src not in s.sources:
            out.append(
                _problem(
                    path,
                    "unknown_source",
                    f"no source {src!r}",
                    f"declare it under sources or use one of {sorted(s.sources)}",
                )
            )
    sc, dl = s.schedule, s.universe.delisting
    if sc.close_margin and sc.time != "close":
        out.append(
            _problem(
                "schedule.close_margin", "margin_without_close", f"close_margin ({sc.close_margin} minutes) "
                f"moves a decision taken at the close; schedule.time is {sc.time!r}",
                'set schedule.time to close, or remove close_margin',
            )
        )  # fmt: skip
    if dl.exits is not None and dl.exits.match_sessions > dl.stale_sessions:
        out.append(
            _problem(
                "universe.delisting.exits.match_sessions", "match_beyond_stale",
                f"match_sessions ({dl.exits.match_sessions}) is above stale_sessions ({dl.stale_sessions}): a row could "
                "be dated after the close that books its exit",
                f"set match_sessions to {dl.stale_sessions} or less, or raise stale_sessions",
            )
        )  # fmt: skip
    if dl.reuse_after_sessions < dl.stale_sessions + 2:
        out.append(
            _problem(
                "universe.delisting.reuse_after_sessions", "reuse_not_after_stale",
                f"reuse_after_sessions ({dl.reuse_after_sessions}) must be at least stale_sessions + 2 "
                f"({dl.stale_sessions + 2}): a name is closed as delisted, at a close of its own, before its id "
                "can be reused",
                f"set reuse_after_sessions to {dl.stale_sessions + 2} or more, or lower stale_sessions",
            )
        )  # fmt: skip
    from quant_lab.backtest.portfolio import has_short_leg

    pf = s.portfolio
    if pf.net is not None and not has_short_leg(pf) and pf.net != pf.gross:
        out.append(
            _problem(
                "portfolio.net",
                "net_without_short_leg",
                f"rule {pf.rule} has no short leg, so net equals gross ({pf.gross}); got {pf.net}",
                "remove net, or add a short leg to the rule",
            )
        )
    if pf.vol_min_returns is not None and pf.vol_min_returns > pf.vol_lookback:
        out.append(
            _problem(
                "portfolio.vol_min_returns",
                "vol_min_returns_above_lookback",
                f"vol_min_returns ({pf.vol_min_returns}) is above vol_lookback ({pf.vol_lookback}): no name could "
                "get a position",
                f"set vol_min_returns to {pf.vol_lookback} or less, or raise vol_lookback",
            )
        )
    try:
        json.dumps(s.signal.model.params, allow_nan=False)
    except ValueError:
        out.append(
            _problem(
                "signal.model.params",
                "finite_number",
                "a model parameter is not finite",
                _FIXES["finite_number"],
            )
        )
    return out


def _resolve_sources(raw: Mapping[str, Any]) -> dict:
    raw = dict(raw)
    sources = raw.get("sources")
    if isinstance(sources, Mapping):
        raw["sources"] = {
            k: ({**v, "config": resolve_env(v["config"], f"source {k!r}")} if isinstance(v, Mapping) and "config" in v else v)
            for k, v in sources.items()
        }  # fmt: skip
    return raw


def _raw_source_refs(raw: Mapping[str, Any]) -> list[SheetProblem]:
    """The source references of a sheet that failed its schema, read from the raw mapping, so a bad cross
    reference is reported beside the schema problems."""
    sources = raw.get("sources")
    if not isinstance(sources, Mapping):
        return []
    refs = []
    inst = raw.get("instruments")
    if isinstance(inst, Mapping):
        refs += [
            (f"instruments.{n}.source", c.get("source")) for n, c in inst.items() if isinstance(c, Mapping)
        ]
    for path, block, key in (
        ("cash.rate.source", "cash", "rate"),
        ("universe.members.source", "universe", "members"),
    ):
        b = raw.get(block)
        ref = b.get(key) if isinstance(b, Mapping) else None
        if isinstance(ref, Mapping):
            refs.append((path, ref.get("source")))
    b = raw.get("universe")
    b = b.get("delisting") if isinstance(b, Mapping) else None
    ref = b.get("exits") if isinstance(b, Mapping) else None
    if isinstance(ref, Mapping):
        refs.append(("universe.delisting.exits.source", ref.get("source")))
    return [
        _problem(path, "unknown_source", f"no source {src!r}", f"declare it under sources or use one of {sorted(sources)}")
        for path, src in refs
        if isinstance(src, str) and src and src not in sources
    ]  # fmt: skip


def _covered_by_later(p: SheetProblem, later: list[SheetProblem]) -> bool:
    """A schema problem that only restates a later-version feature (the same key, or the union that refused
    its ``kind``)."""
    return any(
        p.path == lp.path or (p.code.startswith("union_tag") and lp.path.startswith(p.path + "."))
        for lp in later
        if lp.path != "instruments"
    )


def collect_sheet(
    raw: Any, *, env: Literal["raise", "collect"] = "raise"
) -> tuple[StrategySheet | None, list[SheetProblem]]:
    """The parsed sheet (``None`` when it has problems) and every problem in one list: later-version
    features, then schema problems (those restating a later feature dropped), then cross checks (from the
    parsed sheet, or the source references of the raw mapping when the schema failed). With
    ``env="collect"`` an unset ``${ENV}`` is a ``missing_env`` problem; ``"raise"`` keeps the
    ``[missing_env]`` error."""
    if not isinstance(raw, Mapping):
        return None, [SheetProblem("", "bad_type", "a sheet is a mapping of blocks")]
    later = _later_features(raw)
    problems = list(later)
    if env == "raise":
        raw = _resolve_sources(raw)
    else:
        raw, missing = _resolve_sources_collect(raw)
        problems += missing
    try:
        sheet = StrategySheet.model_validate(raw)
    except ValidationError as e:
        problems += [p for p in _problems(e, raw) if not _covered_by_later(p, later)]
        problems += _raw_source_refs(raw)
        return None, problems
    problems += _cross_checks(sheet)
    return (None if problems else sheet), problems


def _resolve_sources_collect(raw: Mapping[str, Any]) -> tuple[dict, list[SheetProblem]]:
    raw = dict(raw)
    out = []
    sources = raw.get("sources")
    if isinstance(sources, Mapping):
        resolved = {}
        for k, v in sources.items():
            if isinstance(v, Mapping) and "config" in v:
                try:
                    v = {**v, "config": resolve_env(v["config"], f"source {k!r}")}
                except QuantLabError as e:
                    out.append(
                        _problem(
                            f"sources.{k}.config", e.code, e.message, "set the variable, or write the value"
                        )
                    )
            resolved[k] = v
        raw["sources"] = resolved
    return raw, out


def parse_sheet(raw: Mapping[str, Any], *, where: str = "sheet") -> StrategySheet:
    """Validate a sheet given as a mapping (``${ENV}`` resolved in source configs). Every problem is raised
    at once, in one ``SheetError``: later-version features first, then the schema, then the cross checks."""
    sheet, problems = collect_sheet(raw)
    if problems:
        raise SheetError(problems, where)
    return sheet


def load_sheet_raw(path: str | Path) -> dict:
    """The raw mapping of a sheet YAML file (``yaml.safe_load``; an empty file is ``{}``), unvalidated:
    ``[bad_sheet]`` with ``unreadable`` when it cannot be read or parsed."""
    p = Path(path)
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise SheetError(
            [SheetProblem("", "unreadable", f"cannot read {p.name!r}: {type(e).__name__}")]
        ) from None
    return raw if raw is not None else {}


def load_sheet(path: str | Path) -> StrategySheet:
    """Read a sheet YAML file (``yaml.safe_load``) and ``parse_sheet`` it."""
    return parse_sheet(load_sheet_raw(path), where=Path(path).name)


# --- hashes and catalog -------------------------------------------------------------------------------------


def _params_dump(name: str, version: str, params: Mapping[str, Any]) -> dict | None:
    from quant_lab.backtest.models.base import params_dump

    return params_dump(name, version, params)


def _canonical(sheet: StrategySheet, *, params: bool = True) -> dict:
    d = sheet.model_dump(mode="json", by_alias=True)
    d.pop("label", None)
    d.pop("description", None)
    d.pop("brief", None)
    d["sources"] = {k: {kk: vv for kk, vv in v.items() if kk != "config"} for k, v in d["sources"].items()}
    if sheet.universe.delisting.exits is None:  # added later: a sheet without it keeps the hash it had
        d["universe"]["delisting"].pop("exits", None)
    if sheet.portfolio.slots is None:  # the same
        d["portfolio"].pop("slots", None)
    if params:
        m = sheet.signal.model
        dumped = _params_dump(m.name, m.version, m.params)
        if dumped is not None:
            d["signal"]["model"]["params"] = dumped
    return d


def canonical_sheet(sheet: StrategySheet) -> dict:
    """The hashed content: defaults filled, without label, description, brief, source configs, and a table of exits or
    a ``slots`` rule that is not declared (``universe.delisting.exits`` and ``portfolio.slots`` null, so the sheets
    written before them keep their hash); the model's params
    as the model validates them (``models.base.params_dump``: defaults filled, values coerced; a plugin is read
    only for a model and version the registry lacks; an unknown model or version keeps its params as written,
    and the hash is provisional (``sheet_hash_status``); refused params raise ``[bad_model_params]``)."""
    return _canonical(sheet)


def _default_params(sheet: StrategySheet) -> dict:
    """The model's params at their defaults (``{}`` when the model has required params or is unknown): the
    reference ``signal.model.params`` is compared with in the variant hash."""
    m = sheet.signal.model
    try:
        dumped = _params_dump(m.name, m.version, {})
    except QuantLabError:
        return {}
    return {} if dumped is None else dumped


def _sha(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sheet_hash(sheet: StrategySheet) -> str:
    return _sha(canonical_sheet(sheet))


# The fields this version added to the hashed sheet, at their defaults, and the defaults it changed: a sheet that
# leaves every one at its default is a sheet the earlier version (variant revision 1) hashed without them.
_ADDED_SINCE_REVISION_1 = {
    ("schedule", "close_margin"): 0,
    ("execution", "unfilled"): "carry_closed",
    ("universe", "delisting", "prices_stop_share"): 0.9,
    ("universe", "delisting", "reuse_after_sessions"): 60,
    ("universe", "delisting", "implausible_growth"): 5.0,
    ("universe", "delisting", "names_stopped_together"): 3,
    ("universe", "delisting", "sparse_share"): 0.9,
    ("evaluation", "search", "ledger_family_ratio"): 5.0,
}
_CLASS_ADDED_SINCE_REVISION_1 = {"resume_beyond_bound": "new_instrument", "prices_stop_share": None}
_CHANGED_SINCE_REVISION_1 = {("schedule", "time"): ("close", "16:00"),
                             ("execution", "availability", "cutoff_local"): ("close", "16:00")}  # fmt: skip


_ADDED_SINCE_REVISION_2 = {("evaluation", "useful_gain"): USEFUL_GAIN_DEFAULT}
"""The fields added to the hashed sheet since sheet-hash revision 2 (quant-lab 8063f1a), at their defaults."""

_ADDED_SINCE_REVISION_3 = {
    ("cash", "rate", "max_age_days"): RATE_MAX_AGE_DAYS,
    ("portfolio", "vol_min_returns"): None,
}
"""The fields added to the hashed sheet since sheet-hash revision 3 (quant-lab 0b08185), at their defaults."""

EARLIER_SHEET_REVISIONS = (1, 2, 3)
"""The earlier sheet-hash revisions ``earlier_sheet_hash`` recognises: 1, the hash of variant revision 1
(quant-lab 7beb545); 2, the hash of variant revision 2 before ``evaluation.useful_gain`` (quant-lab 8063f1a); 3,
the hash before ``cash.rate.max_age_days`` and ``portfolio.vol_min_returns`` (quant-lab 0b08185)."""


def _written(obj, path: tuple) -> bool:
    """The field is in the sheet as written (not filled by its default)."""
    for k in path[:-1]:
        obj = getattr(obj, k, None)
        if obj is None:
            return False
    return path[-1] in getattr(obj, "model_fields_set", set())


def _pop_default(d: dict, path: tuple, default) -> bool:
    """Remove ``path`` from the canonical mapping ``d`` when it holds ``default``; False when it holds another
    value (a sheet that earlier version could not have written)."""
    node = d
    for k in path[:-1]:
        node = node.get(k) if isinstance(node, dict) else None
        if node is None:
            return True
    if not isinstance(node, dict) or path[-1] not in node:
        return True
    if node[path[-1]] != default:
        return False
    del node[path[-1]]
    return True


def earlier_sheet_hash(sheet: StrategySheet, revision: int = 1) -> str | None:
    """The hash an earlier version of quant-lab wrote for this sheet (``EARLIER_SHEET_REVISIONS``), or None when
    the sheet writes a field added since (even at its default) or a value that version did not have. A check of
    a run directory written then recognises its sheet by it (``journal.check_journal``).

    ``revision=3`` (quant-lab 0b08185): the canonical sheet without ``cash.rate.max_age_days`` and
    ``portfolio.vol_min_returns``. ``revision=2`` (quant-lab 8063f1a): besides, without
    ``evaluation.useful_gain``.
    ``revision=1`` (variant revision 1, quant-lab 7beb545): besides, its params as written, without the fields
    added in revision 2, ``time`` and ``cutoff_local`` left out read at their former default "16:00".
    Another revision is ``[bad_option]``."""
    if revision not in EARLIER_SHEET_REVISIONS:
        raise QuantLabError(
            "bad_option", f"revision must be one of {list(EARLIER_SHEET_REVISIONS)}, got {revision!r}"
        )
    d = _canonical(sheet, params=revision != 1)
    added = _ADDED_SINCE_REVISION_3 | (_ADDED_SINCE_REVISION_2 if revision < 3 else {})
    for path, default in added.items():
        if _written(sheet, path) or not _pop_default(d, path, default):
            return None
    if revision >= 2:
        return _sha(d)
    for path, default in _ADDED_SINCE_REVISION_1.items():
        if _written(sheet, path) or not _pop_default(
            d, path, default
        ):  # written at all: a field of this version
            return None
    for name, cls in d.get("instruments", {}).items():
        spec = sheet.instruments[name]
        for k, default in _CLASS_ADDED_SINCE_REVISION_1.items():
            if k in cls:
                if cls[k] != default or k in spec.model_fields_set:
                    return None
                del cls[k]
    for path, (now, then) in _CHANGED_SINCE_REVISION_1.items():
        node = d
        for k in path[:-1]:
            node = node[k]
        if node[path[-1]] == now:
            if _written(sheet, path):  # ``close`` written: a value that version did not have
                return None
            node[path[-1]] = then  # left out: that version's default
    return _sha(d)


def _not_installed(sheet: StrategySheet) -> str | None:
    """The reason the sheet's model params cannot be validated here (the model and version are not installed),
    else None; refused params raise."""
    m = sheet.signal.model
    if _params_dump(m.name, m.version, m.params) is None:
        return f"model {m.name!r} version {m.version!r} not installed"
    return None


def sheet_hash_status(sheet: StrategySheet) -> tuple[str | None, str | None]:
    """``(sheet_hash, None)``; ``(sheet_hash, "hash provisional: model ... not installed")`` when the model is not
    installed here (its params are hashed as written, so the hash may differ where it is installed); ``(None,
    "[bad_model_params] ...")`` (or another model error) when the params or the plugin are refused."""
    try:
        missing = _not_installed(sheet)
        h = sheet_hash(sheet)
    except QuantLabError as e:
        return None, str(e)
    return h, None if missing is None else f"hash provisional: {missing}"


def verified_sheet_hash(sheet: StrategySheet) -> str:
    """``sheet_hash`` for a comparison with a recorded hash: refused (``[model_not_installed]``) when the model is
    not installed here, since its params would be hashed as written and a match could not be told from a
    mismatch."""
    missing = _not_installed(sheet)
    if missing is not None:
        raise QuantLabError("model_not_installed", f"{missing}: cannot verify the sheet hash")
    return sheet_hash(sheet)


BOOKING_BLOCKS = ("period", "sources", "instruments", "cash", "universe", "schedule", "execution")


def booking_hash(sheet: StrategySheet) -> str:
    """The hash of the blocks that decide the booked event stream (a prepared run is reusable across
    variants that share it)."""
    c = _canonical(sheet, params=False)  # the booking blocks hold no model
    return _sha({k: c[k] for k in BOOKING_BLOCKS})


VARIANT_REVISION = 2
"""Bound into every variant hash; bumped only when a default's meaning changes (a sheet that leaves the field
at its default would otherwise keep its variant hash for a different test). 2: orders whose session closed
before the next decision are carried (``execution.unfilled: carry_closed``), decisions follow each calendar's
close, and model params are hashed as the model validates them."""

VARIANT_HASH_EXCLUDED: tuple[str, ...] = (
    "question",
    "family",
    "evaluation.nulls.draws",
    "evaluation.nulls.random_text_draws",
    "evaluation.baselines",
    "evaluation.equal_weight.exposure",
    "evaluation.equal_weight.target_gap",
    "evaluation.lookahead_cuts",
    "evaluation.ruin_level",
    "evaluation.metrics",
    "evaluation.search.ledger_family_ratio",
    "evaluation.useful_gain",
)
"""The fields that leave the variant hash (each with its subtree): the question's wording, the family (the counts
are scoped by family when the ledger is read, so declaring the default family, or moving a sheet between
families, is not another trial), and what changes a result's precision (draws, cuts) or what is shown
beside it (baselines, the equal-weight baseline's exposure, the target-realised gap disclosure, the ruin flag,
metrics, the ledger ratio of the whole-ledger disclosure, the useful gain the conclusion reads), not the test, its
correction or the degraded status. Every other field
stays: ``hypothesis``, ``nulls.kind``, the benchmark, ``predictive_se``, ``on_bankrupt``, ``net_leg``,
``search``, ``lookahead_check``, ``equal_weight.cash_below`` (the net leg's matched book can be cash),
``equal_weight.realised`` (the realised exposure the net leg's ``match: realised`` reads) and the
time shift's ``min_independent``, ``margin_sessions`` and ``max_offsets`` included. ``max_offsets`` was left out up to
quant-lab 0.1.1: each value takes another subset of the shifts, so another p, and a value chosen after a first run is a
second look at the test (decision of 2026-12-29; ``search.keyed_sheet`` for the runs recorded before)."""


def _field_default(info) -> tuple[bool, Any]:
    """``(has a default, the default)`` of a pydantic field; a factory is called."""
    from pydantic_core import PydanticUndefined

    if info.default_factory is not None:
        return True, info.default_factory()
    if info.default is PydanticUndefined:
        return False, None
    return True, info.default


def _jsonable(v: Any) -> Any:
    from pydantic_core import to_jsonable_python

    out = to_jsonable_python(v.model_dump(mode="json", by_alias=True) if isinstance(v, BaseModel) else v)
    if isinstance(v, DelistingSpec) and v.exits is None:
        del out["exits"]  # as ``_canonical`` leaves it out
    return out


def _variant_leaves(model: BaseModel, canonical: dict, prefix: str = "") -> dict[str, Any]:
    """The leaves of ``canonical`` (the JSON dump of ``model``) that differ from their own field's default, as
    dotted paths, at every depth: a sub-model is compared field by field with its own defaults, whether its
    block is required, defaulted, optional or one of several, so a later defaulted field never moves a variant
    hash. Any value that is not a model (a list, a parameter mapping, a scalar) is a leaf. A model at its
    field's default contributes nothing; a model that is not (a declared optional block, a rule) but has no
    leaf of its own counts as present, ``path: {}``, so ``rank: {}`` and ``score: {}`` differ. A mapping of
    user names to models (sources, instruments) is walked per name."""
    out: dict[str, Any] = {}
    for name, info in type(model).model_fields.items():
        key = info.alias or name
        if key not in canonical:
            continue  # left out of the canonical sheet (label, description, source configs)
        value, dumped = getattr(model, name), canonical[key]
        path = f"{prefix}{key}"
        has_default, default = _field_default(info)
        if has_default and _jsonable(default) == dumped:
            continue
        if isinstance(value, BaseModel):
            out.update(_variant_leaves(value, dumped, path + ".") or {path: {}})
        elif isinstance(value, dict) and value and all(isinstance(v, BaseModel) for v in value.values()):
            for k, v in value.items():
                out.update(_variant_leaves(v, dumped[k], f"{path}.{k}.") or {f"{path}.{k}": {}})
        else:
            out[path] = dumped
    return out


def _excluded(path: str) -> bool:
    return any(path == p or path.startswith(p + ".") for p in VARIANT_HASH_EXCLUDED)


def counts_as_try(field: str | None) -> bool:
    """Whether another value of ``field`` (a dotted sheet path) makes another variant, which the search ledger counts as
    a try. False for None and for a name that is not a sheet field: nothing of the sheet changes."""
    named = field is not None and field.split(".")[0] in StrategySheet.model_fields
    return named and not _excluded(field)


def non_default_leaves(sheet: StrategySheet) -> dict[str, Any]:
    """Every value of the sheet away from its default, dotted path to value, the fields that leave the variant hash
    included: what a restatement of the sheet must account for."""
    return _variant_leaves(sheet, canonical_sheet(sheet))


def variant_fields(sheet: StrategySheet) -> dict[str, Any]:
    """What ``variant_hash`` hashes: the canonical sheet's non-default leaves, dotted path to value, without
    ``VARIANT_HASH_EXCLUDED`` (a declared block without a leaf of its own maps to ``{}``)."""
    leaves = _variant_leaves(sheet, canonical_sheet(sheet))
    if leaves.get("signal.model.params", None) == _default_params(sheet):
        del leaves["signal.model.params"]  # one leaf, compared with the model's own defaults
    return {k: v for k, v in leaves.items() if not _excluded(k)}


def variant_hash(sheet: StrategySheet) -> str:
    """The identity of a trial in the search ledger: the sha256 of ``{"revision": VARIANT_REVISION, "fields":
    <the non-default leaves of the canonical sheet, as dotted paths to values>}`` without
    ``VARIANT_HASH_EXCLUDED`` (``variant_fields``). A later defaulted field, at any depth, leaves the variant hash of a
    sheet that does not set it unchanged; declaring a field at its default changes nothing."""
    return _sha({"revision": VARIANT_REVISION, "fields": variant_fields(sheet)})


def build_sheet_catalog(sheet: StrategySheet, base_dir: str | Path) -> Catalog:
    """Build the sheet's sources; relative paths resolve against ``base_dir``."""
    return build_sources(sheet.sources, base_dir)
