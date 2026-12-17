"""City adapter for the strategy dashboard (merge step M5, decision D66).

The dashboard (`regsim.app.strategy_dash`) is city-independent. A city supplies a `StrategyAdapter`: its levers
(multiples m of the strategy level, with unit, bounds, effect class and confidence), scenario presets, targets,
the series to show, a model run, and optionally a response band, a climate band, reference pathways and a
data-gap register. Labels are given per language ({"de": ..., "en": ...}).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

Text = dict[str, str]  # language -> text


def tr(text: Text | str | None, lang: str) -> str:
    """Text in ``lang`` (fallback: English, then any language)."""
    if text is None:
        return ""
    if isinstance(text, str):
        return text
    return text.get(lang) or text.get("en") or next(iter(text.values()), "")


@dataclass(frozen=True)
class LeverSpec:
    key: str  # backcast group of the strategy
    sector: str  # key of `StrategyAdapter.sectors`
    label: Text
    lo: float = 0.0
    hi: float = 2.0
    step: float = 0.05
    effect: str = "modelled"  # effect class (D63): modelled, stated effect, exogenous path
    confidence: str = "stated"  # stated, derived, assumed
    level: Text = field(default_factory=dict)  # the strategy level at m = 1, in natural units
    gaps: tuple[str, ...] = ()  # ids of the data-gap register
    help: Text = field(default_factory=dict)  # explanation shown as a tooltip


@dataclass(frozen=True)
class TargetSpec:
    quantity: str  # column of the run results
    year: int
    value: float
    label: Text
    relative_to: int | None = None  # target as change against this year
    bound: str = "max"  # "max": at most, "min": at least
    hard: bool = True  # hard targets decide "met"; the others are reported
    scale: float = 1.0  # display of a level target: value x scale (e.g. 100 for shares)
    unit: str = ""  # unit of a level target as displayed (e.g. "%")


@dataclass(frozen=True)
class SeriesSpec:
    quantity: str
    label: Text
    unit: Text
    scale: float = 1.0  # display = value x scale
    relative_to: int | None = None  # display as % change against this year
    help: Text = field(default_factory=dict)  # explanation shown as a tooltip
    overlay: bool = False  # in a stacked chart: a line over the bars, not stacked (e.g. net import)
    # in a stacked chart: label of the negative part; the series is split by sign, the positive part stacked on top
    # of the bars, the negative part as a bar below zero (e.g. net import and net export)
    negative: Text = field(default_factory=dict)


@dataclass(frozen=True)
class Facet:
    """One way of grouping the overview charts, e.g. by theme, by mitigation and adaptation, or by sector."""

    key: str
    label: Text
    values: tuple[tuple[str, Text], ...]  # sections in display order: (value, title)
    open: tuple[str, ...] = ()  # sections shown open when the page loads


@dataclass(frozen=True)
class OptionSpec:
    key: str
    label: Text
    choices: tuple[tuple[str, Text], ...]  # (value, label)
    default: str = ""


@dataclass(frozen=True)
class Marker:
    """A year marked by a vertical line on the charts of the given series (e.g. the weather year of another model)."""

    year: int
    label: Text
    quantities: tuple[str, ...]  # series whose charts carry the marker
    help: Text = field(default_factory=dict)  # hover text


@dataclass(frozen=True)
class ExternalSeries:
    """Values of another model or source drawn on the chart of a series for comparison, never part of the run (e.g.
    the network emissions of a transport model next to the energy-balance emissions of this model)."""

    quantity: str  # series whose chart carries the values
    label: Text  # legend entry; names the source and its accounting
    values: tuple[tuple[int, float], ...]  # (year, value) in the unit of the series before `scale`
    help: Text = field(default_factory=dict)  # hover text
    dash: str = "dot"
    symbol: str = "square-open"  # marker symbol
    hidden: bool = False  # True: listed in the legend, shown after a click on it


@dataclass(frozen=True)
class ContextFigure:
    """A chart that does not depend on the run (e.g. results of another model); `make(lang)` returns the figure."""

    make: Callable[[str], object]


@dataclass(frozen=True)
class Logo:
    """An image at the right of the title row, e.g. the logo of the institution behind the page."""

    src: str  # URL or data URI of the image
    alt: Text = field(default_factory=dict)  # alternative text
    height: int = 40  # height in pixels; the width follows the image
    href: str | None = None  # link opened on a click, in a new tab


class StrategyAdapter:
    """Base class: a city overrides the attributes and `run`; bands, references and gaps are optional."""

    title: Text = {"de": "Strategie-Dashboard", "en": "Strategy dashboard"}
    description: Text = {}  # one or two sentences under the title: what the page shows and how to use it
    sectors: dict[str, Text] = {}
    levers: list[LeverSpec] = []
    presets: dict[str, dict] = {}  # name -> {"label": Text, "multipliers": {key: m}, "options": {key: value}}
    targets: list[TargetSpec] = []
    pathways: list[SeriesSpec] = []  # main charts (one per series)
    stacks: dict[str, list[SeriesSpec]] = {}  # stacked composition charts (title key -> parts)
    lines: dict[str, list[SeriesSpec]] = {}  # charts with several lines over the years (title key -> series)
    stacked_lines: tuple[str, ...] = ()  # keys of `lines` drawn as stacked areas (parts of a total)
    options: list[OptionSpec] = []
    response_bands: tuple[str, ...] = ()  # option values of the response band, e.g. ("weak", "strong")
    climate_series: list[SeriesSpec] = []  # series with a climate band
    references: dict[str, dict] = {}  # name -> {"label": Text, "results": DataFrame}
    # name of the reference that is computed live as every lever at its lowest setting (`lo`) under the chosen
    # assumptions, so that it follows the climate member and the other options; None: references are fixed tables
    reference_live: str | None = None
    data_gaps: pd.DataFrame | None = None  # columns id, item, current_value, importance, informant
    help: dict[str, Text] = {}  # tooltips by key: preset names, option keys, stack keys, target quantities
    languages: tuple[str, ...] = ("de", "en")  # page languages; the switch is hidden for one language
    sections: list[tuple[Text, list[str]]] = []  # fixed overview sections (used when there are no facets)
    facets: list[Facet] = []  # groupings of the overview; the first is the default
    tags: dict[str, dict[str, str | tuple[str, ...]]] = {}  # chart key -> facet key -> section value(s)
    markers: list[Marker] = []  # years marked on the charts of given series
    external_series: list[ExternalSeries] = []  # values of other sources on the charts of given series
    # charts independent of the run, shown among the overview charts
    context_figures: dict[str, ContextFigure] = {}
    logo: Logo | None = None  # image at the right of the title row; None: no image

    def defaults(self) -> dict[str, float]:
        return {lv.key: 1.0 for lv in self.levers}

    def reference_multipliers(self) -> dict[str, float]:
        """Every lever at its lowest setting: the reference without the strategy."""
        return {lv.key: lv.lo for lv in self.levers}

    def run(self, multipliers: dict[str, float], options: dict[str, str]) -> pd.DataFrame:
        """Results (index year, columns quantities) of one scenario; ``options["band"]`` the response band."""
        raise NotImplementedError

    def run_many(self, scenarios: list[tuple[dict, dict]]) -> list[pd.DataFrame]:
        """Several runs (a city can parallelise)."""
        return [self.run(m, o) for m, o in scenarios]

    def run_climate_band(self, multipliers: dict, options: dict) -> pd.DataFrame | None:
        """Long table (member, year, quantity, value) of `climate_series` over the climate members, or None."""
        return None

    def level_text(self, key: str, m: float, lang: str) -> str:
        """The lever at multiple m in natural units (default: the strategy level and the multiple)."""
        lv = next(lv for lv in self.levers if lv.key == key)
        base = tr(lv.level, lang)
        return f"{m:.2f} × {base}" if base else f"{m:.2f} ×"


OTHER: Text = {"de": "Weitere", "en": "Other"}


def chart_keys(adapter: StrategyAdapter) -> list[str]:
    """Keys of the overview charts (pathway quantities and stack keys) in the order the adapter tags them."""
    known = (
        [s.quantity for s in adapter.pathways]
        + list(adapter.stacks)
        + list(adapter.lines)
        + list(adapter.context_figures)
    )
    return [k for k in adapter.tags if k in known] + [k for k in known if k not in adapter.tags]


def overview_sections(
    adapter: StrategyAdapter, facet: str | None = None, keys: list[str] | None = None
) -> list[tuple[Text, list[str], bool]]:
    """Sections as (title, keys, open). With facets, a key goes into every section its tags name for the chosen
    facet (untagged keys into "Other", closed); without, the fixed `sections`, open. ``keys`` (default: the
    overview charts) may carry a prefix, "prefix:key"; the tags of the part after the last ":" apply, so that the
    other views (bands, contributions, comparison, target table) are grouped like the overview."""
    keys = chart_keys(adapter) if keys is None else list(keys)

    def tags(k: str) -> dict:  # keys of other views carry a prefix, "prefix:key"
        return adapter.tags.get(k.rsplit(":", 1)[-1], {})

    f = next((x for x in adapter.facets if x.key == facet), adapter.facets[0] if adapter.facets else None)
    if f is None:
        if not adapter.sections:
            return [({}, keys, True)]
        out = [
            (title, [k for k in keys if k.rsplit(":", 1)[-1] in ks], True) for title, ks in adapter.sections
        ]
        placed = {k for _, ks, _ in out for k in ks}
        rest = [k for k in keys if k not in placed]
        return [x for x in out if x[1]] + ([(OTHER, rest, False)] if rest else [])
    out = []
    for value, title in f.values:
        ks = []
        for k in keys:
            v = tags(k).get(f.key)
            if v == value or (isinstance(v, tuple) and value in v):
                ks.append(k)
        if ks:
            out.append((title, ks, value in f.open))
    rest = [k for k in keys if f.key not in tags(k)]
    if rest:
        out.append((OTHER, rest, False))
    return out


def display(results: pd.DataFrame, s: SeriesSpec) -> pd.Series:
    """A series as shown: scaled, or as % change against its reference year."""
    v = results[s.quantity].astype(float)
    if s.relative_to is not None:
        return 100.0 * (v / float(v.loc[s.relative_to]) - 1.0)
    return v * s.scale


def target_value(results: pd.DataFrame, t: TargetSpec) -> float:
    v = float(results.loc[t.year, t.quantity])
    if t.relative_to is not None:
        v = v / float(results.loc[t.relative_to, t.quantity]) - 1.0
    return v


def is_met(margin: float, target: TargetSpec) -> bool:
    """Met within the solver tolerance (0.05 pp for changes, 1e-4 relative for levels)."""
    tol = 5e-4 if target.relative_to is not None else 1e-4 * max(1.0, abs(target.value))
    return bool(margin >= -tol)


def margins(results: pd.DataFrame, targets: list[TargetSpec]) -> pd.DataFrame:
    """Margin of each target (>= 0: met), in the target's unit."""
    rows = []
    for t in targets:
        if t.year not in results.index or t.quantity not in results.columns:
            continue
        v = target_value(results, t)
        rows.append(
            {
                "quantity": t.quantity,
                "year": t.year,
                "target": t.value,
                "model": v,
                "hard": t.hard,
                "margin": (t.value - v) if t.bound == "max" else (v - t.value),
            }
        )
    return pd.DataFrame(rows)


def target_status(
    central: pd.DataFrame,
    targets: list[TargetSpec],
    bands: dict[str, pd.DataFrame] | None = None,
    climate: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Per target: central model value and margin, the margins in each response band and the lowest margin over
    the climate members (where the climate band covers the target's quantity)."""
    out = margins(central, targets)
    if out.empty:
        return out
    for name, res in (bands or {}).items():
        out[f"margin_{name}"] = margins(res, targets).margin.to_numpy()
    if climate is not None and not climate.empty:
        lows = []
        for t in targets:
            sub = climate[climate.quantity == t.quantity]
            if sub.empty or t.year not in central.index:
                lows.append(np.nan)
                continue
            vals = []
            for _, g in sub.groupby("member"):
                s = g.set_index("year").value
                if t.year not in s.index or (t.relative_to is not None and t.relative_to not in s.index):
                    continue
                v = (
                    float(s.loc[t.year]) / float(s.loc[t.relative_to]) - 1
                    if t.relative_to
                    else float(s.loc[t.year])
                )
                vals.append((t.value - v) if t.bound == "max" else (v - t.value))
            lows.append(min(vals) if vals else np.nan)
        out["margin_climate_min"] = lows
    return out


def contributions(
    adapter: StrategyAdapter, multipliers: dict, options: dict, targets: list[TargetSpec]
) -> pd.DataFrame:
    """One-at-a-time contribution of each lever: change of each target value when the lever is set to its
    reference (m = 0, or its lower bound) and the others stay (positive: the lever helps a "max" target)."""
    base = adapter.run(multipliers, options)
    runs = [({**multipliers, lv.key: max(lv.lo, 0.0)}, options) for lv in adapter.levers]
    results = adapter.run_many(runs)
    rows = []
    for lv, res in zip(adapter.levers, results, strict=True):
        for t in targets:
            if t.year not in res.index:
                continue
            d = target_value(res, t) - target_value(base, t)
            rows.append(
                {
                    "lever": lv.key,
                    "quantity": t.quantity,
                    "year": t.year,
                    "contribution": d if t.bound == "max" else -d,
                }
            )
    return pd.DataFrame(rows)
