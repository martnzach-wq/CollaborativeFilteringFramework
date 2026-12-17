"""Strategy dashboard (D66) on a synthetic adapter: margins, bands, contributions, figures and app layout."""

import pandas as pd
import pytest

from regsim.app.strategy_adapter import (
    LeverSpec,
    OptionSpec,
    SeriesSpec,
    StrategyAdapter,
    TargetSpec,
    contributions,
    margins,
    target_status,
)

YEARS = list(range(2019, 2051))


class Toy(StrategyAdapter):
    title = {"de": "Testdashboard", "en": "Test dashboard"}
    sectors = {"mob": {"de": "Mobilität", "en": "Mobility"}, "heat": {"de": "Hitze", "en": "Heat"}}
    levers = [
        LeverSpec("pricing", "mob", {"de": "Bepreisung", "en": "Pricing"}, level={"en": "EUR 2 per trip"}),
        LeverSpec(
            "trees",
            "heat",
            {"de": "Bäume", "en": "Trees"},
            effect="modelled",
            confidence="assumed",
            gaps=("G1",),
        ),
    ]
    presets = {
        "plan": {"label": {"en": "Plan"}, "multipliers": {"pricing": 1.0, "trees": 1.0}},
        "double": {"label": {"en": "Double"}, "multipliers": {"pricing": 2.0, "trees": 2.0}},
    }
    targets = [
        TargetSpec("emissions", 2030, -0.5, {"en": "emissions"}, relative_to=2019),
        TargetSpec("heat", 2050, 0.0, {"en": "heat"}, relative_to=2025),
        TargetSpec("car_share", 2030, 0.15, {"en": "car share"}, hard=False),
    ]
    pathways = [SeriesSpec("emissions", {"en": "Emissions"}, {"en": "% vs 2019"}, relative_to=2019)]
    stacks = {"mob": [SeriesSpec("emissions", {"en": "all"}, {"en": "kt"})]}
    options = [OptionSpec("climate", {"en": "climate"}, (("a", {"en": "A"}), ("b", {"en": "B"})), "a")]
    response_bands = ("weak", "strong")
    climate_series = [SeriesSpec("heat", {"en": "Heat"}, {"en": "deaths"})]

    def run(self, multipliers, options):
        f = {"weak": 0.5, "strong": 1.5}.get(options.get("band"), 1.0)
        p, tr_ = multipliers.get("pricing", 1.0), multipliers.get("trees", 1.0)
        e = [
            100.0 * (1 - f * 0.3 * p * max(0, y - 2019) / 11) if y <= 2030 else 100.0 * (1 - f * 0.3 * p)
            for y in YEARS
        ]
        h = [100.0 * (1 + 0.01 * (y - 2025) - 0.004 * tr_ * max(0, y - 2025)) for y in YEARS]
        return pd.DataFrame({"emissions": e, "heat": h, "car_share": [0.2] * len(YEARS)}, index=YEARS)

    def run_climate_band(self, multipliers, options):
        base = self.run(multipliers, options)
        rows = [
            {"member": m, "year": y, "quantity": "heat", "value": base.loc[y, "heat"] * k}
            for m, k in (("cool", 0.9), ("hot", 1.2))
            for y in YEARS
            if y >= 2025
        ]
        return pd.DataFrame(rows)


def test_margins_and_status_with_bands():
    a = Toy()
    central = a.run(a.defaults(), {})
    m = margins(central, a.targets)
    assert m.loc[0, "model"] == pytest.approx(-0.3)  # -30 % in 2030
    assert m.loc[0, "margin"] == pytest.approx(-0.2)  # target -50 %: missed by 20 pp
    st = target_status(
        central,
        a.targets,
        {b: a.run(a.defaults(), {"band": b}) for b in a.response_bands},
        a.run_climate_band(a.defaults(), {}),
    )
    assert st.loc[0, "margin_strong"] == pytest.approx(-0.05)
    assert st.loc[1, "margin_climate_min"] == pytest.approx(
        st.loc[1, "margin"]
    )  # scaling keeps relative change
    assert not st.loc[2, "hard"]


def test_contributions_point_to_the_helpful_lever():
    a = Toy()
    c = contributions(a, a.defaults(), {}, [x for x in a.targets if x.hard])
    em = c[(c.quantity == "emissions")].set_index("lever").contribution
    assert em["pricing"] > 0 and em["trees"] == pytest.approx(0.0)
    heat = c[(c.quantity == "heat")].set_index("lever").contribution
    assert heat["trees"] > 0


def test_figures_and_app_build():
    pytest.importorskip("dash")
    from regsim.app.strategy_dash import (
        create_strategy_app,
        fig_climate,
        fig_contributions,
        fig_series,
        status_rows,
    )

    a = Toy()
    central = a.run(a.defaults(), {})
    bands = {b: a.run(a.defaults(), {"band": b}) for b in a.response_bands}
    fig = fig_series(a.pathways[0], central, "de", bands, None, a.targets)
    assert len(fig.data) == 5  # band (2), model (smoothed line and its yearly hover points), targets
    line, points = fig.data[2], fig.data[3]
    assert len(line.x) > len(points.x) and line.hoverinfo == "skip"
    for x, y in zip(points.x, points.y, strict=True):  # the smoothed line passes through every yearly value
        assert abs(line.y[list(line.x).index(x)] - y) < 1e-9
    fig = fig_climate(a.climate_series[0], a.run_climate_band(a.defaults(), {}), central, "en")
    assert len(fig.data) == 6  # climate band (2), median and model, each with its yearly hover points
    c = contributions(a, a.defaults(), {}, a.targets[:1])
    assert len(fig_contributions(c, "emissions", 2030, {}, "x").data) == 1
    rows = status_rows(target_status(central, a.targets), a.targets, "de")
    assert rows[0]["status"].startswith("✗") and rows[2]["kind"] == "berichtet"
    app = create_strategy_app(a, lang="en")
    assert app.server is not None
    text = str(app.layout)
    assert "Test dashboard" in text and "Pricing" in text and "G1" in text


def test_overview_sections_by_facet():
    from regsim.app.strategy_adapter import Facet, overview_sections

    a = Toy()
    assert overview_sections(a) == [({}, ["emissions", "mob"], True)]
    a.facets = [
        Facet(
            "goal",
            {"en": "Goal"},
            (("mitigation", {"en": "Mitigation"}), ("adaptation", {"en": "Adaptation"})),
            open=("mitigation",),
        ),
        Facet("sector", {"en": "Sector"}, (("transport", {"en": "Transport"}),)),
    ]
    a.tags = {
        "mob": {"goal": "mitigation", "sector": "transport"},
        "emissions": {"goal": ("mitigation", "adaptation")},
    }
    goal = overview_sections(a, "goal")
    assert [(s[1], s[2]) for s in goal] == [(["mob", "emissions"], True), (["emissions"], False)]
    sector = overview_sections(a, "sector")
    assert [s[1] for s in sector] == [["mob"], ["emissions"]] and sector[1][0]["en"] == "Other"


def test_markers_and_context_figures():
    pytest.importorskip("dash")
    import plotly.graph_objects as go

    from regsim.app.strategy_adapter import ContextFigure, Marker, chart_keys
    from regsim.app.strategy_dash import create_strategy_app, fig_series

    a = Toy()
    a.markers = [Marker(2032, {"en": "weather year"}, ("emissions",), {"en": "another model"})]
    a.context_figures = {"other_model": ContextFigure(lambda lg: go.Figure(layout={"title": {"text": lg}}))}
    central = a.run(a.defaults(), {})
    fig = fig_series(a.pathways[0], central, "en", markers=a.markers)
    assert [s.x0 for s in fig.layout.shapes] == [2032]
    assert fig.layout.annotations[0].text == "weather year"
    plain = fig_series(a.pathways[0], central, "en")
    assert not plain.layout.shapes  # no marker without the adapter's markers
    assert chart_keys(a)[-1] == "other_model"
    assert create_strategy_app(a, lang="en").server is not None


def test_external_series_on_its_chart_only():
    pytest.importorskip("dash")
    from regsim.app.strategy_adapter import ExternalSeries
    from regsim.app.strategy_dash import fig_series

    a = Toy()
    ext = [ExternalSeries(a.pathways[0].quantity, {"en": "other model"}, ((2019, 10.0), (2030, 5.0)))]
    central = a.run(a.defaults(), {})
    fig = fig_series(a.pathways[0], central, "en", external=ext)
    other = [d for d in fig.data if d.name == "other model"]
    assert len(other) == 1 and list(other[0].x) == [2019, 2030]
    assert list(other[0].y) == [0.0, -50.0]  # the chart shows % change against 2019, the series too
    assert not [d for d in fig_series(a.pathways[0], central, "en").data if d.name == "other model"]
    assert other[0].visible is True
    hid = [
        ExternalSeries(
            a.pathways[0].quantity, {"en": "hidden"}, ((2019, 10.0),), symbol="diamond", hidden=True
        )
    ]
    h = [d for d in fig_series(a.pathways[0], central, "en", external=hid).data if d.name == "hidden"][0]
    assert h.visible == "legendonly" and h.marker.symbol == "diamond"


def test_baseline_drawn_on_every_chart_kind():
    pytest.importorskip("dash")
    from regsim.app.strategy_dash import fig_lines, fig_series, fig_stack

    a = Toy()
    central = a.run({"pricing": 1.2, "trees": 1.0}, {})
    base = ("Plan, unchanged", a.run(a.defaults(), {}))
    names = lambda fig: [d.name for d in fig.data]  # noqa: E731
    assert "Plan, unchanged" not in names(fig_series(a.pathways[0], central, "en"))
    fig = fig_series(a.pathways[0], central, "en", baseline=base)
    assert "Plan, unchanged" in names(fig)  # a smoothed line and its yearly hover points
    parts = [
        SeriesSpec("emissions", {"en": "e"}, {"en": "kt"}),
        SeriesSpec("heat", {"en": "h"}, {"en": "kt"}),
    ]
    for stacked in (False, True):
        fig = fig_lines(parts, central, "t", "en", stacked=stacked, baseline=base)
        traces = [d for d in fig.data if d.name == "Plan, unchanged"]
        assert len(traces) >= 2 and sum(d.showlegend is not False for d in traces) == 1
    fig = fig_stack(parts, central, "t", "en", baseline=base)
    assert names(fig).count("Plan, unchanged") == 1


def test_stack_overlay_is_a_line_not_a_bar():
    pytest.importorskip("dash")
    from regsim.app.strategy_dash import fig_stack

    a = Toy()
    central = a.run(a.defaults(), {})
    parts = [
        SeriesSpec("emissions", {"en": "e"}, {"en": "kt"}),
        SeriesSpec("heat", {"en": "import"}, {"en": "kt"}, overlay=True),
    ]
    fig = fig_stack(parts, central, "t", "en", baseline=("Plan", central))
    bars = [d for d in fig.data if d.type == "bar"]
    line = [d for d in fig.data if d.name == "import"]
    assert [d.name for d in bars] == ["e"]
    assert len(line) == 1 and line[0].mode == "lines+markers"
    assert list(line[0].y) == list(central.loc[[int(x) for x in line[0].x], "heat"])


def test_stack_signed_part_split_into_import_and_export():
    pytest.importorskip("dash")
    from regsim.app.strategy_dash import fig_stack, y_extent

    a = Toy()
    central = a.run(a.defaults(), {})
    central["net"] = [(-50.0 if y < 2030 else 30.0) for y in central.index]
    parts = [
        SeriesSpec("emissions", {"en": "local"}, {"en": "GWh"}),
        SeriesSpec("net", {"en": "Net import"}, {"en": "GWh"}, negative={"en": "Net export"}),
    ]
    fig = fig_stack(parts, central, "t", "en", baseline=("Plan", central))
    bars = {d.name: d for d in fig.data if d.type == "bar"}
    assert list(bars) == ["local", "Net import", "Net export"]
    years = [int(x) for x in bars["Net import"].x]
    assert list(bars["Net import"].y) == [max(central.loc[y, "net"], 0.0) for y in years]
    assert list(bars["Net export"].y) == [min(central.loc[y, "net"], 0.0) for y in years]
    assert fig.layout.barmode == "relative" and y_extent(fig)[0] == -50.0
    central["net"] = 30.0  # no export at any milestone: no export bar
    assert "Net export" not in [d.name for d in fig_stack(parts, central, "t", "en").data]


def test_stack_parts_beyond_the_palette_are_hatched():
    pytest.importorskip("dash")
    from regsim.app.strategy_dash import SERIES, fig_stack

    a = Toy()
    central = a.run(a.defaults(), {})
    parts = [SeriesSpec("emissions", {"en": f"p{i}"}, {"en": "kt"}) for i in range(len(SERIES) + 1)]
    bars = [d for d in fig_stack(parts, central, "t", "en").data if d.type == "bar"]
    assert [d.marker.pattern.shape for d in bars] == [""] * len(SERIES) + ["/"]


def test_description_under_the_title():
    pytest.importorskip("dash")
    from regsim.app.strategy_dash import create_strategy_app

    a = Toy()
    a.description = {"en": "What this page shows."}
    assert "What this page shows." in str(create_strategy_app(a, lang="en").layout)


def test_logo_in_the_title_row_only_when_set():
    pytest.importorskip("dash")
    from regsim.app.strategy_adapter import Logo
    from regsim.app.strategy_dash import create_strategy_app

    a = Toy()
    assert "'logo'" not in str(create_strategy_app(a, lang="en").layout)
    a.logo = Logo(
        "data:image/svg+xml;base64,PHN2Zy8+", {"en": "Institute"}, height=32, href="https://example.org"
    )
    layout = str(create_strategy_app(a, lang="en").layout)
    assert (
        "data:image/svg+xml;base64,PHN2Zy8+" in layout
        and "Institute" in layout
        and "https://example.org" in layout
    )


def test_y_axis_only_widens_and_keeps_a_minimum_span():
    import plotly.graph_objects as go

    from regsim.app.strategy_dash import hold_y, y_extent, y_range

    flat = go.Figure(go.Scatter(x=[2019, 2020, 2021], y=[0.76, 0.76, 0.7600001]))
    lo, hi = y_range(y_extent(flat))
    assert hi - lo >= 0.1 * 0.76  # rounding of a flat line does not fill the chart
    wide = go.Figure(go.Scatter(x=[2019, 2050], y=[0.5, 0.9]))
    rng = hold_y(wide)
    narrow = go.Figure(go.Scatter(x=[2019, 2050], y=[0.6, 0.7], visible="legendonly"))
    assert hold_y(narrow, rng) == rng  # switching back keeps the wider scale
    higher = go.Figure(go.Scatter(x=[2019, 2050], y=[0.6, 1.2]))
    new = hold_y(higher, rng)
    assert new[0] == rng[0] and new[1] > 1.2  # zooms out where needed
    assert higher.layout.yaxis.autorange is False


def test_y_extent_of_stacked_bars_with_whiskers():
    import plotly.graph_objects as go

    from regsim.app.strategy_dash import y_extent

    fig = go.Figure([go.Bar(x=[2030], y=[2.0]), go.Bar(x=[2030], y=[3.0])])
    fig.add_trace(
        go.Scatter(x=[2030], y=[5.0], error_y={"type": "data", "array": [1.0], "arrayminus": [0.5]})
    )
    fig.update_layout(barmode="stack")
    assert y_extent(fig) == (0.0, 6.0)


def test_charts_with_categories_or_subplots_keep_their_y_axes():
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from regsim.app.strategy_dash import hold_y, y_extent

    dumbbell = go.Figure(go.Scatter(x=[10.0, 12.0], y=["PV", "PV"], mode="lines"))
    assert y_extent(dumbbell) is None
    assert hold_y(dumbbell, [0.0, 1.0]) == [0.0, 1.0]
    assert dumbbell.layout.yaxis.range is None
    panels = make_subplots(rows=2, cols=1)
    panels.add_trace(go.Scatter(x=[1, 2], y=[1.0, 2.0]), row=1, col=1)
    panels.add_trace(go.Scatter(x=[1, 2], y=[3.0, 4.0]), row=2, col=1)
    assert y_extent(panels) is None
