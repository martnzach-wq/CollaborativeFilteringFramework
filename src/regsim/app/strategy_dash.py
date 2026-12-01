"""Strategy dashboard (merge step M5, decision D66): levers of a local strategy as multiples of its stated level,
live model runs, targets and margins, response and climate bands kept apart, lever contributions, scenario
comparison and the assumptions behind each lever. City-independent; a city supplies a `StrategyAdapter`.

Run with ``create_strategy_app(adapter).run()``; ``app.server`` is the WSGI application for a server.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd
import plotly.graph_objects as go

from regsim.app.strategy_adapter import (
    SeriesSpec,
    StrategyAdapter,
    TargetSpec,
    chart_keys,
    contributions,
    display,
    is_met,
    overview_sections,
    target_status,
    target_value,
    tr,
)

# reference palette (dataviz skill): categorical slots in fixed order, status colours reserved
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
C_SCEN, C_REF, C_CLIM = SERIES[0], "#8a8984", SERIES[1]
BAND_RESP, BAND_CLIM = "rgba(37,125,224,0.16)", "rgba(244,114,48,0.18)"
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
MILESTONES = (2019, 2025, 2030, 2035, 2040, 2050)

TEXT = {
    "language": {"de": "Sprache", "en": "Language"},
    "preset": {"de": "Szenario laden", "en": "Load a scenario"},
    "bands": {"de": "Bandbreiten", "en": "Bands"},
    "band_response": {"de": "Reaktionsband (schwach / stark)", "en": "Response band (weak / strong)"},
    "band_climate": {
        "de": "Klimaband (alle Klimamodelle und Szenarien)",
        "en": "Climate band (all climate members)",
    },
    "levers": {
        "de": "Hebel (Vielfache m des Strategie-Niveaus)",
        "en": "Levers (multiples m of the strategy level)",
    },
    "options": {"de": "Annahmen", "en": "Assumptions"},
    "tab_overview": {"de": "Übersicht", "en": "Overview"},
    "tab_targets": {"de": "Ziele und Reserven", "en": "Targets and margins"},
    "tab_bands": {"de": "Bandbreiten", "en": "Bands"},
    "tab_contrib": {"de": "Beiträge der Hebel", "en": "Lever contributions"},
    "tab_compare": {"de": "Vergleich", "en": "Compare"},
    "tab_gaps": {"de": "Annahmen und Datenlücken", "en": "Assumptions and data gaps"},
    "met": {"de": "erreicht", "en": "met"},
    "missed": {"de": "verfehlt", "en": "missed"},
    "hard": {"de": "hart", "en": "hard"},
    "reported": {"de": "berichtet", "en": "reported"},
    "central": {"de": "zentral", "en": "central"},
    "target": {"de": "Ziel", "en": "Target"},
    "model": {"de": "Modell", "en": "Model"},
    "margin": {"de": "Reserve", "en": "Margin"},
    "year": {"de": "Jahr", "en": "Year"},
    "climate_min": {"de": "Klima, ungünstigstes Mitglied", "en": "climate, worst member"},
    "compute": {"de": "Beiträge berechnen", "en": "Compute contributions"},
    "contrib_note": {
        "de": "Änderung des Zielwerts, wenn der Hebel auf seine Referenz (m = 0) gesetzt wird; positiv: der Hebel "
        "hilft dem Ziel. Ein Modelllauf je Hebel.",
        "en": "Change of the target value when the lever is set to its reference (m = 0); positive: the lever "
        "helps the target. One model run per lever.",
    },
    "compare_pick": {"de": "Szenarien zum Vergleich", "en": "Scenarios to compare"},
    "current": {"de": "aktuelle Einstellung", "en": "current setting"},
    "effect_modelled": {"de": "modelliert", "en": "modelled"},
    "effect_stated effect": {"de": "gesetzte Wirkung", "en": "stated effect"},
    "effect_exogenous path": {"de": "exogener Pfad", "en": "exogenous path"},
    "conf_stated": {"de": "festgelegt", "en": "stated"},
    "conf_derived": {"de": "abgeleitet", "en": "derived"},
    "conf_assumed": {"de": "angenommen", "en": "assumed"},
    "gaps": {"de": "Datenlücken", "en": "data gaps"},
    "band_legend_resp": {"de": "Reaktionsband", "en": "response band"},
    "band_legend_clim": {"de": "Klimaband (min–max)", "en": "climate band (min–max)"},
    "climate_median": {"de": "Median der Klimamitglieder", "en": "median of the climate members"},
    "band_weak": {"de": "schwache Reaktion", "en": "weak response"},
    "band_strong": {"de": "starke Reaktion", "en": "strong response"},
    "h_levers": {
        "de": "Jeder Regler setzt eine Maßnahme als Vielfaches m ihres Niveaus in der Strategie: m = 0 ist die "
        "Referenz ohne die Maßnahme, m = 1 das Strategie-Niveau, darüber mehr oder schneller. Die Zeile darunter "
        "zeigt den Wert in natürlichen Einheiten.",
        "en": "Each slider sets a measure as a multiple m of its strategy level: m = 0 is the reference without the "
        "measure, m = 1 the strategy level, above it more or faster. The line below shows the value in natural units.",
    },
    "h_effect_modelled": {
        "de": "Modelliert: Das Modell schätzt die Wirkung (Verhalten, Physik); die Unsicherheit zeigt das Reaktionsband.",
        "en": "Modelled: the model estimates the effect (behaviour, physics); the response band shows its uncertainty.",
    },
    "h_effect_stated effect": {
        "de": "Gesetzte Wirkung: Die Größe der Wirkung kommt aus Literatur oder Annahme; das Modell trägt sie weiter.",
        "en": "Stated effect: the size of the effect comes from literature or an assumption; the model carries it on.",
    },
    "h_effect_exogenous path": {
        "de": "Exogener Pfad: Der Verlauf selbst ist eine Eingabe (z. B. Flottenanteil, Heizungstausch); das Modell "
        "rechnet die Folgen für Energie und Emissionen.",
        "en": "Exogenous path: the trajectory itself is an input (e.g. fleet share, heating switch); the model computes "
        "its consequences for energy and emissions.",
    },
    "h_conf": {
        "de": "Herkunft des Strategie-Niveaus: festgelegt (im Dokument beziffert), abgeleitet (aus Zielen berechnet), "
        "angenommen (keine Zahl im Dokument).",
        "en": "Origin of the strategy level: stated (quantified in the document), derived (computed from targets), "
        "assumed (no number in the document).",
    },
    "h_gaps": {
        "de": "Einträge im Datenlücken-Register, die diesen Hebel betreffen (Reiter Annahmen und Datenlücken).",
        "en": "Entries of the data-gap register for this lever (tab Assumptions and data gaps).",
    },
    "h_preset": {
        "de": "Lädt eine Einstellung aller Hebel, z. B. eine Lösung der Rückrechnung. Danach lassen sich die Regler frei "
        "verändern.",
        "en": "Loads a setting of all levers, e.g. a backcast solution. The sliders can be changed freely afterwards.",
    },
    "h_bands": {
        "de": "Reaktionsband: wie stark Menschen auf Maßnahmen reagieren (übertragen aus anderen Städten, schwach bis "
        "stark); wirkt auf Mobilität und Emissionen. Klimaband: alle Klimamodelle und Emissionsszenarien; wirkt auf "
        "Hitze. Die beiden werden getrennt gezeigt.",
        "en": "Response band: how strongly people respond to measures (transferred from other cities, weak to strong); "
        "acts on mobility and emissions. Climate band: all climate models and emission scenarios; acts on heat. The "
        "two are shown apart.",
    },
    "h_targets_marker": {
        "de": "Zielmarken: gefüllt = hartes Ziel, offen = berichtetes Ziel; grün = erreicht, rot = verfehlt "
        "(zentraler Lauf).",
        "en": "Target markers: filled = hard target, open = reported target; green = met, red = missed (central run).",
    },
    "intro_overview": {
        "de": "Ergebnisse der aktuellen Einstellung. Oben der Status aller Ziele (hart: durchgezogen, berichtet: "
        "gestrichelt), darunter die Pfade mit Zielmarken und der Referenz ohne Strategie. Zeigt die Maus auf ein Ziel, "
        "wird seine Marke hervorgehoben, und umgekehrt.",
        "en": "Results of the current setting. At the top the status of all targets (hard: solid, reported: dashed), "
        "below the pathways with target markers and the reference without strategy. Pointing at a target highlights "
        "its marker, and vice versa.",
    },
    "intro_targets": {
        "de": "Reserve = Abstand zum Ziel (positiv: erreicht). Hart = Ziel, auf das die Rückrechnung löst; berichtet = "
        "zur Information. Spalten je Reaktionsband und für das ungünstigste Klimamodell, wenn die Bänder aktiv sind.",
        "en": "Margin = distance to the target (positive: met). Hard = target the backcast solves for; reported = for "
        "information. Columns for each response band and the worst climate member when the bands are on.",
    },
    "intro_bands": {
        "de": "Bänder einschalten (oben bei Bandbreiten). Blau: Reaktionsband um die Pfade. Orange: Spannweite über "
        "alle Klimamodelle und Szenarien.",
        "en": "Switch the bands on (top, Bands). Blue: response band around the pathways. Orange: range over all "
        "climate models and scenarios.",
    },
    "intro_compare": {
        "de": "Vergleicht die aktuelle Einstellung mit bis zu drei Szenarien: Pfade und Hebel-Faktoren.",
        "en": "Compares the current setting with up to three scenarios: pathways and lever multipliers.",
    },
    "intro_gaps": {
        "de": "Annahmen und fehlende Daten hinter den Hebeln, mit möglichen Auskunftgebern (Datenlücken-Register).",
        "en": "Assumptions and missing data behind the levers, with possible informants (data-gap register).",
    },
    "intro_contrib": {
        "de": "Welcher Hebel trägt wie viel zu jedem harten Ziel bei: Änderung des Zielwerts, wenn nur dieser Hebel auf "
        "seine Referenz (m = 0) gesetzt wird. Positiv: der Hebel hilft dem Ziel.",
        "en": "How much each lever contributes to each hard target: change of the target value when only this lever is "
        "set to its reference (m = 0). Positive: the lever helps the target.",
    },
    "h_chips": {
        "de": "Alle Ziele mit Abstand zum Ziel in Klammern. Mit der Maus auf ein Ziel zeigen, um seine Marke in den "
        "Grafiken hervorzuheben (und umgekehrt).",
        "en": "All targets with the margin in brackets. Point at a target to highlight its marker in the charts (and "
        "vice versa).",
    },
    "h_col_target": {"de": "Zielwert im Zieljahr.", "en": "Target value in the target year."},
    "h_col_model": {
        "de": "Modellwert im zentralen Lauf (aktuelle Einstellung, gewähltes Klimamodell, zentrale Reaktion).",
        "en": "Model value in the central run (current setting, chosen climate member, central response).",
    },
    "h_col_margin": {
        "de": "Abstand zum Ziel in der Einheit des Ziels; positiv: erreicht, negativ: verfehlt.",
        "en": "Distance to the target in the target's unit; positive: met, negative: missed.",
    },
    "h_col_band": {
        "de": "Reserve, wenn die Menschen schwächer bzw. stärker reagieren (Reaktionsband).",
        "en": "Margin when people respond more weakly or more strongly (response band).",
    },
    "h_col_climate": {
        "de": "Kleinste Reserve über alle Klimamodelle und Szenarien (Klimaband).",
        "en": "Lowest margin over all climate models and scenarios (climate band).",
    },
    "h_kind": {
        "de": "hart: die Rückrechnung muss es erreichen; berichtet: zur Information.",
        "en": "hard: the backcast must meet it; reported: for information.",
    },
    "kind": {"de": "Art", "en": "Kind"},
    "status": {"de": "Status", "en": "Status"},
    "hard_targets": {"de": "Harte Ziele", "en": "Hard targets"},
    "reported_targets": {"de": "Berichtete Ziele", "en": "Reported targets"},
    "gap_id": {"de": "Nr.", "en": "ID"},
    "gap_area": {"de": "Bereich", "en": "Area"},
    "gap_item": {"de": "Annahme bzw. fehlende Größe", "en": "Assumption or missing quantity"},
    "gap_current_value": {"de": "Derzeit im Modell", "en": "Currently in the model"},
    "gap_tag": {"de": "Herkunft", "en": "Evidence"},
    "gap_importance": {"de": "Bedeutung", "en": "Importance"},
    "gap_informant": {"de": "Mögliche Auskunftgeber", "en": "Possible informants"},
    "gap_question": {"de": "Frage", "en": "Question"},
    "h_gap_tag": {
        "de": "D = Daten Wien, L = Literatur oder amtliche Quelle, T = aus Tallinn/KNOWING übernommen, A = Annahme; "
        "‚gap' = Daten fehlen.",
        "en": "D = Vienna data, L = literature or official source, T = taken over from Tallinn/KNOWING, A = assumption; "
        "'gap' = data missing.",
    },
    "imp_high": {"de": "hoch", "en": "high"},
    "imp_medium": {"de": "mittel", "en": "medium"},
    "imp_low": {"de": "gering", "en": "low"},
    "area_mobility": {"de": "Mobilität", "en": "mobility"},
    "area_energy": {"de": "Energie", "en": "energy"},
    "area_heat_health": {"de": "Hitze und Gesundheit", "en": "heat and health"},
    "area_strategy": {"de": "Strategie", "en": "strategy"},
    "target_value": {"de": "Zielwert", "en": "Target value"},
    "group_by": {"de": "Gliederung nach:", "en": "Group by:"},
    "h_group_by": {
        "de": "Dieselben Grafiken, anders gruppiert. Abschnitte lassen sich mit einem Klick auf den Titel auf- und "
        "zuklappen; eine Grafik kann in mehreren Abschnitten stehen.",
        "en": "The same charts, grouped differently. Click a section title to open or close it; a chart can appear in "
        "several sections.",
    },
    "met_legend": {"de": "Ziel erreicht", "en": "target met"},
    "missed_legend": {"de": "Ziel verfehlt", "en": "target missed"},
    "no_climate": {
        "de": "Für diese Stadt ist kein Klimaband hinterlegt.",
        "en": "No climate band for this city.",
    },
}
INTRO = {"fontSize": "12px", "color": INK2, "margin": "8px 0"}
# equally wide charts: as many columns of at least 420 px as fit; a lone chart keeps its column width
GRID_STYLE = {"display": "grid", "gridTemplateColumns": "repeat(auto-fill, minmax(420px, 1fr))"}
SUMMARY = {"fontWeight": 600, "fontSize": "16px", "cursor": "pointer", "margin": "10px 0 4px"}
TABLE = {"fontSize": "12px", "borderCollapse": "collapse", "width": "100%"}
CELL = {"padding": "3px 8px", "borderBottom": f"1px solid {GRID}", "textAlign": "left"}
EFFECT_COLOUR = {"modelled": SERIES[0], "stated effect": SERIES[6], "exogenous path": "#8a8984"}


def t(key: str, lang: str) -> str:
    return tr(TEXT.get(key, key), lang)


def target_id(tg: TargetSpec) -> str:
    """Key that links a target's text and its chart marker (see assets/target_link.js)."""
    return f"{tg.quantity}|{tg.year}"


def _layout(fig: go.Figure, title: str, unit: str = "") -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"size": 14, "color": INK}, "x": 0, "xanchor": "left"},
        font={"family": FONT, "color": INK2, "size": 12},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin={"l": 56, "r": 16, "t": 40, "b": 36},
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.18, "x": 0},
        height=320,
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_text=unit, title_font={"size": 11})
    return fig


# ---- figures (pure functions) -------------------------------------------------------------------------------


def fig_series(
    spec: SeriesSpec,
    central: pd.DataFrame,
    lang: str,
    bands: dict[str, pd.DataFrame] | None = None,
    references: dict[str, dict] | None = None,
    targets: list[TargetSpec] | None = None,
    climate: pd.DataFrame | None = None,
) -> go.Figure:
    """A pathway: central line, response band (envelope of the bands), climate band (min-max over the climate
    members, a separate envelope), reference lines and target markers."""
    fig = go.Figure()
    y = display(central, spec)
    if bands:
        env = pd.concat([display(r, spec) for r in bands.values()] + [y], axis=1)
        lo, hi = env.min(axis=1), env.max(axis=1)
        fig.add_trace(
            go.Scatter(x=list(hi.index), y=hi.values, line={"width": 0}, hoverinfo="skip", showlegend=False)
        )
        fig.add_trace(
            go.Scatter(
                x=list(lo.index),
                y=lo.values,
                line={"width": 0},
                fill="tonexty",
                fillcolor=BAND_RESP,
                name=t("band_legend_resp", lang),
                hoverinfo="skip",
            )
        )
    if climate is not None and not climate.empty and spec.quantity in set(climate.quantity):
        wide = climate[climate.quantity == spec.quantity].pivot_table(
            index="year", columns="member", values="value"
        )
        members = pd.concat(
            [display(wide[[m]].rename(columns={m: spec.quantity}), spec) for m in wide], axis=1
        )
        clo, chi = members.min(axis=1), members.max(axis=1)
        fig.add_trace(
            go.Scatter(x=list(chi.index), y=chi.values, line={"width": 0}, hoverinfo="skip", showlegend=False)
        )
        fig.add_trace(
            go.Scatter(
                x=list(clo.index),
                y=clo.values,
                line={"width": 0},
                fill="tonexty",
                fillcolor=BAND_CLIM,
                name=t("band_legend_clim", lang),
                hoverinfo="skip",
            )
        )
    for ref in (references or {}).values():
        res = ref["results"]
        if spec.quantity in res.columns:
            r = display(res, spec).dropna()
            fig.add_trace(
                go.Scatter(
                    x=list(r.index),
                    y=r.values,
                    name=tr(ref["label"], lang),
                    line={"color": C_REF, "width": 2, "dash": "dash"},
                )
            )
    fig.add_trace(
        go.Scatter(x=list(y.index), y=y.values, name=t("model", lang), line={"color": C_SCEN, "width": 2})
    )
    pts, ty = [], []
    for tg in targets or []:
        if tg.quantity != spec.quantity:
            continue
        if spec.relative_to is not None and tg.relative_to == spec.relative_to:
            ty.append(100 * tg.value)
        elif spec.relative_to is None and tg.relative_to is None:
            ty.append(tg.value * spec.scale)
        elif spec.relative_to is None and tg.relative_to in central.index:  # change target on a level chart
            ty.append(float(central.loc[tg.relative_to, spec.quantity]) * (1 + tg.value) * spec.scale)
        else:
            continue
        pts.append(tg)
    if pts:
        met = []
        for tg in pts:
            v = target_value(central, tg)
            met.append(is_met((tg.value - v) if tg.bound == "max" else (v - tg.value), tg))
        for flag, colour, key in ((True, GOOD, "met_legend"), (False, CRITICAL, "missed_legend")):
            idx = [i for i, m in enumerate(met) if m == flag]
            if not idx:
                continue
            fig.add_trace(
                go.Scatter(
                    x=[pts[i].year for i in idx],
                    y=[ty[i] for i in idx],
                    mode="markers",
                    name=("✓ " if flag else "✗ ") + t(key, lang),
                    marker={
                        "symbol": ["diamond" if pts[i].hard else "diamond-open" for i in idx],
                        "size": 12,
                        "color": colour,
                        "line": {"color": colour, "width": 2},
                    },
                    text=[t("hard" if pts[i].hard else "reported", lang) for i in idx],
                    customdata=[target_id(pts[i]) for i in idx],
                    hovertemplate="%{y:.1f} (%{text})<extra>" + t(key, lang) + "</extra>",
                )
            )
    return _layout(fig, tr(spec.label, lang), tr(spec.unit, lang))


def fig_stack(
    parts: list[SeriesSpec], central: pd.DataFrame, title: str, lang: str, unit: str = ""
) -> go.Figure:
    """Composition at the milestone years: stacked bars, categorical slots in fixed order, 2px surface gaps."""
    years = [y for y in MILESTONES if y in central.index]
    fig = go.Figure()
    for i, p in enumerate(parts):
        v = display(central, p).loc[years]
        fig.add_trace(
            go.Bar(
                x=[str(y) for y in years],
                y=v.values,
                name=tr(p.label, lang),
                marker={"color": SERIES[i % len(SERIES)], "line": {"color": "#ffffff", "width": 2}},
            )
        )
    fig.update_layout(barmode="stack", bargap=0.3, legend={"traceorder": "normal"})
    _layout(fig, title, unit)
    fig.update_layout(hovermode="x")
    return fig


def fig_lines(
    parts: list[SeriesSpec],
    central: pd.DataFrame,
    title: str,
    lang: str,
    unit: str = "",
    stacked: bool = False,
) -> go.Figure:
    """Several series over the years: lines in the categorical order, or stacked areas for parts of a total."""
    fig = go.Figure()
    for i, p in enumerate(parts):
        if p.quantity not in central.columns:
            continue
        y = display(central, p).dropna()
        colour = SERIES[i % len(SERIES)]
        fig.add_trace(
            go.Scatter(
                x=list(y.index),
                y=y.values,
                name=tr(p.label, lang),
                line={"color": colour, "width": 1 if stacked else 2},
                **({"stackgroup": "one", "fillcolor": colour} if stacked else {}),
            )
        )
    fig.update_layout(legend={"traceorder": "normal"})
    return _layout(fig, title, unit)


def fig_climate(spec: SeriesSpec, climate: pd.DataFrame, central: pd.DataFrame, lang: str) -> go.Figure:
    """Climate band of one series: min-max over the members, their median, and the selected member."""
    sub = climate[climate.quantity == spec.quantity].pivot_table(
        index="year", columns="member", values="value"
    )
    sub = sub * spec.scale
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(sub.index), y=sub.max(axis=1).values, line={"width": 0}, hoverinfo="skip", showlegend=False
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(sub.index),
            y=sub.min(axis=1).values,
            line={"width": 0},
            fill="tonexty",
            fillcolor=BAND_CLIM,
            name=t("band_legend_clim", lang),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(sub.index),
            y=sub.median(axis=1).values,
            name=t("climate_median", lang),
            line={"color": C_CLIM, "width": 2, "dash": "dot"},
        )
    )
    y = display(central, spec).dropna()
    fig.add_trace(
        go.Scatter(x=list(y.index), y=y.values, name=t("model", lang), line={"color": C_SCEN, "width": 2})
    )
    return _layout(fig, tr(spec.label, lang), tr(spec.unit, lang))


def fig_contributions(
    df: pd.DataFrame, quantity: str, year: int, labels: dict[str, str], title: str
) -> go.Figure:
    """Ranked horizontal bars of the lever contributions to one target."""
    sub = df[(df.quantity == quantity) & (df.year == year)].copy()
    sub = sub[sub.contribution.abs() > 1e-9].sort_values("contribution")
    fig = go.Figure(
        go.Bar(
            x=100 * sub.contribution,
            y=[labels.get(k, k) for k in sub.lever],
            orientation="h",
            marker={"color": [C_SCEN if v > 0 else C_REF for v in sub.contribution]},
            hovertemplate="%{y}: %{x:.2f} pp<extra></extra>",
        )
    )
    fig.update_layout(height=max(220, 26 * len(sub) + 80))
    _layout(fig, title, "")
    fig.update_xaxes(title_text="pp", gridcolor=GRID, showgrid=True)
    fig.update_yaxes(showgrid=False)
    fig.update_layout(hovermode="closest")
    return fig


def status_rows(status: pd.DataFrame, targets: list[TargetSpec], lang: str) -> list[dict]:
    """Rows of the target table: label, year, target, model, margins, met / missed (icon + text)."""
    rows = []
    for (_, r), tg in zip(
        status.iterrows(),
        [x for x in targets if (x.quantity, x.year) in set(zip(status.quantity, status.year, strict=True))],
        strict=True,
    ):
        pct = tg.relative_to is not None
        unit = f" {tg.unit}" if tg.unit else ""
        if pct:

            def fmt(v):
                return f"{100 * v:+.1f} %"

            def mfmt(v):
                return f"{100 * v:+.1f} pp"
        else:

            def fmt(v, tg=tg, unit=unit):
                return f"{v * tg.scale:,.3g}{unit}"

            def mfmt(v, tg=tg):
                return f"{v * tg.scale:+,.1f} pp" if tg.unit == "%" else f"{v * tg.scale:+,.3g}"

        met = is_met(r.margin, tg)
        row = {
            "quantity": tg.quantity,
            "label": tr(tg.label, lang),
            "year": tg.year,
            "kind": t("hard" if tg.hard else "reported", lang),
            "target": fmt(tg.value),
            "model": fmt(r.model),
            "margin": mfmt(r.margin),
            "status": ("✓ " + t("met", lang)) if met else ("✗ " + t("missed", lang)),
            "met": bool(met),
            "hard": tg.hard,
            "id": target_id(tg),
        }
        for c in status.columns:
            if c.startswith("margin_") and not pd.isna(r[c]):
                row[c] = mfmt(r[c])
        rows.append(row)
    return rows


# ---- app ---------------------------------------------------------------------------------------------------


def create_strategy_app(adapter: StrategyAdapter, lang: str = "de", title: str | None = None):
    """Dash app around a city adapter; the page language can be switched (de / en)."""
    from dash import ALL, Dash, Input, Output, State, dcc, html, no_update

    app = Dash(__name__, title=title or tr(adapter.title, lang), suppress_callback_exceptions=True)
    levers = {lv.key: lv for lv in adapter.levers}

    @lru_cache(maxsize=256)
    def _run(mkey: tuple, okey: tuple) -> pd.DataFrame:
        return adapter.run(dict(mkey), dict(okey))

    @lru_cache(maxsize=64)
    def _climate(mkey: tuple, okey: tuple):
        return adapter.run_climate_band(dict(mkey), dict(okey))

    def keys(mults: dict, opts: dict) -> tuple[tuple, tuple]:
        return tuple(sorted((k, round(float(v), 4)) for k, v in mults.items())), tuple(sorted(opts.items()))

    def info(text: str) -> html.Span:
        return html.Span(" ⓘ", title=text, style={"cursor": "help", "color": INK2, "fontSize": "12px"})

    def labelled(text: str, help_text: str = "") -> html.Label:
        return html.Label([text, info(help_text) if help_text else ""], style={"fontSize": "12px"})

    def graph(fig, help_text: str = "", gid: dict | None = None) -> html.Div:
        return html.Div(
            [
                html.Div(
                    info(help_text) if help_text else "",
                    style={"position": "absolute", "right": "18px", "top": "8px", "zIndex": 2},
                ),
                dcc.Graph(figure=fig, config={"displaylogo": False}, **({"id": gid} if gid else {})),
            ],
            style={"position": "relative"},
        )

    def chip(text: str, colour: str, help_text: str = "") -> html.Span:
        return html.Span(
            text,
            title=help_text or None,
            style={
                "cursor": "help" if help_text else "default",
                "border": f"1px solid {colour}",
                "color": INK,
                "borderRadius": "8px",
                "padding": "0 6px",
                "fontSize": "11px",
                "marginRight": "4px",
                "borderLeft": f"6px solid {colour}",
                "whiteSpace": "nowrap",
                "display": "inline-block",
            },
        )

    def lever_panel(mults: dict, lg: str):
        out = [html.H4([t("levers", lg), info(t("h_levers", lg))], style={"margin": "4px 0 8px 0"})]
        for sector, slabel in adapter.sectors.items():
            items = []
            for lv in [x for x in adapter.levers if x.sector == sector]:
                m = float(mults.get(lv.key, 1.0))
                marks = {lv.lo: f"{lv.lo:g}", 1: "1", lv.hi: f"{lv.hi:g}"} if lv.lo < 1 < lv.hi else None
                items.append(
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.B(tr(lv.label, lg)),
                                    info(tr(lv.help, lg)) if lv.help else "",
                                    " ",
                                    chip(
                                        t("effect_" + lv.effect, lg),
                                        EFFECT_COLOUR.get(lv.effect, C_REF),
                                        t("h_effect_" + lv.effect, lg),
                                    ),
                                    chip(t("conf_" + lv.confidence, lg), "#c2c2c2", t("h_conf", lg)),
                                    html.Span(
                                        (t("gaps", lg) + ": " + ", ".join(lv.gaps)) if lv.gaps else "",
                                        title=t("h_gaps", lg),
                                        style={"fontSize": "11px", "color": INK2, "cursor": "help"},
                                    ),
                                ]
                            ),
                            dcc.Slider(
                                id={"type": "lever", "key": lv.key},
                                min=lv.lo,
                                max=lv.hi,
                                step=lv.step,
                                value=m,
                                marks=marks,
                                updatemode="mouseup",
                                tooltip={"placement": "bottom"},
                            ),
                            html.Div(
                                adapter.level_text(lv.key, m, lg),
                                id={"type": "cap", "key": lv.key},
                                style={"fontSize": "11px", "color": INK2, "marginBottom": "8px"},
                            ),
                        ]
                    )
                )
            out.append(
                html.Details(
                    [html.Summary(tr(slabel, lg), style={"fontWeight": 600, "cursor": "pointer"}), *items],
                    open=True,
                    style={"marginBottom": "6px"},
                )
            )
        return out

    def gaps_table(lg: str):
        g = adapter.data_gaps
        if g is None or g.empty:
            return html.Div()
        head = [
            h for h in ("id", "area", "item", "current_value", "tag", "importance", "informant") if h in g
        ]
        if lg == "de" and "question_de" in g:
            head.append("question_de")

        def cell(r, h):
            v = r.get(f"{h}_{lg}") if f"{h}_{lg}" in r and not pd.isna(r.get(f"{h}_{lg}")) else r[h]
            if h in ("importance", "area"):
                key = ("imp_" if h == "importance" else "area_") + str(v).replace("-", "_")
                v = t(key, lg) if key in TEXT else v
            return html.Td(str(v), style={**CELL, "verticalAlign": "top"})

        def th(h):
            key = "gap_question" if h == "question_de" else f"gap_{h}"
            return html.Th(
                [t(key, lg), info(t("h_gap_tag", lg)) if h == "tag" else ""],
                style={**CELL, "fontWeight": 600},
            )

        return html.Table(
            [html.Thead(html.Tr([th(h) for h in head]))]
            + [html.Tr([cell(r, h) for h in head]) for _, r in g.iterrows()],
            style=TABLE,
        )

    def page(lg: str, mults: dict, opts: dict, facet: str | None = None):
        option_controls = [
            html.Div(
                [
                    labelled(tr(o.label, lg), tr(adapter.help.get(o.key), lg)),
                    dcc.Dropdown(
                        id={"type": "opt", "key": o.key},
                        options=[{"label": tr(lab, lg), "value": v} for v, lab in o.choices],
                        value=opts.get(o.key, o.default),
                        clearable=False,
                    ),
                ],
                style={"minWidth": "200px", "marginRight": "12px"},
            )
            for o in adapter.options
        ]
        band_opts = []
        if adapter.response_bands:
            band_opts.append({"label": t("band_response", lg), "value": "response"})
        if adapter.climate_series:
            band_opts.append({"label": t("band_climate", lg), "value": "climate"})
        header = html.Div(
            [
                html.H2(tr(adapter.title, lg), style={"margin": "0 16px 0 0"}),
                html.Div(
                    [
                        labelled(t("preset", lg), t("h_preset", lg)),
                        dcc.Dropdown(
                            id="preset",
                            options=[
                                {"label": tr(p["label"], lg), "value": k, "title": tr(p.get("help"), lg)}
                                for k, p in adapter.presets.items()
                            ],
                            value=None,
                        ),
                    ],
                    style={"minWidth": "260px", "marginRight": "12px"},
                ),
                *option_controls,
                html.Div(
                    [
                        labelled(t("bands", lg), t("h_bands", lg)),
                        dcc.Checklist(id="bands", options=band_opts, value=[], style={"fontSize": "12px"}),
                    ]
                ),
            ],
            style={
                "display": "flex",
                "flexWrap": "wrap",
                "alignItems": "flex-end",
                "gap": "4px",
                "marginBottom": "8px",
            },
        )
        grouping = html.Div(
            [
                html.Span(t("group_by", lg) + " ", style={"fontSize": "12px", "fontWeight": 600}),
                dcc.RadioItems(
                    id="facet",
                    options=[{"label": tr(f.label, lg), "value": f.key} for f in adapter.facets],
                    value=facet or (adapter.facets[0].key if adapter.facets else None),
                    inline=True,
                    style={"display": "inline-block", "fontSize": "12px"},
                    inputStyle={"marginLeft": "10px", "marginRight": "4px"},
                ),
                info(t("h_group_by", lg)),
            ],
            style={"margin": "0 0 6px 0", "display": "flex" if len(adapter.facets) > 1 else "none"},
        )
        tabs = dcc.Tabs(
            id="tabs",
            value="overview",
            children=[
                dcc.Tab(
                    label=t("tab_overview", lg),
                    value="overview",
                    children=[
                        html.P([t("intro_overview", lg), info(t("h_targets_marker", lg))], style=INTRO),
                        html.Div(id="status-line", style={"margin": "8px 0"}),
                        dcc.Loading(html.Div(id="overview-graphs")),
                    ],
                ),
                dcc.Tab(
                    label=t("tab_targets", lg),
                    value="targets",
                    children=[
                        html.P(t("intro_targets", lg), style=INTRO),
                        dcc.Loading(html.Div(id="target-table")),
                    ],
                ),
                dcc.Tab(
                    label=t("tab_bands", lg),
                    value="bands",
                    children=[
                        html.P([t("intro_bands", lg), info(t("h_bands", lg))], style=INTRO),
                        dcc.Loading(html.Div(id="band-graphs")),
                    ],
                ),
                dcc.Tab(
                    label=t("tab_contrib", lg),
                    value="contrib",
                    children=[
                        html.P([t("intro_contrib", lg), info(t("contrib_note", lg))], style=INTRO),
                        html.Button(t("compute", lg), id="contrib-run"),
                        dcc.Loading(html.Div(id="contrib-graphs")),
                    ],
                ),
                dcc.Tab(
                    label=t("tab_compare", lg),
                    value="compare",
                    children=[
                        html.P(t("intro_compare", lg), style=INTRO),
                        html.Label(t("compare_pick", lg), style={"fontSize": "12px"}),
                        dcc.Dropdown(
                            id="compare-pick",
                            multi=True,
                            value=[],
                            options=[
                                {"label": tr(p["label"], lg), "value": k} for k, p in adapter.presets.items()
                            ],
                        ),
                        dcc.Loading(html.Div(id="compare-out")),
                    ],
                ),
                dcc.Tab(
                    label=t("tab_gaps", lg),
                    value="gaps",
                    children=[html.P(t("intro_gaps", lg), style=INTRO), gaps_table(lg)],
                ),
            ],
        )
        return html.Div(
            [
                header,
                html.Div(
                    [
                        html.Div(
                            lever_panel(mults, lg),
                            style={
                                "flex": "0 0 360px",
                                "maxHeight": "88vh",
                                "overflowY": "auto",
                                "paddingRight": "12px",
                                "borderRight": f"1px solid {GRID}",
                            },
                        ),
                        html.Div(
                            [grouping, tabs], style={"flex": "1 1 auto", "paddingLeft": "12px", "minWidth": 0}
                        ),
                    ],
                    style={"display": "flex"},
                ),
            ]
        )

    default_opts = {o.key: o.default for o in adapter.options}
    app.layout = html.Div(
        [
            dcc.Store(id="lang", data=lang),
            dcc.Store(id="mults", data=adapter.defaults()),
            dcc.Store(id="opts", data=default_opts),
            html.Div(
                dcc.RadioItems(
                    id="lang-pick",
                    options=[{"label": "Deutsch", "value": "de"}, {"label": "English", "value": "en"}],
                    value=lang,
                    inline=True,
                ),
                style={"float": "right", "fontSize": "12px"},
            ),
            html.Div(id="page", children=page(lang, adapter.defaults(), default_opts)),
        ],
        style={"fontFamily": FONT, "color": INK, "padding": "12px", "background": "#ffffff"},
    )

    @app.callback(
        Output("page", "children"),
        Output("lang", "data"),
        Input("lang-pick", "value"),
        State("mults", "data"),
        State("opts", "data"),
        State("facet", "value"),
        prevent_initial_call=True,
    )
    def _language(lg, mults, opts, facet):
        return page(lg, mults, opts, facet), lg

    @app.callback(
        Output({"type": "lever", "key": ALL}, "value"),
        Output({"type": "opt", "key": ALL}, "value"),
        Input("preset", "value"),
        State({"type": "lever", "key": ALL}, "id"),
        State({"type": "opt", "key": ALL}, "id"),
        prevent_initial_call=True,
    )
    def _preset(name, lever_ids, opt_ids):
        if not name:
            return no_update, no_update
        p = adapter.presets[name]
        mm = {**adapter.defaults(), **p.get("multipliers", {})}
        oo = {**default_opts, **p.get("options", {})}
        return [round(float(mm[i["key"]]), 2) for i in lever_ids], [oo[i["key"]] for i in opt_ids]

    @app.callback(
        Output("mults", "data"),
        Output("opts", "data"),
        Output({"type": "cap", "key": ALL}, "children"),
        Input({"type": "lever", "key": ALL}, "value"),
        Input({"type": "opt", "key": ALL}, "value"),
        State({"type": "lever", "key": ALL}, "id"),
        State({"type": "opt", "key": ALL}, "id"),
        State("lang", "data"),
    )
    def _collect(values, ovalues, lever_ids, opt_ids, lg):
        mults = {i["key"]: float(v) for i, v in zip(lever_ids, values, strict=True)}
        opts = {i["key"]: v for i, v in zip(opt_ids, ovalues, strict=True)}
        caps = [adapter.level_text(i["key"], mults[i["key"]], lg) for i in lever_ids]
        return mults, opts, caps

    def results(mults, opts, bands):
        mk, ok = keys(mults, opts)
        central = _run(mk, ok)
        band_runs = {}
        if "response" in (bands or []):
            for b in adapter.response_bands:
                band_runs[b] = _run(mk, tuple(sorted({**opts, "band": b}.items())))
        climate = _climate(mk, ok) if "climate" in (bands or []) else None
        return central, band_runs, climate

    series = {s.quantity: s for s in adapter.pathways}

    def chart_figure(k: str, central, band_runs, lg: str, climate=None) -> go.Figure:
        if k in series:
            return fig_series(series[k], central, lg, band_runs, adapter.references, adapter.targets, climate)
        title = tr(adapter.sectors[k], lg) if k in adapter.sectors else k
        if k in adapter.lines:
            parts = adapter.lines[k]
            return fig_lines(parts, central, title, lg, tr(parts[0].unit, lg), k in adapter.stacked_lines)
        parts = adapter.stacks[k]
        return fig_stack(parts, central, title, lg, tr(parts[0].unit, lg))

    def sectioned(facet, keys: list[str], make, lg: str) -> list:
        """Collapsible sections of the chosen grouping, each a grid of equally wide charts made by make(i, key)."""
        out = []
        for i, (title, ks, is_open) in enumerate(overview_sections(adapter, facet, keys)):
            charts = [c for c in (make(i, k) for k in ks) if c is not None]
            if not charts:
                continue
            if not tr(title, lg):
                out.append(html.Div(charts, style=GRID_STYLE))
                continue
            out.append(
                html.Details(
                    [
                        html.Summary(f"{tr(title, lg)} ({len(charts)})", style=SUMMARY),
                        html.Div(charts, style=GRID_STYLE),
                    ],
                    open=is_open,
                )
            )
        return out

    def chart_help(k: str, lg: str) -> str:
        if k in series:
            return " ".join(x for x in (tr(series[k].help, lg), t("h_targets_marker", lg)) if x)
        return tr(adapter.help.get(k), lg)

    @app.callback(
        Output("overview-graphs", "children"),
        Input("facet", "value"),
        State("mults", "data"),
        State("opts", "data"),
        State("bands", "value"),
        State("lang", "data"),
    )
    def _overview(facet, mults, opts, bands, lg):
        """Sections of the overview for the chosen grouping, collapsible; the charts are refreshed by _update."""
        central, band_runs, climate = results(mults, opts, bands)

        def make(i, k):
            fig = chart_figure(k, central, band_runs, lg, climate)
            return graph(fig, chart_help(k, lg), {"type": "ov-fig", "key": f"{i}:{k}"})

        return sectioned(facet, chart_keys(adapter), make, lg)

    @app.callback(
        Output("status-line", "children"),
        Output({"type": "ov-fig", "key": ALL}, "figure"),
        Input("mults", "data"),
        Input("opts", "data"),
        Input("bands", "value"),
        State({"type": "ov-fig", "key": ALL}, "id"),
        State("lang", "data"),
    )
    def _update(mults, opts, bands, fig_ids, lg):
        central, band_runs, climate = results(mults, opts, bands)
        status = target_status(central, adapter.targets, band_runs, climate)
        rows = status_rows(status, adapter.targets, lg)

        def target_chip(r):
            colour = GOOD if r["met"] else CRITICAL
            return html.Span(
                f"{r['status']}: {r['label']} {r['year']} ({r['margin']})",
                className="tgt-chip",
                title=tr(adapter.help.get(r["quantity"]), lg) or None,
                **{"data-target": r["id"]},
                style={
                    "border": f"1px {'solid' if r['hard'] else 'dashed'} {colour}",
                    "borderRadius": "8px",
                    "padding": "2px 8px",
                    "marginRight": "6px",
                    "fontSize": "12px",
                    "display": "inline-block",
                    "marginBottom": "4px",
                    "cursor": "default",
                },
            )

        tiles = []
        for flag, key in ((True, "hard_targets"), (False, "reported_targets")):
            sel = [r for r in rows if r["hard"] == flag]
            if sel:
                tiles.append(
                    html.Div(
                        [html.Span(t(key, lg) + ": ", style={"fontSize": "12px", "fontWeight": 600})]
                        + [target_chip(r) for r in sel]
                        + ([info(t("h_chips", lg))] if flag else [])
                    )
                )
        figs = {k: chart_figure(k, central, band_runs, lg, climate) for k in chart_keys(adapter)}
        return tiles, [figs[i["key"].split(":", 1)[1]] for i in fig_ids]

    @app.callback(
        Output("target-table", "children"),
        Input("mults", "data"),
        Input("opts", "data"),
        Input("bands", "value"),
        Input("facet", "value"),
        State("lang", "data"),
    )
    def _table(mults, opts, bands, facet, lg):
        """Target table, rows grouped by the chosen grouping (a section row before each group)."""
        central, band_runs, climate = results(mults, opts, bands)
        status = target_status(central, adapter.targets, band_runs, climate)
        rows = status_rows(status, adapter.targets, lg)
        cols = (
            ["label", "year", "kind", "target", "model", "margin"]
            + [f"margin_{b}" for b in adapter.response_bands if any(f"margin_{b}" in r for r in rows)]
            + (["margin_climate_min"] if any("margin_climate_min" in r for r in rows) else [])
            + ["status"]
        )
        names = {
            "label": t("target", lg),
            "year": t("year", lg),
            "kind": t("kind", lg),
            "target": t("target_value", lg),
            "model": t("model", lg) + " (" + t("central", lg) + ")",
            "margin": t("margin", lg),
            "status": t("status", lg),
            "margin_climate_min": t("margin", lg) + ": " + t("climate_min", lg),
        }
        for b in adapter.response_bands:
            names[f"margin_{b}"] = f"{t('margin', lg)}: {t('band_' + b, lg)}"
        heads = {
            "kind": "h_kind",
            "target": "h_col_target",
            "model": "h_col_model",
            "margin": "h_col_margin",
            "margin_climate_min": "h_col_climate",
            **{f"margin_{b}": "h_col_band" for b in adapter.response_bands},
        }
        by_q: dict[str, list[dict]] = {}
        for r in rows:
            by_q.setdefault(r["quantity"], []).append(r)
        body = []
        for title, qs, _ in overview_sections(adapter, facet, list(by_q)):
            if tr(title, lg):
                body.append(
                    html.Tr(
                        html.Td(
                            tr(title, lg),
                            colSpan=len(cols),
                            style={**CELL, "fontWeight": 600, "background": "#f6f6f4", "paddingTop": "6px"},
                        )
                    )
                )
            body += [
                html.Tr(
                    [
                        html.Td(
                            r.get(c, ""),
                            title=tr(adapter.help.get(r["quantity"]), lg) if c == "label" else None,
                            style={
                                **CELL,
                                "color": (GOOD if r["met"] else CRITICAL) if c == "status" else INK,
                            },
                        )
                        for c in cols
                    ]
                )
                for q in qs
                for r in by_q[q]
            ]
        return html.Table(
            [
                html.Thead(
                    html.Tr(
                        [
                            html.Th(
                                [names.get(c, c), info(t(heads[c], lg)) if c in heads else ""], style=CELL
                            )
                            for c in cols
                        ]
                    )
                )
            ]
            + body,
            style=TABLE,
        )

    @app.callback(
        Output("band-graphs", "children"),
        Input("mults", "data"),
        Input("opts", "data"),
        Input("bands", "value"),
        Input("facet", "value"),
        State("lang", "data"),
    )
    def _bands(mults, opts, bands, facet, lg):
        """Pathways with both bands (separate envelopes, without the reference), and the series that have only a
        climate band (min-max, median, chosen member), grouped like the overview."""
        central, band_runs, climate = results(mults, opts, bands)
        has_climate = climate is not None and not climate.empty
        clim = {s.quantity: s for s in adapter.climate_series if s.quantity not in series}

        def make(_, k):
            kind, q = k.split(":", 1)
            if kind == "climate":
                return graph(fig_climate(clim[q], climate, central, lg), tr(clim[q].help, lg))
            fig = fig_series(series[q], central, lg, band_runs, None, adapter.targets, climate)
            return graph(fig, tr(series[q].help, lg))

        keys = [f"path:{s.quantity}" for s in adapter.pathways]
        keys += [f"climate:{q}" for q in clim] if has_climate else []
        out = sectioned(facet, keys, make, lg)
        if "climate" in (bands or []) and not has_climate:
            out.append(html.P(t("no_climate", lg)))
        return out

    @app.callback(
        Output("contrib-graphs", "children"),
        Input("contrib-run", "n_clicks"),
        State("mults", "data"),
        State("opts", "data"),
        State("facet", "value"),
        State("lang", "data"),
        prevent_initial_call=True,
    )
    def _contrib(_, mults, opts, facet, lg):
        """Contribution charts of the hard targets, grouped like the overview (by the target's quantity)."""
        hard = {f"{tg.year}:{tg.quantity}": tg for tg in adapter.targets if tg.hard}
        df = contributions(adapter, mults, opts, list(hard.values()))
        labels = {k: tr(lv.label, lg) for k, lv in levers.items()}

        def make(_, k):
            tg = hard[k]
            if df[(df.quantity == tg.quantity) & (df.year == tg.year)].empty:
                return None
            fig = fig_contributions(df, tg.quantity, tg.year, labels, f"{tr(tg.label, lg)} {tg.year}")
            return graph(fig, tr(adapter.help.get(tg.quantity), lg))

        return sectioned(facet, list(hard), make, lg)

    @app.callback(
        Output("compare-out", "children"),
        Input("compare-pick", "value"),
        Input("facet", "value"),
        State("mults", "data"),
        State("opts", "data"),
        State("lang", "data"),
    )
    def _compare(picked, facet, mults, opts, lg):
        scen = {t("current", lg): (mults, opts)}
        for k in (picked or [])[:3]:
            p = adapter.presets[k]
            scen[tr(p["label"], lg)] = (
                {**adapter.defaults(), **p.get("multipliers", {})},
                {**default_opts, **p.get("options", {})},
            )
        res = {name: _run(*keys(m, o)) for name, (m, o) in scen.items()}

        def make(_, q):
            s = series[q]
            fig = go.Figure()
            for i, (name, r) in enumerate(res.items()):
                y = display(r, s)
                fig.add_trace(
                    go.Scatter(
                        x=list(y.index),
                        y=y.values,
                        name=name,
                        line={"color": SERIES[i % len(SERIES)], "width": 2},
                    )
                )
            return graph(_layout(fig, tr(s.label, lg), tr(s.unit, lg)), tr(s.help, lg))

        head = [t("levers", lg)] + list(scen)
        body = [
            html.Tr(
                [html.Td(tr(lv.label, lg), style=CELL)]
                + [html.Td(f"{float(m.get(lv.key, 1.0)):.2f}", style=CELL) for m, _ in scen.values()]
            )
            for lv in adapter.levers
        ]
        table = html.Table(
            [html.Thead(html.Tr([html.Th(h, style=CELL) for h in head]))] + body,
            style={**TABLE, "width": "auto"},
        )
        return [*sectioned(facet, [s.quantity for s in adapter.pathways], make, lg), table]

    return app


__all__ = [
    "create_strategy_app",
    "fig_series",
    "fig_stack",
    "fig_lines",
    "fig_climate",
    "fig_contributions",
    "status_rows",
    "target_id",
    "MILESTONES",
]
