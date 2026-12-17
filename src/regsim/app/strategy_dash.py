"""Strategy dashboard (merge step M5, decision D66): levers of a local strategy as multiples of its stated level,
live model runs, targets and margins, response and climate bands kept apart, lever contributions, scenario
comparison and the assumptions behind each lever. City-independent; a city supplies a `StrategyAdapter`.

Run with ``create_strategy_app(adapter).run()``; ``app.server`` is the WSGI application for a server.
"""

from __future__ import annotations

import dataclasses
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
C_SCEN, C_REF, C_CLIM, C_MARK = SERIES[0], "#8a8984", SERIES[1], INK2
C_EXT = SERIES[6]  # values of other sources (ExternalSeries)
C_BASE = "#b4b2a9"  # the chosen scenario before the levers were moved
C_SIGNED = "#8a8984"  # a series split by sign: positive part solid, negative part hatched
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
    "baseline_legend": {"de": "{name}, unverändert", "en": "{name}, unchanged"},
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
    "default_preset": {
        "de": "Strategie-Niveau (alle Hebel m = 1)",
        "en": "Strategy level (all levers m = 1)",
    },
    "reset": {"de": "Zurücksetzen", "en": "Reset"},
    "reference_preset": {
        "de": "Referenz (alle Hebel ganz links)",
        "en": "Reference (every lever at its lowest setting)",
    },
    "h_reference_preset": {
        "de": "Alle Hebel auf ihrem niedrigsten Wert: die Referenz ohne Strategie. Die Annahmen bleiben, wie sie sind.",
        "en": "Every lever at its lowest setting: the reference without strategy. The assumptions stay as they are.",
    },
    "h_reset": {
        "de": "Setzt alle Hebel und Annahmen auf das gewählte Szenario zurück.",
        "en": "Sets every lever and assumption back to the chosen scenario.",
    },
    "changed": {"de": "geändert", "en": "changed"},
    "n_levers": {"de": "{n} Hebel", "en": "{n} levers"},
    "n_changed": {"de": "{n} geändert", "en": "{n} changed"},
    "n_met": {"de": "{k} von {n} erreicht", "en": "{k} of {n} met"},
    "h_lever_changed": {
        "de": "Der Hebel weicht vom gewählten Szenario ab (Szenario: m = {m}).",
        "en": "The lever differs from the chosen scenario (scenario: m = {m}).",
    },
    "h_changed": {
        "de": "Die Hebel weichen vom gewählten Szenario ab; Zurücksetzen stellt es wieder her.",
        "en": "The levers differ from the chosen scenario; Reset restores it.",
    },
    "effect": {"de": "Wirkung", "en": "Effect"},
    "origin": {"de": "Niveau", "en": "Level"},
    "legend": {"de": "Was bedeuten die Kennzeichnungen?", "en": "What do the labels mean?"},
    "legend_effect": {
        "de": "Wirkung (farbiger Rand): wie die Maßnahme im Modell wirkt.",
        "en": "Effect (coloured edge): how the measure acts in the model.",
    },
    "legend_origin": {
        "de": "Niveau (gestrichelter Rand): woher das Strategie-Niveau m = 1 stammt.",
        "en": "Level (dashed edge): where the strategy level m = 1 comes from.",
    },
    "legend_gaps": {
        "de": "Datenlücken: Einträge im Register (Reiter Annahmen und Datenlücken); die Maus auf eine Nummer zeigt den "
        "Eintrag.",
        "en": "Data gaps: entries of the register (tab Assumptions and data gaps); pointing at a number shows the entry.",
    },
    "h_conf_stated": {
        "de": "Festgelegt: im Strategiedokument beziffert.",
        "en": "Stated: quantified in the strategy document.",
    },
    "h_conf_derived": {
        "de": "Abgeleitet: aus Zielen oder Daten des Dokuments berechnet.",
        "en": "Derived: computed from targets or data of the document.",
    },
    "h_conf_assumed": {
        "de": "Angenommen: das Dokument nennt keine Zahl; der Wert ist eine Annahme.",
        "en": "Assumed: the document gives no number; the value is an assumption.",
    },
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
        "de": "Reaktionsband (blau): wie stark Menschen auf Maßnahmen reagieren (übertragen aus anderen Städten, "
        "schwach bis stark); wirkt auf Mobilität und darüber auf Verkehrsenergie und Emissionen. Klimaband (orange): "
        "alle Klimamodelle und Emissionsszenarien; wirkt auf Hitze, Kühl- und Heizbedarf und darüber auf "
        "Gebäudeemissionen. Beim Energiebedarf ist es meist deutlich breiter als bei den Emissionen: Das Klima ändert, "
        "wie viel Heiz- und Kühlenergie gebraucht wird; wie viel CO2 diese Energie verursacht, hängt von der Versorgung "
        "ab, die entlang eines Klimapfads immer weniger emittiert. Beide erscheinen als getrennte Hüllen um die Pfade und als Striche an den Balken; der "
        "Status der Ziele bezieht sich auf den zentralen Lauf, die Reserven je Band stehen unter Ziele und Reserven.",
        "en": "Response band (blue): how strongly people respond to measures (transferred from other cities, weak to "
        "strong); acts on mobility and through it on transport energy and emissions. Climate band (orange): all "
        "climate models and emission scenarios; acts on heat, cooling and heating demand and through it on building "
        "emissions. It is mostly much wider for energy demand than for emissions: the climate changes how much heating "
        "and cooling energy is needed, while the CO2 of that energy depends on the supply, which emits less and less "
        "along a climate pathway. Both appear as separate envelopes around the pathways and as whiskers on the bars; the target "
        "status refers to the central run, the margins per band are under Targets and margins.",
    },
    "h_targets_marker": {
        "de": "Zielmarken: gefüllt = hartes Ziel, offen = berichtetes Ziel; grün = erreicht, rot = verfehlt "
        "(zentraler Lauf).",
        "en": "Target markers: filled = hard target, open = reported target; green = met, red = missed (central run).",
    },
    "intro_overview": {
        "de": "Ergebnisse der aktuellen Einstellung. Oben der Status aller Ziele (hart: durchgezogen, berichtet: "
        "gestrichelt), darunter die Pfade mit Zielmarken und der Referenz ohne Strategie. Zeigt die Maus auf ein Ziel, "
        "wird seine Marke hervorgehoben, und umgekehrt. Mit den Bandbreiten (oben) erscheinen Hüllen und Striche.",
        "en": "Results of the current setting. At the top the status of all targets (hard: solid, reported: dashed), "
        "below the pathways with target markers and the reference without strategy. Pointing at a target highlights "
        "its marker, and vice versa. With the bands (top) envelopes and whiskers appear.",
    },
    "intro_targets": {
        "de": "Reserve = Abstand zum Ziel (positiv: erreicht). Hart = Ziel, auf das die Rückrechnung löst; berichtet = "
        "zur Information. Spalten je Reaktionsband und für das ungünstigste Klimamodell, wenn die Bänder aktiv sind.",
        "en": "Margin = distance to the target (positive: met). Hard = target the backcast solves for; reported = for "
        "information. Columns for each response band and the worst climate member when the bands are on.",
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
    "area_adaptation": {"de": "Anpassung", "en": "adaptation"},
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
DIMMED = {"visibility": "visible", "opacity": 0.6}
# equally wide charts: as many columns of at least 420 px as fit; a lone chart keeps its column width
GRID_STYLE = {"display": "grid", "gridTemplateColumns": "repeat(auto-fill, minmax(420px, 1fr))"}
# collapsible section titles: a shaded bar with a coloured edge, so that they read as headings that open and close
SUMMARY = {
    "fontWeight": 600,
    "fontSize": "16px",
    "cursor": "pointer",
    "margin": "10px 0 6px",
    "padding": "6px 10px",
    "background": "#f2f4f7",
    "borderLeft": f"4px solid {SERIES[0]}",
    "borderRadius": "4px",
}
LEVER_SUMMARY = {**SUMMARY, "fontSize": "15px", "margin": "8px 0 6px"}
CHANGED = SERIES[1]  # levers moved away from the chosen scenario
LEVER_BOX = {"padding": "4px 0 8px 8px", "borderBottom": f"1px solid {GRID}", "marginBottom": "6px"}
TAB = {"padding": "6px 12px", "fontSize": "13px", "lineHeight": "18px"}
TAB_SELECTED = {**TAB, "fontWeight": 600, "borderTop": f"2px solid {SERIES[0]}"}
TABLE = {"fontSize": "12px", "borderCollapse": "collapse", "width": "100%"}
CELL = {"padding": "3px 8px", "borderBottom": f"1px solid {GRID}", "textAlign": "left"}
EFFECT_COLOUR = {"modelled": SERIES[0], "stated effect": SERIES[6], "exogenous path": SERIES[3]}


def t(key: str, lang: str) -> str:
    return tr(TEXT.get(key, key), lang)


LANGUAGE_NAMES = {
    "de": "Deutsch",
    "en": "English",
    "et": "Eesti",
    "it": "Italiano",
    "es": "Español",
    "ca": "Català",
}


def _num(v: float, sign: bool = False) -> str:
    """Three significant digits, without exponent notation for large values (1,240 instead of 1.24e+03)."""
    s = "+" if sign else ""
    if abs(v) >= 1000:
        return f"{v:{s},.0f}"
    return f"{v:{s},.3g}"


def target_id(tg: TargetSpec) -> str:
    """Key that links a target's text and its chart marker (see assets/target_link.js)."""
    return f"{tg.quantity}|{tg.year}"


SMOOTH_STEPS = 8  # drawn points per year of a smoothed line


def _smooth_lines(fig: go.Figure) -> go.Figure:
    """Lines over consecutive years drawn as monotone cubic curves (PCHIP) through the yearly values: every yearly
    value is kept exactly and the curve does not overshoot between them. Hover stays on the yearly values (an
    invisible marker trace per line); envelopes and stacked areas are smoothed on the same grid, so they still fit."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator

    out = []
    for tr_ in fig.data:
        if tr_.type != "scatter":
            out.append(tr_)
            continue
        mode = tr_.mode or "lines"
        x = np.asarray(tr_.x if tr_.x is not None else [], dtype=float)
        y = np.asarray(tr_.y if tr_.y is not None else [], dtype=float)
        if len(y) == len(x):  # years without a value (e.g. a band that starts later) are left out
            keep = np.isfinite(y)
            x, y = x[keep], y[keep]
        if (
            "lines" not in mode
            or len(x) < 3
            or len(y) != len(x)
            or not np.all(np.isfinite(y))
            or not np.allclose(np.diff(x), 1.0)
        ):
            out.append(tr_)
            continue
        xd = np.linspace(x[0], x[-1], int(round(x[-1] - x[0])) * SMOOTH_STEPS + 1)
        smooth = go.Scatter(tr_.to_plotly_json())
        smooth.update(x=xd, y=PchipInterpolator(x, y)(xd), mode="lines")
        if tr_.hoverinfo == "skip":
            out.append(smooth)
            continue
        smooth.update(hoverinfo="skip")
        colour = (tr_.line.color if tr_.line is not None else None) or None
        hover = go.Scatter(
            x=x,
            y=y,
            mode="markers",
            name=tr_.name,
            legendgroup=tr_.legendgroup or tr_.name,
            showlegend=False,
            marker={"size": 6, "color": colour, "opacity": 0},
            hovertemplate=tr_.hovertemplate,
        )
        smooth.update(legendgroup=tr_.legendgroup or tr_.name)
        out.extend([smooth, hover])
    fig.data = ()
    for tr_ in out:
        fig.add_trace(tr_)
    return fig


def _layout(fig: go.Figure, title: str, unit: str = "") -> go.Figure:
    _smooth_lines(fig)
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
    markers: list | None = None,
    external: list | None = None,
    baseline: tuple[str, pd.DataFrame] | None = None,
) -> go.Figure:
    """A pathway: central line, response band (envelope of the bands), climate band (min-max over the climate
    members, a separate envelope), reference lines, values of other sources (`ExternalSeries`), the chosen scenario
    before the levers were moved (`baseline`: label and results), target markers and marked years (`Marker`)."""
    fig = go.Figure()
    y = display(central, spec)
    env = pd.concat([display(r, spec) for r in (bands or {}).values()] + [y], axis=1)
    lo, hi = env.min(axis=1), env.max(axis=1)
    if bands and _visible(lo, hi, y):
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
    if (
        climate is not None
        and not climate.empty
        and spec.quantity in set(climate.quantity)
        and _visible(clo, chi, y)
    ):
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
    for ex in external or []:
        if ex.quantity != spec.quantity:
            continue
        xs = pd.Series(dict(ex.values), dtype=float).sort_index()
        if spec.relative_to is not None:
            if spec.relative_to not in xs.index:
                continue
            xs = 100 * (xs / xs[spec.relative_to] - 1)
        else:
            xs = xs * spec.scale
        fig.add_trace(
            go.Scatter(
                x=list(xs.index),
                y=xs.values,
                mode="lines+markers",
                name=tr(ex.label, lang),
                visible="legendonly" if ex.hidden else True,
                line={"color": C_EXT, "width": 1.5, "dash": ex.dash},
                marker={"symbol": ex.symbol, "size": 8, "color": C_EXT},
                hovertemplate="%{x}: %{y:.1f}<extra>"
                + (tr(ex.help, lang) or tr(ex.label, lang))
                + "</extra>",
            )
        )
    if baseline is not None and spec.quantity in baseline[1].columns:
        b = display(baseline[1], spec).dropna()
        fig.add_trace(
            go.Scatter(
                x=list(b.index),
                y=b.values,
                name=baseline[0],
                line={"color": C_BASE, "width": 2.5, "dash": "dot"},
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
    for mk in markers or []:
        if spec.quantity not in mk.quantities:
            continue
        fig.add_vline(x=mk.year, line={"color": C_MARK, "width": 1.5, "dash": "dashdot"})
        fig.add_annotation(
            x=mk.year,
            y=1,
            yref="paper",
            text=tr(mk.label, lang),
            hovertext=tr(mk.help, lang) or None,
            showarrow=False,
            textangle=-90,
            xanchor="right",
            yanchor="top",
            font={"size": 10, "color": C_MARK},
        )
    return _layout(fig, tr(spec.label, lang), tr(spec.unit, lang))


def _visible(lo: pd.Series, hi: pd.Series, y: pd.Series, rel: float = 0.005) -> bool:
    """A band is drawn (with its legend entry) only where it is wider than 0.5 % of the series' largest value."""
    scale = float(y.abs().max()) if y.notna().any() else 0.0
    width = float((hi - lo).max()) if (hi - lo).notna().any() else 0.0
    return scale > 0 and width > rel * scale


def climate_runs(climate: pd.DataFrame | None, quantities: list[str]) -> list[pd.DataFrame]:
    """The climate band's long table as one result table per member (index year, the given quantities)."""
    if climate is None or climate.empty:
        return []
    sub = climate[climate.quantity.isin(quantities)]
    return [g.pivot_table(index="year", columns="quantity", values="value") for _, g in sub.groupby("member")]


def _band_runs(bands, climate, quantities) -> list[tuple[str, list[pd.DataFrame]]]:
    """Non-empty band families in drawing order: response band, climate band."""
    out = []
    if bands:
        out.append(("response", list(bands.values())))
    members = climate_runs(climate, quantities)
    if members:
        out.append(("climate", members))
    return out


def _signed(df: pd.DataFrame, signed: list[SeriesSpec]) -> pd.DataFrame:
    """Adds the positive and negative part of each series split by sign, as columns '<quantity> (+)' and '(-)'."""
    df = df.copy()
    for p in signed:
        if p.quantity in df.columns:
            v = df[p.quantity].astype(float)
            df[f"{p.quantity} (+)"], df[f"{p.quantity} (-)"] = v.clip(lower=0), v.clip(upper=0)
    return df


def fig_stack(
    parts: list[SeriesSpec],
    central: pd.DataFrame,
    title: str,
    lang: str,
    unit: str = "",
    bands: dict[str, pd.DataFrame] | None = None,
    climate: pd.DataFrame | None = None,
    baseline: tuple[str, pd.DataFrame] | None = None,
) -> go.Figure:
    """Composition at the milestone years: stacked bars, categorical slots in fixed order, 2px surface gaps. With a
    band, whiskers at the top of each segment give the range of the cumulative value (e.g. the top of the PT
    segment of a modal split is the share of walking, cycling and PT): blue the response band, orange the climate
    band. With a `baseline`, grey ticks mark the top of each segment in the chosen scenario before the levers were
    moved. Parts marked `overlay` are drawn as lines with markers over the bars and do not enter the stack. Parts
    with a `negative` label are split by sign: the positive part is stacked on top of the bars, the negative part is a
    hatched bar below zero, shown where it occurs."""
    years = [y for y in MILESTONES if y in central.index]
    x = [str(y) for y in years]
    overlays = [p for p in parts if p.overlay]
    signed = [p for p in parts if p.negative and not p.overlay]
    quantities = [p.quantity for p in parts if not p.overlay]
    parts = [p for p in parts if not p.overlay and not p.negative]
    parts += [
        dataclasses.replace(p, quantity=f"{p.quantity} (+)", negative={})
        for p in signed
        if p.quantity in central
    ]
    central = _signed(central, signed)
    if baseline is not None:
        baseline = (baseline[0], _signed(baseline[1], signed))
    fig = go.Figure()
    n = len(parts) - len(signed)
    for i, p in enumerate(parts):
        v = display(central, p).loc[years]
        colour = SERIES[i % len(SERIES)] if i < n else C_SIGNED
        fig.add_trace(
            go.Bar(
                x=x,
                y=v.values,
                name=tr(p.label, lang),
                marker={
                    "color": colour,
                    "line": {"color": "#ffffff", "width": 2},
                    # beyond the eight colours the order repeats with hatching
                    "pattern": {"shape": "/" if len(SERIES) <= i < n else "", "fgcolor": "#ffffff"},
                },
            )
        )
    for p in signed:
        if p.quantity not in central:
            continue
        v = display(central, dataclasses.replace(p, quantity=f"{p.quantity} (-)")).loc[years]
        if (v < 0).any():
            fig.add_trace(
                go.Bar(
                    x=x,
                    y=v.values,
                    name=tr(p.negative, lang),
                    marker={
                        "color": "#ffffff",
                        "line": {"color": C_SIGNED, "width": 2},
                        "pattern": {"shape": "x", "fgcolor": C_SIGNED},
                    },
                )
            )
    families = [
        (kind, [_signed(r, signed) for r in runs]) for kind, runs in _band_runs(bands, climate, quantities)
    ]
    for kind, runs in families:
        colour, width = (C_SCEN, 10) if kind == "response" else (C_CLIM, 5)
        shown = False
        for i in range(len(parts)):  # a constant total (shares) has no width and is skipped by _visible
            top = sum(display(central, p).loc[years] for p in parts[: i + 1])
            tops = [
                sum(display(r, p).reindex(years) for p in parts[: i + 1])
                for r in runs
                if all(p.quantity in r.columns for p in parts[: i + 1])
            ]
            if not tops:
                continue
            env = pd.concat(tops, axis=1)
            if not _visible(env.min(axis=1), env.max(axis=1), top):
                continue
            hi, lo = env.max(axis=1) - top, top - env.min(axis=1)
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=top.values,
                    mode="markers",
                    marker={"size": 1, "color": colour},
                    error_y={
                        "type": "data",
                        "array": hi.clip(lower=0).values,
                        "arrayminus": lo.clip(lower=0).values,
                        "color": colour,
                        "thickness": 2,
                        "width": width,
                    },
                    name=t("band_legend_resp" if kind == "response" else "band_legend_clim", lang),
                    legendgroup=kind,
                    showlegend=not shown,
                    hoverinfo="skip",
                )
            )
            shown = True
    if baseline is not None and all(p.quantity in baseline[1].columns for p in parts):
        tops = [
            sum(display(baseline[1], p).reindex(years) for p in parts[: i + 1]) for i in range(len(parts))
        ]
        fig.add_trace(
            go.Scatter(
                x=[xx for _ in tops for xx in x],
                y=[v for top in tops for v in top.values],
                mode="markers",
                marker={"symbol": "line-ew", "size": 34, "line": {"color": INK, "width": 1.5}},
                name=baseline[0],
                hoverinfo="skip",
            )
        )
    for j, p in enumerate(overlays):
        colour = SERIES[-1 - j]  # the last colours of the order: not used by the bars of up to 6 parts
        fig.add_trace(
            go.Scatter(
                x=x,
                y=display(central, p).loc[years].values,
                mode="lines+markers",
                line={"color": colour, "width": 2},
                marker={"color": colour, "size": 7},
                name=tr(p.label, lang),
            )
        )
        if baseline is not None and p.quantity in baseline[1].columns:
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=display(baseline[1], p).reindex(years).values,
                    mode="markers",
                    marker={"symbol": "line-ew", "size": 18, "line": {"color": INK, "width": 1.5}},
                    name=baseline[0],
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
    fig.update_layout(barmode="relative", bargap=0.3, legend={"traceorder": "normal"})
    _layout(fig, title, unit)
    fig.update_layout(hovermode="x")
    return fig


def _rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def fig_lines(
    parts: list[SeriesSpec],
    central: pd.DataFrame,
    title: str,
    lang: str,
    unit: str = "",
    stacked: bool = False,
    bands: dict[str, pd.DataFrame] | None = None,
    climate: pd.DataFrame | None = None,
    baseline: tuple[str, pd.DataFrame] | None = None,
) -> go.Figure:
    """Several series over the years: lines in the categorical order, or stacked areas for parts of a total. With a
    band, each line gets its envelope in its own colour (response band plain, climate band hatched); stacked areas
    show no band (their total has its own chart). With a `baseline`, the chosen scenario before the levers were
    moved is drawn dotted: each line in its own colour, for stacked areas the top of each area in grey."""
    fig = go.Figure()
    families = [] if stacked else _band_runs(bands, climate, [p.quantity for p in parts])
    in_legend: set[str] = set()
    for i, p in enumerate(parts):
        if p.quantity not in central.columns:
            continue
        colour = SERIES[i % len(SERIES)]
        for kind, runs in families:
            env = pd.concat([display(r, p) for r in runs if p.quantity in r.columns], axis=1).dropna(
                how="all"
            )
            if env.empty:
                continue
            lo, hi = env.min(axis=1), env.max(axis=1)
            if not _visible(lo, hi, display(central, p)):
                continue
            fig.add_trace(
                go.Scatter(
                    x=list(hi.index), y=hi.values, line={"width": 0}, hoverinfo="skip", showlegend=False
                )
            )
            fill = {"fillcolor": _rgba(colour, 0.18)}
            if kind == "climate":
                fill["fillpattern"] = {"shape": "/", "fgcolor": _rgba(colour, 0.5), "solidity": 0.2}
            fig.add_trace(
                go.Scatter(
                    x=list(lo.index),
                    y=lo.values,
                    line={"width": 0},
                    fill="tonexty",
                    hoverinfo="skip",
                    name=t("band_legend_resp" if kind == "response" else "band_legend_clim", lang),
                    legendgroup=kind,
                    showlegend=kind not in in_legend,
                    **fill,
                )
            )
            in_legend.add(kind)
        y = display(central, p).dropna()
        fig.add_trace(
            go.Scatter(
                x=list(y.index),
                y=y.values,
                name=tr(p.label, lang),
                line={"color": colour, "width": 1 if stacked else 2},
                **({"stackgroup": "one", "fillcolor": colour} if stacked else {}),
            )
        )
    if baseline is not None:
        shown = [p for p in parts if p.quantity in central.columns and p.quantity in baseline[1].columns]
        for i, p in enumerate(shown):
            b = (
                sum(display(baseline[1], q) for q in shown[: i + 1]) if stacked else display(baseline[1], p)
            ).dropna()
            colour = INK2 if stacked else SERIES[parts.index(p) % len(SERIES)]
            fig.add_trace(
                go.Scatter(
                    x=list(b.index),
                    y=b.values,
                    name=baseline[0],
                    legendgroup="baseline",
                    showlegend=i == 0,
                    line={"color": colour, "width": 1.5, "dash": "dot"},
                    opacity=0.8,
                    hoverinfo="skip",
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


# ---- y axes that stay put -------------------------------------------------------------------------------------

MIN_REL_SPAN = 0.1  # a nearly constant series spans at least 10 % of its magnitude, so rounding does not look like a step
PAD = 0.05


def y_extent(fig: go.Figure) -> tuple[float, float] | None:
    """Lowest and highest value drawn by a chart, hidden traces included: stacked bars as their cumulative tops and
    bottoms, markers with their whiskers. None for a chart with categories on the y axis (e.g. a dumbbell chart of a
    city) or with several y axes (subplots): such charts keep their own axes."""
    import numpy as np

    if "yaxis2" in fig.layout.to_plotly_json():
        return None
    lo, hi = np.inf, -np.inf
    stack = fig.layout.barmode in ("stack", "relative")
    pos: dict = {}
    neg: dict = {}
    for tr_ in fig.data:
        if tr_.type not in ("scatter", "bar") or tr_.y is None:
            continue
        try:
            y = np.asarray(tr_.y, dtype=float)
        except (TypeError, ValueError):  # categories on the y axis
            return None
        if tr_.type == "bar" and stack:
            for xx, v in zip(tr_.x, y, strict=True):
                if np.isfinite(v):
                    acc = pos if v >= 0 else neg
                    acc[xx] = acc.get(xx, 0.0) + v
            continue
        top, bottom = y.copy(), y.copy()
        e = tr_.error_y
        if e is not None and e.array is not None:
            top = y + np.asarray(e.array, dtype=float)
            bottom = y - np.asarray(e.arrayminus if e.arrayminus is not None else e.array, dtype=float)
        vals = np.concatenate([top[np.isfinite(top)], bottom[np.isfinite(bottom)]])
        if tr_.type == "bar":
            vals = np.append(vals, 0.0)
        if vals.size:
            lo, hi = min(lo, vals.min()), max(hi, vals.max())
    if pos or neg:
        lo, hi = min(lo, 0.0, *neg.values()), max(hi, 0.0, *pos.values())
    return (float(lo), float(hi)) if np.isfinite(lo) and np.isfinite(hi) else None


def y_range(extent: tuple[float, float], previous: list | None = None) -> list[float]:
    """Axis range for a chart: the extent with a margin and a minimum span; it only widens against the previous range
    of the same chart (a scenario switch zooms out where needed, never in)."""
    lo, hi = extent
    span = hi - lo
    least = MIN_REL_SPAN * max(abs(lo), abs(hi))
    if span < least:
        mid = (lo + hi) / 2
        lo, hi = mid - least / 2, mid + least / 2
        if extent[0] >= 0 > lo:  # keep a non-negative quantity above zero
            lo, hi = 0.0, max(hi - lo, extent[1])
        span = hi - lo
    if span == 0:
        lo, hi, span = lo - 1, hi + 1, 2.0
    lo, hi = lo - PAD * span, hi + PAD * span
    if previous:
        lo, hi = min(lo, previous[0]), max(hi, previous[1])
    return [lo, hi]


def hold_y(fig: go.Figure, previous: list | None = None) -> list | None:
    """Fix the y axis of a chart (`y_range`); legend clicks and scenario switches then keep the scale. Returns the
    range, None for a chart without values."""
    ext = y_extent(fig)
    if ext is None:
        return previous
    rng = y_range(ext, previous)
    fig.update_yaxes(range=rng, autorange=False)
    return rng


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
                return f"{_num(v * tg.scale)}{unit}"

            def mfmt(v, tg=tg):
                return f"{v * tg.scale:+,.1f} pp" if tg.unit == "%" else _num(v * tg.scale, sign=True)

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


def create_strategy_app(
    adapter: StrategyAdapter, lang: str = "de", title: str | None = None, url_base_pathname: str | None = None
):
    """Dash app around a city adapter; the page language can be switched (de / en). ``url_base_pathname`` serves the
    app under a sub-path behind a reverse proxy (e.g. "/knowing/tallinn/")."""
    from dash import ALL, Dash, Input, Output, State, dcc, html, no_update

    app = Dash(
        __name__,
        title=title or tr(adapter.title, lang),
        suppress_callback_exceptions=True,
        **({"url_base_pathname": url_base_pathname} if url_base_pathname else {}),
    )
    levers = {lv.key: lv for lv in adapter.levers}

    @lru_cache(maxsize=256)
    def _run(mkey: tuple, okey: tuple) -> pd.DataFrame:
        return adapter.run(dict(mkey), dict(okey))

    @lru_cache(maxsize=64)
    def _climate(mkey: tuple, okey: tuple):
        return adapter.run_climate_band(dict(mkey), dict(okey))

    def keys(mults: dict, opts: dict) -> tuple[tuple, tuple]:
        return tuple(sorted((k, round(float(v), 4)) for k, v in mults.items())), tuple(sorted(opts.items()))

    def logo_image(logo, lg: str):
        img = html.Img(
            id="logo",
            src=logo.src,
            alt=tr(logo.alt, lg),
            style={"height": f"{logo.height}px", "display": "block"},
        )
        return html.A(img, href=logo.href, target="_blank", rel="noopener") if logo.href else img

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

    def chip(text: str, colour: str, help_text: str = "", dashed: bool = False) -> html.Span:
        """Label of a lever: effect chips have a coloured edge, origin chips a dashed grey frame."""
        return html.Span(
            text,
            title=help_text or None,
            style={
                "cursor": "help" if help_text else "default",
                "border": f"1px {'dashed' if dashed else 'solid'} {colour}",
                "color": INK,
                "borderRadius": "8px",
                "padding": "0 6px",
                "fontSize": "11px",
                "marginRight": "4px",
                **({} if dashed else {"borderLeft": f"6px solid {colour}"}),
                "whiteSpace": "nowrap",
                "display": "inline-block",
            },
        )

    gap_items = {}
    if adapter.data_gaps is not None and "id" in adapter.data_gaps:
        gap_items = {str(r["id"]): r for _, r in adapter.data_gaps.iterrows()}

    def gap_title(gid: str, lg: str) -> str:
        r = gap_items.get(gid)
        if r is None:
            return t("h_gaps", lg)
        item = (
            r.get(f"item_{lg}")
            if f"item_{lg}" in r and not pd.isna(r.get(f"item_{lg}"))
            else r.get("item", "")
        )
        return f"{gid}: {item}"

    def legend(lg: str) -> html.Details:
        effects = [
            html.Div(
                [chip(t("effect_" + e, lg), c), html.Span(t("h_effect_" + e, lg), style={"color": INK2})],
                style={"margin": "3px 0"},
            )
            for e, c in EFFECT_COLOUR.items()
        ]
        origins = [
            html.Div(
                [
                    chip(t("conf_" + c, lg), AXIS, dashed=True),
                    html.Span(t("h_conf_" + c, lg), style={"color": INK2}),
                ],
                style={"margin": "3px 0"},
            )
            for c in ("stated", "derived", "assumed")
        ]
        return html.Details(
            [
                html.Summary(t("legend", lg), style={"cursor": "pointer", "fontSize": "12px", "color": INK2}),
                html.Div(
                    [
                        html.P(t("legend_effect", lg), style={"margin": "4px 0", "fontWeight": 600}),
                        *effects,
                        html.P(t("legend_origin", lg), style={"margin": "8px 0 4px", "fontWeight": 600}),
                        *origins,
                        html.P(t("legend_gaps", lg), style={"margin": "8px 0 4px"}),
                    ],
                    style={"fontSize": "11px", "padding": "4px 0 8px 8px"},
                ),
            ],
            style={"marginBottom": "8px"},
        )

    def lever_panel(mults: dict, lg: str):
        out = []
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
                                ]
                            ),
                            html.Div(
                                [
                                    chip(
                                        t("effect", lg) + ": " + t("effect_" + lv.effect, lg),
                                        EFFECT_COLOUR.get(lv.effect, C_REF),
                                        t("h_effect_" + lv.effect, lg),
                                    ),
                                    chip(
                                        t("origin", lg) + ": " + t("conf_" + lv.confidence, lg),
                                        AXIS,
                                        t("h_conf_" + lv.confidence, lg),
                                        dashed=True,
                                    ),
                                ],
                                style={"margin": "2px 0"},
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
                                style={"fontSize": "11px", "color": INK2},
                            ),
                            html.Div(
                                [
                                    t("gaps", lg) + ": ",
                                    *(
                                        html.Span(
                                            g + (", " if i < len(lv.gaps) - 1 else ""),
                                            title=gap_title(g, lg),
                                            style={"cursor": "help", "textDecoration": "underline dotted"},
                                        )
                                        for i, g in enumerate(lv.gaps)
                                    ),
                                ],
                                style={"fontSize": "11px", "color": INK2, "marginTop": "2px"},
                            )
                            if lv.gaps
                            else "",
                        ],
                        id={"type": "lvbox", "key": lv.key},
                        style={**LEVER_BOX, "borderLeft": "3px solid transparent"},
                    )
                )
            if not items:  # sectors without levers are chart titles only
                continue
            out.append(
                html.Details(
                    [
                        html.Summary(
                            [
                                tr(slabel, lg),
                                html.Span(
                                    f" ({t('n_levers', lg).format(n=len(items))})",
                                    id={"type": "grp", "key": sector},
                                    style={"fontWeight": 400, "fontSize": "12px", "color": INK2},
                                ),
                            ],
                            style=LEVER_SUMMARY,
                        ),
                        *items,
                    ],
                    open=not out,  # the first group open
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
        question = next((c for c in (f"question_{lg}", "question") if c in g), None)
        if question:
            head.append(question)

        def cell(r, h):
            v = r.get(f"{h}_{lg}") if f"{h}_{lg}" in r and not pd.isna(r.get(f"{h}_{lg}")) else r[h]
            if h in ("importance", "area"):
                key = ("imp_" if h == "importance" else "area_") + str(v).replace("-", "_")
                v = t(key, lg) if key in TEXT else v
            return html.Td(str(v), style={**CELL, "verticalAlign": "top"})

        def th(h):
            key = "gap_question" if h.startswith("question") else f"gap_{h}"
            return html.Th(
                [t(key, lg), info(t("h_gap_tag", lg)) if h == "tag" else ""],
                style={**CELL, "fontWeight": 600},
            )

        return html.Table(
            [html.Thead(html.Tr([th(h) for h in head]))]
            + [html.Tr([cell(r, h) for h in head]) for _, r in g.iterrows()],
            style=TABLE,
        )

    default_opts = {o.key: o.default for o in adapter.options}

    def _preset_values(p: dict, opts: dict | None = None) -> tuple[dict, dict]:
        """Multipliers and options of a scenario; a scenario with keep_options keeps the given options."""
        base = opts if (p.get("keep_options") and opts is not None) else default_opts
        return {**adapter.defaults(), **p.get("multipliers", {})}, {**base, **p.get("options", {})}

    # the strategy level (all m = 1) is always a scenario; a preset that equals it takes its place
    presets = dict(adapter.presets)
    start = next(
        (k for k, p in presets.items() if _preset_values(p) == (adapter.defaults(), default_opts)), None
    )
    if start is None:
        start = "_default"
        presets = {start: {"label": {x: t("default_preset", x) for x in ("de", "en")}}, **presets}
    if adapter.reference_live:
        ref_preset = {
            "label": {x: t("reference_preset", x) for x in ("de", "en")},
            "help": {x: t("h_reference_preset", x) for x in ("de", "en")},
            "multipliers": adapter.reference_multipliers(),
            "keep_options": True,
        }
        presets = (
            {k: v for i, (k, v) in enumerate(presets.items()) if i == 0}
            | {"_reference": ref_preset}
            | {k: v for i, (k, v) in enumerate(presets.items()) if i > 0}
        )

    def page(
        lg: str,
        mults: dict,
        opts: dict,
        facet: str | None = None,
        preset: str | None = None,
        tab: str | None = None,
    ):
        """Two columns with their own header and scroll area: scenario and levers left; assumptions, bands, grouping,
        tabs and the target status right, above the charts."""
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
        scenario = html.Div(
            [
                html.Div(
                    [
                        labelled(t("preset", lg), t("h_preset", lg)),
                        html.Span(
                            id="preset-changed",
                            title=t("h_changed", lg),
                            style={"fontSize": "11px", "color": CRITICAL, "marginLeft": "auto"},
                        ),
                        html.Button(
                            t("reset", lg),
                            id="reset",
                            title=t("h_reset", lg),
                            style={"marginLeft": "6px", "fontSize": "12px"},
                        ),
                    ],
                    style={"display": "flex", "alignItems": "center", "marginBottom": "2px"},
                ),
                html.Div(
                    [
                        dcc.Dropdown(
                            id="preset",
                            options=[
                                {"label": tr(p["label"], lg), "value": k, "title": tr(p.get("help"), lg)}
                                for k, p in presets.items()
                            ],
                            value=preset or start,
                            clearable=False,
                            style={"flex": "1 1 auto"},
                        ),
                    ],
                    style={"display": "flex", "alignItems": "center"},
                ),
            ],
        )
        assumptions = html.Div(
            [
                *option_controls,
                html.Div(
                    [
                        labelled(t("bands", lg), t("h_bands", lg)),
                        dcc.Checklist(id="bands", options=band_opts, value=[], style={"fontSize": "12px"}),
                    ],
                    style={} if band_opts else {"display": "none"},
                ),
            ],
            style={"display": "flex", "flexWrap": "wrap", "alignItems": "flex-end", "gap": "4px"},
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
            style={"margin": "6px 0", "display": "flex" if len(adapter.facets) > 1 else "none"},
        )
        tab_names = (
            ("overview", "tab_overview"),
            ("targets", "tab_targets"),
            ("contrib", "tab_contrib"),
            ("compare", "tab_compare"),
            ("gaps", "tab_gaps"),
        )
        tab = tab or "overview"
        tabs = dcc.Tabs(
            id="tabs",
            value=tab,
            style={"height": "auto"},
            children=[
                dcc.Tab(style=TAB, selected_style=TAB_SELECTED, label=t(k, lg), value=v) for v, k in tab_names
            ],
        )
        contents = {
            "overview": [
                html.P([t("intro_overview", lg), info(t("h_targets_marker", lg))], style=INTRO),
                # the charts stay in view (dimmed) while they are recomputed, so old and new can be compared
                dcc.Loading(html.Div(id="overview-graphs"), overlay_style=DIMMED, delay_show=300),
            ],
            "targets": [
                html.P(t("intro_targets", lg), style=INTRO),
                dcc.Loading(html.Div(id="target-table")),
            ],
            "contrib": [
                html.P([t("intro_contrib", lg), info(t("contrib_note", lg))], style=INTRO),
                html.Button(t("compute", lg), id="contrib-run"),
                dcc.Loading(html.Div(id="contrib-graphs")),
            ],
            "compare": [
                html.P(t("intro_compare", lg), style=INTRO),
                html.Label(t("compare_pick", lg), style={"fontSize": "12px"}),
                dcc.Dropdown(
                    id="compare-pick",
                    multi=True,
                    value=[],
                    options=[{"label": tr(p["label"], lg), "value": k} for k, p in presets.items()],
                ),
                dcc.Loading(html.Div(id="compare-out")),
            ],
            "gaps": [html.P(t("intro_gaps", lg), style=INTRO), gaps_table(lg)],
        }
        column = {"display": "flex", "flexDirection": "column", "minHeight": 0}
        head = {"flex": "0 0 auto", "paddingBottom": "6px", "borderBottom": f"1px solid {GRID}"}
        scroll = {"flex": "1 1 auto", "overflowY": "auto", "minHeight": 0}
        left = html.Div(
            [
                html.Div(
                    [
                        scenario,
                        html.H4([t("levers", lg), info(t("h_levers", lg))], style={"margin": "6px 0 2px 0"}),
                        legend(lg),
                    ],
                    style={**head, "paddingRight": "12px"},
                ),
                html.Div(
                    lever_panel(mults, lg), style={**scroll, "paddingRight": "12px", "paddingTop": "6px"}
                ),
            ],
            style={**column, "flex": "0 0 380px", "borderRight": f"1px solid {GRID}"},
        )
        right = html.Div(
            [
                html.Div(
                    [
                        assumptions,
                        grouping,
                        tabs,
                        # target status of the overview: stays in view, so its links to the markers reach every chart
                        html.Div(
                            id="status-line",
                            style={"margin": "6px 0 0", "maxHeight": "30vh", "overflowY": "auto"},
                        ),
                    ],
                    style={**head, "paddingLeft": "12px"},
                ),
                html.Div(
                    [
                        html.Div(
                            c, id={"type": "tabc", "key": v}, style={} if v == tab else {"display": "none"}
                        )
                        for v, c in contents.items()
                    ],
                    style={**scroll, "paddingLeft": "12px"},
                ),
            ],
            style={**column, "flex": "1 1 auto", "minWidth": 0},
        )
        return html.Div([left, right], style={"display": "flex", "flex": "1 1 auto", "minHeight": 0})

    app.layout = html.Div(
        [
            dcc.Store(id="lang", data=lang),
            dcc.Store(id="mults", data=adapter.defaults()),
            dcc.Store(id="opts", data=default_opts),
            dcc.Store(id="yranges", data={}),
            dcc.Store(id="yranges-compare", data={}),
            html.Div(
                [
                    html.Div(
                        [
                            html.H2(
                                id="title",
                                children=tr(adapter.title, lang),
                                style={"margin": "0", "fontSize": "20px"},
                            ),
                            html.P(
                                id="description",
                                children=tr(adapter.description, lang),
                                style={
                                    "margin": "2px 0 0",
                                    "fontSize": "12px",
                                    "color": INK2,
                                    "maxWidth": "1100px",
                                    **({} if adapter.description else {"display": "none"}),
                                },
                            ),
                        ]
                    ),
                    html.Div(
                        [
                            dcc.RadioItems(
                                id="lang-pick",
                                options=[
                                    {"label": LANGUAGE_NAMES.get(x, x), "value": x} for x in adapter.languages
                                ],
                                value=lang,
                                inline=True,
                                style={
                                    "fontSize": "12px",
                                    "display": "block" if len(adapter.languages) > 1 else "none",
                                },
                            ),
                            *([logo_image(adapter.logo, lang)] if adapter.logo else []),
                        ],
                        style={"display": "flex", "alignItems": "center", "gap": "16px", "flex": "0 0 auto"},
                    ),
                ],
                style={
                    "display": "flex",
                    "justifyContent": "space-between",
                    "alignItems": "center",
                    "flex": "0 0 auto",
                    "paddingBottom": "6px",
                    "borderBottom": f"1px solid {GRID}",
                    "marginBottom": "6px",
                },
            ),
            html.Div(
                id="page",
                children=page(lang, adapter.defaults(), default_opts),
                style={"flex": "1 1 auto", "minHeight": 0, "display": "flex"},
            ),
        ],
        style={
            "fontFamily": FONT,
            "color": INK,
            "padding": "8px 12px",
            "background": "#ffffff",
            "height": "100vh",
            "boxSizing": "border-box",
            "display": "flex",
            "flexDirection": "column",
            "overflow": "hidden",
        },
    )

    @app.callback(
        Output({"type": "tabc", "key": ALL}, "style"),
        Output("status-line", "style"),
        Input("tabs", "value"),
        State({"type": "tabc", "key": ALL}, "id"),
    )
    def _tab(value, ids):
        """Shows the content of the chosen tab; the target status belongs to the overview."""
        status = {"margin": "6px 0 0", "maxHeight": "30vh", "overflowY": "auto"}
        return (
            [{} if i["key"] == value else {"display": "none"} for i in ids],
            status if value == "overview" else {**status, "display": "none"},
        )

    @app.callback(
        Output("page", "children"),
        Output("lang", "data"),
        Output("title", "children"),
        Output("description", "children"),
        Input("lang-pick", "value"),
        State("mults", "data"),
        State("opts", "data"),
        State("facet", "value"),
        State("preset", "value"),
        State("tabs", "value"),
        prevent_initial_call=True,
    )
    def _language(lg, mults, opts, facet, preset, tab):
        return (
            page(lg, mults, opts, facet, preset, tab),
            lg,
            tr(adapter.title, lg),
            tr(adapter.description, lg),
        )

    @app.callback(
        Output({"type": "lever", "key": ALL}, "value"),
        Output({"type": "opt", "key": ALL}, "value"),
        Input("preset", "value"),
        Input("reset", "n_clicks"),
        State({"type": "lever", "key": ALL}, "id"),
        State({"type": "opt", "key": ALL}, "id"),
        State("opts", "data"),
        prevent_initial_call=True,
    )
    def _preset(name, _reset, lever_ids, opt_ids, opts):
        """Loads the chosen scenario; Reset loads it again after the levers were moved."""
        if not name:
            return no_update, no_update
        mm, oo = _preset_values(presets[name], opts)
        return [round(float(mm[i["key"]]), 2) for i in lever_ids], [oo[i["key"]] for i in opt_ids]

    @app.callback(
        Output("preset-changed", "children"),
        Output({"type": "lvbox", "key": ALL}, "style"),
        Output({"type": "lvbox", "key": ALL}, "title"),
        Output({"type": "grp", "key": ALL}, "children"),
        Input("mults", "data"),
        Input("opts", "data"),
        Input("preset", "value"),
        State({"type": "lvbox", "key": ALL}, "id"),
        State({"type": "grp", "key": ALL}, "id"),
        State("lang", "data"),
    )
    def _changed(mults, opts, name, box_ids, grp_ids, lg):
        """Marks the levers that differ from the chosen scenario and counts them per group."""
        mm, oo = (
            _preset_values(presets[name], opts) if name in presets else (adapter.defaults(), default_opts)
        )
        moved = {k for k, v in mm.items() if k in mults and abs(float(mults[k]) - round(float(v), 2)) > 1e-9}
        styles = [
            {**LEVER_BOX, "borderLeft": f"3px solid {CHANGED if i['key'] in moved else 'transparent'}"}
            for i in box_ids
        ]
        titles = [
            t("h_lever_changed", lg).format(m=f"{round(float(mm[i['key']]), 2):g}")
            if i["key"] in moved
            else None
            for i in box_ids
        ]
        counts = []
        for g in grp_ids:
            keys_g = [lv.key for lv in adapter.levers if lv.sector == g["key"]]
            n_moved = sum(k in moved for k in keys_g)
            text = t("n_levers", lg).format(n=len(keys_g))
            if n_moved:
                text += ", " + t("n_changed", lg).format(n=n_moved)
            counts.append(f" ({text})")
        changed = moved or any(opts.get(k) != v for k, v in oo.items())
        return (t("changed", lg) if changed and name in presets else ""), styles, titles, counts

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

    def baseline(name: str | None, mults: dict, opts: dict, lg: str) -> tuple[str, pd.DataFrame] | None:
        """The chosen scenario as loaded, when the levers or assumptions differ from it (central run, cached)."""
        if name not in presets:
            return None
        mm, oo = _preset_values(presets[name], opts)
        mm = {k: round(float(v), 2) for k, v in mm.items()}
        if keys(mm, oo) == keys(mults, opts):
            return None
        label = t("baseline_legend", lg).format(name=tr(presets[name]["label"], lg))
        return label, _run(*keys(mm, oo))

    def references(opts: dict) -> dict:
        """References of the charts; the live reference is the run with every lever at its lowest setting under the
        chosen assumptions (cached like every run)."""
        if not adapter.reference_live:
            return adapter.references
        live = _run(*keys(adapter.reference_multipliers(), {k: v for k, v in opts.items() if k != "band"}))
        r = adapter.references.get(adapter.reference_live, {})
        return {**adapter.references, adapter.reference_live: {**r, "results": live}}

    series = {s.quantity: s for s in adapter.pathways}

    def chart_figure(
        k: str, central, band_runs, lg: str, climate=None, refs=None, baseline=None
    ) -> go.Figure:
        """One chart; `baseline` (label, results) is the chosen scenario before the levers were moved."""
        if k in series:
            return fig_series(
                series[k],
                central,
                lg,
                band_runs,
                adapter.references if refs is None else refs,
                adapter.targets,
                climate,
                adapter.markers,
                adapter.external_series,
                baseline,
            )
        if k in adapter.context_figures:
            return adapter.context_figures[k].make(lg)
        title = tr(adapter.sectors[k], lg) if k in adapter.sectors else k
        if k in adapter.lines:
            parts = adapter.lines[k]
            stacked = k in adapter.stacked_lines
            return fig_lines(
                parts, central, title, lg, tr(parts[0].unit, lg), stacked, band_runs, climate, baseline
            )
        parts = adapter.stacks[k]
        return fig_stack(parts, central, title, lg, tr(parts[0].unit, lg), band_runs, climate, baseline)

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
        State("yranges", "data"),
    )
    def _overview(facet, mults, opts, bands, lg, yranges):
        """Sections of the overview for the chosen grouping, collapsible; the charts are refreshed by _update."""
        central, band_runs, climate = results(mults, opts, bands)

        def make(i, k):
            fig = chart_figure(k, central, band_runs, lg, climate, references(opts))
            hold_y(fig, (yranges or {}).get(k))
            return graph(fig, chart_help(k, lg), {"type": "ov-fig", "key": f"{i}:{k}"})

        return sectioned(facet, chart_keys(adapter), make, lg)

    @app.callback(
        Output("status-line", "children"),
        Output({"type": "ov-fig", "key": ALL}, "figure"),
        Output("yranges", "data"),
        Input("mults", "data"),
        Input("opts", "data"),
        Input("bands", "value"),
        State({"type": "ov-fig", "key": ALL}, "id"),
        State("lang", "data"),
        State("preset", "value"),
        State("yranges", "data"),
    )
    def _update(mults, opts, bands, fig_ids, lg, preset, yranges):
        central, band_runs, climate = results(mults, opts, bands)
        status = target_status(central, adapter.targets, band_runs, climate)
        rows = status_rows(status, adapter.targets, lg)

        def year_part(r):
            """One target year inside the chip of its quantity; linked with its marker in the charts."""
            return html.Span(
                f"{'✓' if r['met'] else '✗'} {r['year']} ({r['margin']})",
                className="tgt-chip",
                title=f"{r['label']} {r['year']}: {r['status']}",
                **{"data-target": r["id"]},
                style={
                    "color": GOOD if r["met"] else CRITICAL,
                    "padding": "0 4px",
                    "borderRadius": "6px",
                    "cursor": "default",
                    "whiteSpace": "nowrap",
                },
            )

        def quantity_chip(sel):
            """All target years of one quantity in one chip: green all met, red all missed, amber mixed."""
            n_met = sum(r["met"] for r in sel)
            colour = GOOD if n_met == len(sel) else CRITICAL if n_met == 0 else SERIES[3]
            return html.Span(
                [
                    html.Span(sel[0]["label"] + ":", style={"marginRight": "2px"}),
                    *(year_part(r) for r in sel),
                ],
                title=tr(adapter.help.get(sel[0]["quantity"]), lg) or None,
                style={
                    "border": f"1px {'solid' if sel[0]['hard'] else 'dashed'} {colour}",
                    "borderLeft": f"5px solid {colour}",
                    "borderRadius": "8px",
                    "padding": "2px 6px",
                    "marginRight": "6px",
                    "fontSize": "12px",
                    "display": "inline-block",
                    "marginBottom": "4px",
                },
            )

        tiles = []
        for flag, key in ((True, "hard_targets"), (False, "reported_targets")):
            sel = [r for r in rows if r["hard"] == flag]
            if not sel:
                continue
            groups: dict = {}
            for r in sel:
                groups.setdefault((r["quantity"], r["label"]), []).append(r)
            n_met = sum(r["met"] for r in sel)
            tiles.append(
                html.Details(
                    [
                        html.Summary(
                            [
                                html.Span(t(key, lg) + ": ", style={"fontWeight": 600}),
                                html.Span(
                                    t("n_met", lg).format(k=n_met, n=len(sel)),
                                    style={"color": GOOD if n_met == len(sel) else CRITICAL},
                                ),
                                info(t("h_chips", lg)) if flag else "",
                            ],
                            style={"cursor": "pointer", "fontSize": "13px", "margin": "2px 0"},
                        ),
                        html.Div(
                            [quantity_chip(g) for g in groups.values()], style={"margin": "4px 0 4px 14px"}
                        ),
                    ],
                    open=flag or not any(r["hard"] for r in rows),  # reported targets folded below hard ones
                )
            )
        refs = references(opts)
        base = baseline(preset, mults, opts, lg)
        figs = {k: chart_figure(k, central, band_runs, lg, climate, refs, base) for k in chart_keys(adapter)}
        ranges = dict(yranges or {})
        for k, fig in figs.items():
            rng = hold_y(fig, ranges.get(k))
            if rng is not None:
                ranges[k] = rng
        return tiles, [figs[i["key"].split(":", 1)[1]] for i in fig_ids], ranges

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
        Output("yranges-compare", "data"),
        Input("compare-pick", "value"),
        Input("facet", "value"),
        Input("mults", "data"),  # the current setting follows every lever and assumption
        Input("opts", "data"),
        State("lang", "data"),
        State("yranges-compare", "data"),
    )
    def _compare(picked, facet, mults, opts, lg, yranges):
        ranges = dict(yranges or {})
        scen = {t("current", lg): (mults, opts)}
        for k in (picked or [])[:3]:
            scen[tr(presets[k]["label"], lg)] = _preset_values(presets[k])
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
            _layout(fig, tr(s.label, lg), tr(s.unit, lg))
            rng = hold_y(fig, ranges.get(q))
            if rng is not None:
                ranges[q] = rng
            return graph(fig, tr(s.help, lg))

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
        return [*sectioned(facet, [s.quantity for s in adapter.pathways], make, lg), table], ranges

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
