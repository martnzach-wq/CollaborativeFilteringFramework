# Strategy dashboard

`regsim.app.strategy_dash` (decision D66) shows a local climate strategy on the SD model: the levers as multiples m
of the stated level, live model runs, targets and margins, the response and climate bands kept apart, lever
contributions, scenario comparison and the assumptions behind each lever. It is city-independent; a city supplies a
`StrategyAdapter` (`regsim.app.strategy_adapter`).

## Adapter

| Attribute or method | Content |
|---|---|
| `title`, `sectors` | page title and lever sectors, per language (`{"de": ..., "en": ...}`) |
| `levers` | `LeverSpec`: key (backcast group), sector, label, bounds, effect class (D63), confidence, the strategy level in natural units, ids of the data-gap register, help text |
| `presets` | named multipliers and options, e.g. the backcast solutions (D64) |
| `targets` | `TargetSpec`: quantity, year, value, change against a year or level, bound (max / min), hard or reported |
| `pathways`, `stacks` | series of the main charts and stacked compositions at milestone years |
| `help` | tooltips by key (preset names, option keys, stack keys, target quantities); `SeriesSpec.help` for the charts |
| `facets`, `tags` | groupings of the overview (`Facet`: key, label, ordered sections, sections open on load) and, per chart key (pathway quantity or stack key), its section in each facet (one value or several); the page offers a switch between facets, untagged charts go to "Other" |
| `sections` | fixed overview sections, used when there are no facets |
| `options` | city choices (climate member, driver variant, timing) |
| `response_bands`, `climate_series` | which option values form the response band; which series carry a climate band |
| `references` | reference pathways (e.g. the run without strategy) |
| `data_gaps` | register table (id, item, current value, importance, informant) |
| `run(multipliers, options)` | results of one scenario (index year); `options["band"]` selects a response band |
| `run_many`, `run_climate_band`, `level_text` | parallel runs, the climate band (long table), the lever in natural units at m |

## Views

1. **Overview:** status of all targets (icon and text; hard solid, reported dashed), then the sections of pathways
   with target markers (filled: hard, open: reported; green when met, red when missed) and the reference, and the
   stacked compositions at the milestone years, two charts per row, in collapsible sections of the chosen grouping
   (`overview_sections`). A target's text and its marker are linked:
   pointing at one highlights the other (`assets/target_link.js`; markers carry the target id as `customdata`).
2. **Targets and margins:** per target and year the central value and margin, the margins in each response band and
   the lowest margin over the climate members; met within the solver tolerance.
3. **Bands:** response band as a shaded envelope on the pathways, climate band (min–max, median) on the series that
   depend on the climate; the two are never merged.
4. **Lever contributions:** one-at-a-time change of each hard target when a lever is set to its reference.
5. **Compare:** the current setting against up to three presets, pathways and multipliers.
6. **Assumptions and data gaps:** the register, with columns `<name>_<lang>` used where present.

Each lever carries its effect class and confidence as labels, so that a result shows which part the model estimates
and which part is an input. Colours follow the reference palette of the dataviz method (fixed categorical order,
status colours with icon and text). Every control, chart and target carries an explanation as a tooltip (ⓘ), and each
view opens with a short introduction. Languages: German and English, switchable.

## Running

`create_strategy_app(adapter, lang="de").run()` for local use; `app.server` is the WSGI application for a server
(one worker process, the adapter holds the model; access protection in front of it).

## Adding outputs

A new chart needs no dashboard code: the city adds a `SeriesSpec` to `pathways` (or a list to `stacks`), makes sure
its run returns the column, and tags it in each facet, e.g.
`tags["heat_days"] = {"theme": "heat", "goal": "adaptation", "sector": "health"}`. A new grouping is one more
`Facet`. A chart that serves two sections of one facet (e.g. cooling electricity under mitigation and adaptation)
takes a tuple.
