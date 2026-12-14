// Links each target's text (span.tgt-chip[data-target]) with its marker in the charts (customdata = target id):
// pointing at a text enlarges the marker and shows its hover label; pointing at a marker highlights the text.
(function () {
  "use strict";

  function graphs() {
    return Array.prototype.slice.call(document.querySelectorAll(".js-plotly-plot"));
  }

  function chips(id) {
    return document.querySelectorAll('.tgt-chip[data-target="' + id + '"]');
  }

  function markerPoints(gd, id) {
    var hits = [];
    (gd.data || []).forEach(function (trace, c) {
      (trace.customdata || []).forEach(function (v, p) {
        if (v === id) hits.push({ curveNumber: c, pointNumber: p });
      });
    });
    return hits;
  }

  function setSize(gd, hits, big) {
    hits.forEach(function (h) {
      var trace = gd.data[h.curveNumber];
      var n = trace.x.length;
      var size = Array.isArray(trace.marker.size) ? trace.marker.size.slice() : new Array(n).fill(trace.marker.size || 12);
      size[h.pointNumber] = big ? 22 : 12;
      window.Plotly.restyle(gd, { "marker.size": [size] }, [h.curveNumber]);
    });
  }

  function highlight(id, on) {
    chips(id).forEach(function (el) { el.classList.toggle("tgt-hl", on); });
  }

  document.addEventListener("mouseover", function (e) {
    var el = e.target.closest && e.target.closest(".tgt-chip");
    if (!el || !window.Plotly) return;
    var id = el.getAttribute("data-target");
    highlight(id, true);
    graphs().forEach(function (gd) {
      var hits = markerPoints(gd, id);
      if (!hits.length) return;
      setSize(gd, hits, true);
      try { window.Plotly.Fx.hover(gd, hits); } catch (err) { /* chart not drawn yet */ }
    });
  });

  document.addEventListener("mouseout", function (e) {
    var el = e.target.closest && e.target.closest(".tgt-chip");
    if (!el || !window.Plotly) return;
    var id = el.getAttribute("data-target");
    highlight(id, false);
    graphs().forEach(function (gd) {
      var hits = markerPoints(gd, id);
      if (!hits.length) return;
      setSize(gd, hits, false);
      try { window.Plotly.Fx.unhover(gd); } catch (err) { /* ignore */ }
    });
  });

  // marker -> text: attach plotly hover handlers to every chart once it is drawn
  function attach() {
    graphs().forEach(function (gd) {
      if (gd.__tgtLinked || typeof gd.on !== "function") return;
      gd.__tgtLinked = true;
      var active = [];
      gd.on("plotly_hover", function (ev) {
        active.forEach(function (id) { highlight(id, false); });
        active = (ev.points || []).map(function (p) { return p.customdata; })
          .filter(function (v) { return typeof v === "string" && v.indexOf("|") > 0; });
        active.forEach(function (id) { highlight(id, true); });
      });
      gd.on("plotly_unhover", function () {
        active.forEach(function (id) { highlight(id, false); });
        active = [];
      });
    });
  }
  new MutationObserver(attach).observe(document.documentElement, { childList: true, subtree: true });
})();

// charts inside a section that was closed when drawn get their size when the section opens
document.addEventListener("toggle", function (e) {
  if (e.target.tagName !== "DETAILS" || !e.target.open || !window.Plotly) return;
  e.target.querySelectorAll(".js-plotly-plot").forEach(function (gd) { window.Plotly.Plots.resize(gd); });
}, true);
