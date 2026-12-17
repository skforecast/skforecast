/*!
 * Copyright (c) 2021-present Joaquín Amat Rodrigo and Javier Escobar Ortiz.
 * Part of the skforecast documentation, licensed under CC BY-NC-SA 4.0
 * (https://creativecommons.org/licenses/by-nc-sa/4.0/). It is not covered by the
 * BSD-3-Clause license of the skforecast software.
 * The skforecast trademark and logo are registered with the EUIPO (application
 * number 019109684) and may not be used without permission.
 */
/*
 * Benchmark of foundation models (docs/user_guides/foundation-models-benchmark.md).
 *
 * Progressive enhancement of the content rendered by
 * tools/docs/hooks/foundation_benchmark.py. It does nothing on other pages.
 *
 * - Views: the chart, the cards and the table are rendered once per view
 *   (data-view: naive, naive-exog, lightgbm) and the controls choose which one
 *   is shown, with one line that says what it is. LightGBM uses the exogenous
 *   variables, so that view always includes them. Without this script the
 *   first view is shown and the controls stay hidden.
 * - Tooltip of the marks of the charts: each mark carries its text in
 *   `data-tip` (title|line|line). It is shown on hover and on keyboard focus;
 *   every value is also in the tables.
 */
(function () {
  "use strict";

  function start(chart) {
    var tip = document.createElement("div");
    tip.className = "skf-fb-tip";
    tip.hidden = true;
    chart.appendChild(tip);

    function show(mark, x, y) {
      var lines = mark.getAttribute("data-tip").split("|");
      tip.textContent = "";
      lines.forEach(function (line, i) {
        var node = document.createElement(i === 0 ? "strong" : "span");
        node.textContent = line;
        tip.appendChild(node);
      });
      tip.hidden = false;
      var box = chart.getBoundingClientRect();
      var left = x - box.left + 14;
      if (left + tip.offsetWidth > box.width - 4) left = x - box.left - tip.offsetWidth - 14;
      var top = y - box.top + 14;
      if (top + tip.offsetHeight > box.height - 4) top = y - box.top - tip.offsetHeight - 10;
      tip.style.left = Math.max(left, 4) + "px";
      tip.style.top = Math.max(top, 4) + "px";
    }

    function hide() { tip.hidden = true; }

    Array.prototype.forEach.call(chart.querySelectorAll("[data-tip]"), function (mark) {
      mark.addEventListener("pointermove", function (event) {
        show(mark, event.clientX, event.clientY);
      });
      mark.addEventListener("pointerleave", hide);
      mark.addEventListener("focus", function () {
        var box = mark.getBoundingClientRect();
        show(mark, box.left + box.width / 2, box.top + box.height / 2);
      });
      mark.addEventListener("blur", hide);
    });
  }

  function views(controls) {
    var radios = controls.querySelectorAll('input[name="skf-fb-baseline"]');
    var exog = controls.querySelector('input[name="skf-fb-exog"]');
    var status = controls.querySelector(".skf-fb-status");
    var wanted = exog.checked;   // What the reader chose, kept while LightGBM forces it

    function update() {
      var baseline = controls.querySelector('input[name="skf-fb-baseline"]:checked').value;
      var forced = baseline === "lightgbm";
      exog.disabled = forced;
      exog.checked = forced || wanted;
      var view = forced ? "lightgbm" : (exog.checked ? "naive-exog" : "naive");
      status.textContent = status.getAttribute("data-" + view);
      Array.prototype.forEach.call(
        document.querySelectorAll(".skf-fb-views > [data-view]"),
        function (block) { block.hidden = block.getAttribute("data-view") !== view; }
      );
    }

    Array.prototype.forEach.call(radios, function (radio) {
      radio.addEventListener("change", update);
    });
    exog.addEventListener("change", function () { wanted = exog.checked; update(); });
    controls.hidden = false;
    update();
  }

  function init() {
    Array.prototype.forEach.call(
      document.querySelectorAll(".skf-fb-chart:not(.skf-fb-js)"),
      function (chart) { chart.classList.add("skf-fb-js"); start(chart); }
    );
    var controls = document.querySelector(".skf-fb-controls:not(.skf-fb-js)");
    if (controls) { controls.classList.add("skf-fb-js"); views(controls); }
  }

  if (typeof document$ !== "undefined" && document$.subscribe) document$.subscribe(init);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
