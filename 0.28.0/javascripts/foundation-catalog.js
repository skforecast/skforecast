/*!
 * Copyright (c) 2021-present Joaquín Amat Rodrigo and Javier Escobar Ortiz.
 * Part of the skforecast documentation, licensed under CC BY-NC-SA 4.0
 * (https://creativecommons.org/licenses/by-nc-sa/4.0/). It is not covered by the
 * BSD-3-Clause license of the skforecast software.
 * The skforecast trademark and logo are registered with the EUIPO (application
 * number 019109684) and may not be used without permission.
 */
/*
 * Catalog of foundation models (docs/user_guides/foundation-models-catalog.md).
 *
 * Progressive enhancement of the content rendered by
 * tools/docs/hooks/foundation_catalog.py inside .skf-fm: the filters of the
 * table, and one model shown at a time instead of the fourteen sections one
 * after the other. It does nothing on pages without .skf-fm, and the page is
 * complete without it (every section is visible and the table links to them).
 *
 * A model is opened with a link of its row, which scrolls to it, or with the
 * picker above its section, which changes it in place. The rows are not
 * clickable: a row that reacts to a click has no sign that says so. The model
 * shown is the hash of the URL (#tirex2), which is also the id of its heading:
 * a link to a model, from the table of contents or from another page, opens it.
 *
 * With navigation.instant, `document$` emits on every page change: the
 * listeners of the previous page are removed before new ones start.
 */
(function () {
  "use strict";

  var stop = null;
  // Filters in use. Kept here because navigation.instant renders the page again
  // on the first link to one of its sections, which would uncheck them
  var filters = {};

  function start(root) {
    var all = function (selector) {
      return Array.prototype.slice.call(root.querySelectorAll(selector));
    };
    var rows = all("tr[data-model]");
    var models = all(".skf-fm-model");
    var boxes = all("[data-filter]");
    var count = root.querySelector(".skf-fm-count");
    var clear = root.querySelector(".skf-fm-clear");
    var picker = root.querySelector(".skf-fm-picker");
    var select = picker.querySelector("select");
    var smooth = window.matchMedia("(prefers-reduced-motion: reduce)").matches
      ? "auto" : "smooth";

    function show(key) {
      rows.forEach(function (row) {
        row.classList.toggle("skf-fm-selected", row.getAttribute("data-model") === key);
      });
      models.forEach(function (model) {
        model.hidden = model.getAttribute("data-model") !== key;
      });
      select.value = key;
    }

    /* Show a model and bring it into view, with the picker above it. */
    function open(key, behavior) {
      show(key);
      picker.scrollIntoView({ behavior: behavior, block: "start" });
    }

    function filter() {
      var active = boxes.filter(function (box) { return box.checked; });
      filters = {};
      active.forEach(function (box) { filters[box.getAttribute("data-filter")] = true; });
      var shown = 0;
      rows.forEach(function (row) {
        row.hidden = !active.every(function (box) {
          return row.getAttribute("data-" + box.getAttribute("data-filter")) === "1";
        });
        if (!row.hidden) shown += 1;
      });
      count.textContent = active.length
        ? shown + " of " + rows.length + " models" : rows.length + " models";
      clear.hidden = !active.length;
    }

    /* Model named by the hash of the URL, if any. */
    function fromHash() {
      var key = decodeURIComponent((location.hash || "").slice(1));
      return models.some(function (m) { return m.getAttribute("data-model") === key; })
        ? key : null;
    }

    /* A link to a model from outside the table: its section was hidden when
       the browser looked for it. */
    function onHash() {
      var key = fromHash();
      if (key) open(key, "auto");
    }

    function onClick(e) {
      var link = e.target.closest("a");
      if (!link || !root.contains(link)) return;
      if (link.classList.contains("skf-fm-back")) {
        e.preventDefault();
        root.scrollIntoView({ behavior: smooth, block: "start" });
        return;
      }
      var row = link.closest("tr[data-model]");
      if (!row) return;
      e.preventDefault();
      var key = row.getAttribute("data-model");
      history.replaceState(history.state, "", "#" + key);
      open(key, smooth);
      // Keyboard and screen reader users continue from the model
      select.focus({ preventScroll: true });
    }

    function onSelect() {
      show(select.value);
      history.replaceState(history.state, "", "#" + select.value);
    }

    function onClear() {
      boxes.forEach(function (box) { box.checked = false; });
      filter();
    }

    boxes.forEach(function (box) {
      box.checked = filters[box.getAttribute("data-filter")] === true;
      box.addEventListener("change", filter);
    });
    clear.addEventListener("click", onClear);
    select.addEventListener("change", onSelect);
    root.addEventListener("click", onClick);
    // With navigation.instant, a link to a section of the page (the table of
    // contents) raises `popstate` instead of `hashchange`
    window.addEventListener("hashchange", onHash);
    window.addEventListener("popstate", onHash);

    root.classList.add("skf-fm-js");
    root.querySelector(".skf-fm-toolbar").hidden = false;
    picker.hidden = false;
    filter();
    if (fromHash()) open(fromHash(), "auto");
    else show(rows[0].getAttribute("data-model"));

    return function () {
      window.removeEventListener("hashchange", onHash);
      window.removeEventListener("popstate", onHash);
    };
  }

  function init() {
    if (stop) { stop(); stop = null; }
    var root = document.querySelector(".skf-fm");
    if (root) stop = start(root);
  }

  if (typeof document$ !== "undefined" && document$.subscribe) document$.subscribe(init);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
