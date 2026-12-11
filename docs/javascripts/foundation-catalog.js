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
 * The selected model is the hash of the URL (#tirex2), which is also the id of
 * its heading: a link to a model, from the table of contents or from another
 * page, selects it. With navigation.instant, `document$` emits on every page
 * change: the listeners of the previous page are removed before new ones start.
 */
(function () {
  "use strict";

  var stop = null;
  // Filters in use. Kept here because navigation.instant renders the page again
  // on the first link to one of its sections, which would uncheck them
  var filters = {};

  function start(root) {
    var rows = Array.prototype.slice.call(root.querySelectorAll("tr[data-model]"));
    var models = Array.prototype.slice.call(root.querySelectorAll(".skf-fm-model"));
    var boxes = Array.prototype.slice.call(root.querySelectorAll("[data-filter]"));
    var count = root.querySelector(".skf-fm-count");
    var selected = null;

    function select(key) {
      selected = key;
      rows.forEach(function (row) {
        row.classList.toggle("skf-fm-selected", row.getAttribute("data-model") === key);
      });
      models.forEach(function (model) {
        model.hidden = model.getAttribute("data-model") !== key;
      });
    }

    function visible() {
      return rows.filter(function (row) { return !row.hidden; });
    }

    function filter() {
      var active = boxes.filter(function (box) { return box.checked; });
      filters = {};
      active.forEach(function (box) { filters[box.getAttribute("data-filter")] = true; });
      rows.forEach(function (row) {
        row.hidden = !active.every(function (box) {
          return row.getAttribute("data-" + box.getAttribute("data-filter")) === "1";
        });
      });
      var shown = visible();
      count.textContent = shown.length + " of " + rows.length + " models";
      // The selected model no longer matches: select the first one that does
      if (shown.length && shown.every(function (row) {
        return row.getAttribute("data-model") !== selected;
      })) {
        select(shown[0].getAttribute("data-model"));
      }
    }

    /* Model named by the hash of the URL, if any. */
    function fromHash() {
      var key = decodeURIComponent((location.hash || "").slice(1));
      return models.some(function (m) { return m.getAttribute("data-model") === key; })
        ? key : null;
    }

    function onHash() {
      var key = fromHash();
      if (!key) return;
      select(key);
      // The section was hidden when the browser looked for it
      document.getElementById(key).scrollIntoView();
    }

    rows.forEach(function (row) {
      row.addEventListener("click", function (e) {
        var key = row.getAttribute("data-model");
        if (e.target.closest("a")) e.preventDefault();
        select(key);
        // The hash names the model without scrolling: the table stays in view
        history.replaceState(history.state, "", "#" + key);
      });
    });
    boxes.forEach(function (box) {
      box.checked = filters[box.getAttribute("data-filter")] === true;
      box.addEventListener("change", filter);
    });
    // With navigation.instant, a link to a section of the page (the table of
    // contents) raises `popstate` instead of `hashchange`
    window.addEventListener("hashchange", onHash);
    window.addEventListener("popstate", onHash);

    root.classList.add("skf-fm-js");
    root.querySelector(".skf-fm-filters").hidden = false;
    count.hidden = false;
    select(fromHash() || rows[0].getAttribute("data-model"));
    filter();
    if (fromHash()) document.getElementById(selected).scrollIntoView();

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
