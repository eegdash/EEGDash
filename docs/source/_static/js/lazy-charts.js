/* lazy-charts.js — load Plotly and render the summary-page charts only when
   the user opens a chart tab. Pairs with the capture-stub inlined at the top
   of dataset_summary.rst. See docs/maintenance/docs-perf.md. */
(function () {
  'use strict';
  var PLOTLY_SRC = 'https://cdn.plot.ly/plotly-3.1.0.min.js';
  var state = 'idle'; // idle -> loading -> loaded

  function drain() {
    var q = window.__plotlyQueue || [];
    var rec;
    while ((rec = q.shift())) {
      try {
        var p = window.Plotly.newPlot.apply(window.Plotly, rec.args);
        // Replay captured .then callbacks (e.g. the kde/ridgeline spinner-hide)
        // against the real render promise.
        if (rec.then && rec.then.length && p && typeof p.then === 'function') {
          rec.then.forEach(function (cb) { p = p.then(cb); });
        }
      } catch (e) { /* skip one bad chart */ }
    }
  }
  function loadPlotly() {
    if (state !== 'idle') return;
    state = 'loading';
    var retry = document.querySelector('.chart-retry');
    if (retry) retry.remove();
    var s = document.createElement('script');
    s.src = PLOTLY_SRC;
    s.onload = function () { state = 'loaded'; drain(); };
    s.onerror = function () {
      state = 'idle';
      s.remove();
      var retry = document.createElement('button');
      retry.className = 'chart-retry';
      retry.type = 'button';
      retry.textContent = 'Charts could not load. Retry';
      retry.onclick = function () { retry.remove(); loadPlotly(); };
      document.querySelector('.sd-tab-set').before(retry);
    };
    document.head.appendChild(s);
  }
  function bind() {
    // Only dataset_summary.rst installs the capture-stub (window.__plotlyQueue)
    // and has Plotly charts. Other pages (home, per-dataset Brief pages) also
    // have .sd-tab-set — bail so clicking their tabs never fetches Plotly.
    if (!window.__plotlyQueue) return;
    var set = document.querySelector('.sd-tab-set');
    if (!set) return;
    // On small screens eleven labels take a full screen before the table.
    var inputs = Array.from(set.querySelectorAll(':scope > input[type="radio"]'));
    if (!inputs.length) return;
    var select = document.createElement('select');
    select.className = 'catalog-view';
    select.setAttribute('aria-label', 'Catalog view');
    inputs.forEach(function (input) {
      select.add(new Option(input.labels[0].textContent.trim(), input.id, false, input.checked));
      input.addEventListener('change', function () {
        select.value = input.id;
        if (input !== inputs[0]) loadPlotly();
      });
    });
    select.addEventListener('change', function () {
      inputs[select.selectedIndex].click();
    });
    set.before(select);
    if (select.selectedIndex > 0) loadPlotly();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', bind);
  else bind();
})();
