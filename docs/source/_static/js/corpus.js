/* EEGDash Corpus pages: one tooltip for every [data-tip], the toggles (hours/datasets, order), the tables.
   Each part is a no-op when its elements are absent. Loaded only on corpus/ pages (layout.html gate). */
(function () {
  "use strict";
  function all(sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); }

  // --- tooltip ---------------------------------------------------------------------------------------------
  var tip = document.createElement("div");
  tip.className = "corpus corpus-tip"; tip.hidden = true; tip.setAttribute("role", "tooltip");
  document.body.appendChild(tip);
  function place(x, y) {
    var w = tip.offsetWidth, h = tip.offsetHeight, l = x + 14, t = y + 14;
    if (l + w > innerWidth - 8) l = x - w - 14;
    if (t + h > innerHeight - 8) t = y - h - 14;
    tip.style.left = Math.max(4, l) + "px"; tip.style.top = Math.max(4, t) + "px";
  }
  window.corpusTip = function (text, x, y) {  // shared with corpus-3d.js
    if (!text) { tip.hidden = true; return; }
    tip.textContent = text; tip.hidden = false; place(x, y);
  };
  function fromEvent(ev) {
    var t = ev.target.closest && ev.target.closest(".corpus [data-tip]");
    if (t) window.corpusTip(t.getAttribute("data-tip"), ev.clientX, ev.clientY);
    else if (!ev.target.closest || !ev.target.closest(".corpus-3d-canvas")) tip.hidden = true;
  }
  document.addEventListener("mouseover", fromEvent);
  document.addEventListener("focusin", function (ev) {
    var t = ev.target.closest && ev.target.closest(".corpus [data-tip]");
    if (t) { var r = t.getBoundingClientRect(); window.corpusTip(t.getAttribute("data-tip"), r.left + r.width / 2, r.bottom); }
  });
  document.addEventListener("focusout", function () { tip.hidden = true; });
  document.addEventListener("pointerdown", fromEvent);
  document.addEventListener("mousemove", function (ev) { if (!tip.hidden) place(ev.clientX, ev.clientY); });
  document.addEventListener("scroll", function () { tip.hidden = true; }, true);

  // --- toggles: every toggle of a group stays in step; targets carry data-corpus-group ----------------------
  function reorder(box, by) {
    var pitch = +box.getAttribute("data-pitch"), rows = all("g.corpus-row", box);
    rows.sort(function (a, b) {
      var x = a.getAttribute("data-k-" + by), y = b.getAttribute("data-k-" + by);
      if (by === "name") return x.localeCompare(y);
      if (x === "" || y === "") return (x === "") - (y === "");
      return +y - +x;
    });
    rows.forEach(function (r, j) { r.setAttribute("transform", "translate(0," + j * pitch + ")"); });
  }
  function setGroup(group, value) {
    all('.corpus-toggle[data-corpus-group="' + group + '"] button').forEach(function (b) {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-value") === value));
    });
    all('[data-corpus-group="' + group + '"]:not(.corpus-toggle)').forEach(function (el) {
      el.setAttribute("data-corpus-state", value);
      all("circle.corpus-el", el).forEach(function (c) {
        c.setAttribute("class", "corpus-el corpus-q" + c.getAttribute("data-q-" + value));
        c.setAttribute("r", c.getAttribute("data-r-" + value));
      });
    });
    if (group === "order") all(".corpus-sortable").forEach(function (box) { reorder(box, value); });
    document.dispatchEvent(new CustomEvent("corpus:toggle", { detail: { group: group, value: value } }));
  }
  document.addEventListener("click", function (ev) {
    var b = ev.target.closest && ev.target.closest(".corpus-toggle button");
    if (b) setGroup(b.parentNode.getAttribute("data-corpus-group"), b.getAttribute("data-value"));
  });

  // --- tables: text + status filter, numeric sort with blanks last ---------------------------------------
  all(".corpus-table-block").forEach(function (block) {
    var tbody = block.querySelector("tbody"), rows = all("tr", tbody), q = block.querySelector(".corpus-q"),
        st = block.querySelector(".corpus-status"), cnt = block.querySelector(".corpus-count");
    function apply() {
      var text = q ? q.value.trim().toLowerCase() : "", s = st ? st.value : "", n = 0;
      rows.forEach(function (r) {
        var status = r.getAttribute("data-status");
        var ok = (!s || status === s)
          && (!text || r.textContent.toLowerCase().indexOf(text) >= 0);
        r.hidden = !ok; if (ok) n++;
      });
      if (cnt) cnt.textContent = n + " of " + rows.length + " datasets";
    }
    if (q) q.addEventListener("input", apply);
    if (st) st.addEventListener("change", apply);
    all("th", block).forEach(function (th, k) {
      function sort() {
        var asc = th.getAttribute("aria-sort") !== "ascending", num = th.getAttribute("data-num") === "1";
        all("th", block).forEach(function (h) { h.removeAttribute("aria-sort"); });
        th.setAttribute("aria-sort", asc ? "ascending" : "descending");
        rows.sort(function (a, b) {
          var x = a.cells[k].getAttribute("data-v"), y = b.cells[k].getAttribute("data-v");
          if (x === "" || y === "") return (x === "") - (y === "");  // blanks last either way
          if (num) return asc ? x - y : y - x;
          return asc ? x.localeCompare(y) : y.localeCompare(x);
        });
        rows.forEach(function (r) { tbody.appendChild(r); });
      }
      th.addEventListener("click", sort);
      th.addEventListener("keydown", function (ev) { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); sort(); } });
    });
    apply();
  });

  // --- landing layer: copy buttons on code blocks, scrollspy for the chapter subnav ----------------------
  all(".corpus-quick pre, .corpus-bib pre, .corpus-usage pre").forEach(function (pre) {
    var btn = document.createElement("button");
    btn.type = "button"; btn.className = "corpus-copy"; btn.textContent = "Copy";
    btn.setAttribute("aria-label", "Copy code to clipboard");
    pre.appendChild(btn);
    btn.addEventListener("click", function () {
      var text = (pre.querySelector("code") || pre).innerText.replace(/\nCopy$/, "");
      function done() {
        btn.textContent = "Copied \u2713"; btn.classList.add("done");
        setTimeout(function () { btn.textContent = "Copy"; btn.classList.remove("done"); }, 1600);
      }
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(done, done);
      else { var ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select(); try { document.execCommand("copy"); } catch (err) {} ta.remove(); done(); }
    });
  });
  var win = document.getElementById("corpus-win"), winOut = document.getElementById("corpus-win-out");
  if (win && winOut) win.addEventListener("input", function () {
    var s = +win.value;
    winOut.textContent = s + " s, " + (s * 200).toLocaleString("en-US") + " points at 200 Hz";
  });
  all(".corpus-share-copy").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var url = btn.getAttribute("data-url") || "https://eegdash.org/corpus/";
      function done() { btn.textContent = "Link copied \u2713"; setTimeout(function () { btn.textContent = "Copy link"; }, 1600); }
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(url).then(done, done);
    });
  });
  // --- animations: scroll reveal with stagger, count-up numerals, bar growth (reduced-motion safe) --------
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var revealEls = all(".corpus-figure, .corpus-tk-card, .corpus-result, .corpus-card, .corpus-punch, .corpus-quick .corpus-qcard");
  revealEls.forEach(function (el, i) {
    el.classList.add("corpus-reveal");
    el.style.transitionDelay = (i % 6) * 60 + "ms";
  });
  function countUp(el) {
    if (el.dataset.counted) return;  // one settle per numeral, ever: figure and card both observe it
    var m = el.textContent.match(/^([\d,]+(?:\.\d+)?)(.*)$/);
    if (!m || reduce) return;
    el.dataset.counted = "1";
    var target = parseFloat(m[1].replace(/,/g, "")), suffix = m[2], dec = (m[1].split(".")[1] || "").length, t0 = null;
    function frame(t) {
      if (!t0) t0 = t;
      var p = Math.min((t - t0) / 650, 1), v = target * (1 - Math.pow(1 - p, 3));
      el.textContent = v.toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec }) + suffix;
      if (p < 1) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }
  if ("IntersectionObserver" in window && !reduce) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting) return;
        var el = en.target;
        el.classList.add("in");
        setTimeout(function () { el.style.transitionDelay = ""; }, 700);
        all(".corpus-tk-big", el).forEach(countUp);
        io.unobserve(el);
      });
    }, { threshold: 0.04 });
    revealEls.forEach(function (el) { io.observe(el); });
    all(".corpus-figure").forEach(function (f) { io.observe(f); });
  } else {
    revealEls.forEach(function (el) { el.classList.add("in"); });
    all(".corpus-figure").forEach(function (f) { f.classList.add("in"); });
  }
  // --- Sankey dots: canvas behind the dataset flow, dots travel the bands (LAION pipeline-flow pattern) ---
  (function () {
    var cv = document.querySelector(".corpus-sf-canvas");
    if (!cv) return;
    var ctx = cv.getContext("2d"), dots = [], raf = null, W = 0, H = 0;
    function size() {
      var r = cv.parentElement.getBoundingClientRect();
      W = cv.width = Math.max(50, r.width); H = cv.height = Math.max(30, r.height);
    }
    size(); addEventListener("resize", size);
    for (var i = 0; i < 42; i++) dots.push({ x: 0.18 + Math.random() * 0.8, y: 0.28 + Math.random() * 0.4, s: 0.0006 + Math.random() * 0.0016, r: 1 + Math.random() * 1.8, o: Math.random() < 0.25 });
    function draw() {
      ctx.clearRect(0, 0, W, H);
      dots.forEach(function (d) {
        ctx.beginPath(); ctx.arc(d.x * W, d.y * H, d.r, 0, 7);
        ctx.fillStyle = d.o ? "rgba(247,148,29,.75)" : "rgba(0,108,163,.55)"; ctx.fill();
      });
    }
    function tick() {
      dots.forEach(function (d) { d.x += d.s; if (d.x > 0.99) { d.x = 0.18; d.y = 0.28 + Math.random() * 0.4; } });
      draw(); raf = requestAnimationFrame(tick);
    }
    if (reduce) { draw(); return; }
    var io2 = new IntersectionObserver(function (en) {
      if (en[0].isIntersecting && !raf) tick();
      else if (!en[0].isIntersecting && raf) { cancelAnimationFrame(raf); raf = null; }
    });
    io2.observe(cv);
    document.addEventListener("visibilitychange", function () { if (document.hidden && raf) { cancelAnimationFrame(raf); raf = null; } });
  })();
  // --- REVE figure: one state (channels, mask, size, play) drives grid, readouts and detail panel ----------
  (function () {
    var root = document.getElementById("corpus-reve-root");
    if (!root) return;
    var STOPS = [6, 19, 32, 62, 129, 256];
    var SIZES = [
      { n: "Small", d: 12, layers: 4, dim: 512, params: "12 M" },
      { n: "Base", d: 22, layers: 22, dim: 512, params: "69 M" },
      { n: "Large", d: 34, layers: 22, dim: 1250, params: "408 M" },
    ];
    var state = { c: 62, mask: 55, size: 1, seed: 7, playing: false, timer: null };
    var grid = document.getElementById("corpus-reve-grid"), cIn = document.getElementById("corpus-reve-c"),
        mIn = document.getElementById("corpus-reve-m"), ticks = document.getElementById("corpus-reve-c-ticks"),
        sizesEl = document.getElementById("corpus-reve-sizes"), play = document.getElementById("corpus-reve-play");
    function rng(seed) { return function () { seed |= 0; seed = seed + 0x6D2B79F5 | 0; var t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
    STOPS.forEach(function (c, i) {
      var b = document.createElement("button"); b.type = "button"; b.textContent = c;
      b.style.left = (2 + i * 19.2) + "%"; b.setAttribute("aria-label", c + " channels");
      b.addEventListener("click", function () { cIn.value = i; state.c = c; render(); });
      ticks.appendChild(b);
    });
    SIZES.forEach(function (s, i) {
      var b = document.createElement("button"); b.type = "button"; b.className = "corpus-reve-size";
      b.innerHTML = '<span style="height:36px;display:flex;align-items:center"><i style="width:' + s.d + 'px;height:' + s.d + 'px"></i></span><b>' + s.n + "</b><span>" + s.params + "</span>";
      b.addEventListener("click", function () { state.size = i; render(); });
      sizesEl.appendChild(b);
    });
    function render() {
      var C = state.c, rows = Math.min(C, 10), p = 11, rand = rng(state.seed * 997 + C);
      var cells = [], dropped = {};
      var nDrop = Math.max(1, Math.round(rows * 0.1));
      while (Object.keys(dropped).length < nDrop) dropped[Math.floor(rand() * rows)] = 1;
      var masked = {};
      var target = Math.round(rows * p * state.mask / 100), have = 0;
      for (var k = 0; k < 60 && have < target; k++) {
        var r0 = Math.floor(rand() * rows), c0 = Math.floor(rand() * 8), h = 2 + Math.floor(rand() * 2), w = 2 + Math.floor(rand() * 3);
        for (var r = r0; r < Math.min(rows, r0 + h); r++) for (var c = c0; c < Math.min(p, c0 + w); c++) {
          var key = r + ":" + c; if (have < target && !masked[key] && !dropped[r]) { masked[key] = 1; have++; }
        }
      }
      for (var r = 0; r < rows; r++) for (var c = 0; c < p; c++)
        cells.push('<span class="corpus-reve-cell' + (dropped[r] ? " d" : masked[r + ":" + c] ? " m" : "") + '"></span>');
      grid.innerHTML = cells.join("");
      var labEl = root.querySelector(".corpus-reve-gridlab");
      if (!labEl) { labEl = document.createElement("div"); labEl.className = "corpus-reve-gridlab"; grid.after(labEl); }
      labEl.textContent = C > rows ? "Showing " + rows + " of " + C + " channels x 11 patches" : C + " channels x 11 patches";
      var N = C * p, nm = Math.round(N * state.mask / 100);
      document.getElementById("corpus-reve-c-out").textContent = C;
      document.getElementById("corpus-reve-m-out").textContent = state.mask + "%" + (state.mask === 55 ? " (REVE)" : "");
      document.getElementById("corpus-reve-tok").textContent = N.toLocaleString("en-US");
      document.getElementById("corpus-reve-vis").textContent = (N - nm).toLocaleString("en-US");
      document.getElementById("corpus-reve-mask").textContent = nm.toLocaleString("en-US");
      var s = SIZES[state.size];
      var encB = root.querySelector('[data-block="enc"]');
      if (encB) {
        encB.querySelector(".corpus-reve-bt").textContent = "Transformer x" + s.layers;
        encB.setAttribute("data-kv", "depth " + s.layers + " | dim " + s.dim + " | " + s.params);
        encB.setAttribute("data-detail", s.layers + " pre-norm blocks (RMSNorm, GEGLU, FlashAttention-2) mix all channels and patches at once. The encoder never sees masked patches.");
        if (encB.classList.contains("on")) { document.getElementById("corpus-reve-detail-kv").textContent = encB.getAttribute("data-kv"); }
      }
      var laneT = root.querySelectorAll(".corpus-reve-lane-t")[1];
      if (laneT) laneT.textContent = "Encoder \u00B7 REVE-" + s.n;
      document.getElementById("corpus-reve-enc").textContent = s.layers + " layers \u00B7 dim " + s.dim + " \u00B7 " + s.params;
      all(".corpus-reve-ticks button", ticks.parentNode).forEach(function (b, i) { b.classList.toggle("on", STOPS[i] === C); });
      all(".corpus-reve-size", sizesEl).forEach(function (b, i) { b.classList.toggle("dim", i !== state.size); });
    }
    cIn.addEventListener("input", function () { state.c = STOPS[+cIn.value]; render(); });
    mIn.addEventListener("input", function () { state.mask = +mIn.value; render(); });
    function stopPlay() { state.playing = false; play.setAttribute("aria-pressed", "false"); play.innerHTML = "&#9654;"; if (state.timer) clearInterval(state.timer); state.timer = null; }
    play.addEventListener("click", function () {
      if (reduce) { state.seed++; render(); return; }
      if (state.playing) { stopPlay(); return; }
      state.playing = true; play.setAttribute("aria-pressed", "true"); play.innerHTML = "&#10073;&#10073;";
      state.timer = setInterval(function () { state.seed++; render(); }, 2800);
    });
    document.addEventListener("visibilitychange", function () { if (document.hidden) stopPlay(); });
    var main = root.querySelector(".corpus-reve-main"), dT = document.getElementById("corpus-reve-detail-t"),
        dB = document.getElementById("corpus-reve-detail-b"), dK = document.getElementById("corpus-reve-detail-kv");
    all(".corpus-reve-block", root).forEach(function (b) {
      function on() {
        all(".corpus-reve-block", root).forEach(function (x) { x.classList.remove("on"); });
        b.classList.add("on"); main.classList.add("has-active");
        dT.textContent = b.querySelector(".corpus-reve-bt").textContent;
        dB.textContent = b.getAttribute("data-detail"); dK.textContent = b.getAttribute("data-kv");
      }
      b.addEventListener("mouseenter", on); b.addEventListener("focus", on); b.addEventListener("click", on);
    });
    main.addEventListener("mouseleave", function () {
      main.classList.remove("has-active");
      all(".corpus-reve-block", root).forEach(function (x) { x.classList.remove("on"); });
      dT.textContent = "One encoder, any cap";
      dB.textContent = "Hover or tap a block: positions, not a fixed channel list, let one model read all 632 channel sets of the corpus.";
      dK.textContent = "";
    });
    render();
  })();
  var nav = document.querySelector(".corpus-subnav");
  if (nav && "IntersectionObserver" in window) {
    var links = all("a[href^='#']", nav), byId = {};
    links.forEach(function (a) { byId[a.getAttribute("href").slice(1)] = a; });
    var spy = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting) return;
        links.forEach(function (a) { a.removeAttribute("aria-current"); });
        var a = byId[en.target.id]; if (a) a.setAttribute("aria-current", "true");
      });
    }, { rootMargin: "-30% 0px -60% 0px" });
    Object.keys(byId).forEach(function (id) { var s = document.getElementById(id); if (s) spy.observe(s); });
  }
})();
