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
      function done() { btn.textContent = "Link copied \u2713"; setTimeout(function () { btn.textContent = "Copy link"; }, 1600); }
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(location.href).then(done, done);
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
    var m = el.textContent.match(/^([\d,]+(?:\.\d+)?)(.*)$/);
    if (!m || reduce) return;
    var target = parseFloat(m[1].replace(/,/g, "")), suffix = m[2], dec = (m[1].split(".")[1] || "").length, t0 = null;
    function frame(t) {
      if (!t0) t0 = t;
      var p = Math.min((t - t0) / 900, 1), v = target * (1 - Math.pow(1 - p, 3));
      el.textContent = v.toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec }) + suffix;
      if (p < 1) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }
  if ("IntersectionObserver" in window && !reduce) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting) return;
        en.target.classList.add("in");
        all(".corpus-tk-big", en.target).forEach(countUp);
        io.unobserve(en.target);
      });
    }, { threshold: 0.18 });
    revealEls.forEach(function (el) { io.observe(el); });
    all(".corpus-figure").forEach(function (f) { io.observe(f); });
  } else {
    revealEls.forEach(function (el) { el.classList.add("in"); });
    all(".corpus-figure").forEach(function (f) { f.classList.add("in"); });
  }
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
