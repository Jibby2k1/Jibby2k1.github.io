/* Interactive demos for the e3nn course. Each widget is a container with data-dm="<kind>";
   this file finds them on load and wires them up. No dependencies. Numbers that come from the course,
   the code or the paper are stated in the fragments next to each widget. */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var uid = 0;
  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) if (attrs[k] !== undefined) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function txt(parent, x, y, s, attrs) {
    var a = attrs || {}; a.x = x; a.y = y;
    var t = el("text", a, parent); t.textContent = s; return t;
  }
  function clear(n) { while (n.firstChild) n.removeChild(n.firstChild); }
  /* one marker per colour class, ids unique per svg */
  function markers(svg, size) {
    var id = "dm" + (++uid), defs = el("defs", {}, svg), out = {};
    ["fv", "fs", "fo", "fa", "fm", "fb", "fg"].forEach(function (c) {
      var m = el("marker", { id: id + c, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: size || 5,
        markerHeight: size || 5, orient: "auto-start-reverse" }, defs);
      el("path", { d: "M0,0L10,5L0,10z", "class": c }, m);
      out[c] = "url(#" + id + c + ")";
    });
    return out;
  }
  function f3(x, d) { return (x < 0 ? "−" : " ") + Math.abs(x).toFixed(d === undefined ? 3 : d); }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1]; }
  function nrm(a) { return Math.sqrt(dot(a, a)); }
  function softmax(row) {
    var mx = Math.max.apply(null, row), ex = row.map(function (s) { return Math.exp(s - mx); });
    var z = ex.reduce(function (a, b) { return a + b; }, 0);
    return ex.map(function (e) { return e / z; });
  }
  /* pointer drag on an svg in viewBox coordinates */
  function svgPoint(svg, evt) {
    var p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY;
    return p.matrixTransform(svg.getScreenCTM().inverse());
  }
  function draggable(svg, node, onMove) {
    node.addEventListener("pointerdown", function (e) {
      e.preventDefault(); node.setPointerCapture(e.pointerId);
      function mv(ev) { onMove(svgPoint(svg, ev)); }
      function up() { node.removeEventListener("pointermove", mv); node.removeEventListener("pointerup", up);
        node.removeEventListener("pointercancel", up); }
      node.addEventListener("pointermove", mv); node.addEventListener("pointerup", up);
      node.addEventListener("pointercancel", up);
    });
  }

  /* ------------------------------------------------------------------------------------------------
     1. Rotation demo: invariants stay put, u = sum a_j x_fj + b_j e_j turns; a fixed vector breaks it.
     Toy coefficients (not a trained model): a_j = 0.6 cos_j / r_j^2, b_j = 0.7 / r_j.            */
  function rotateDemo(root) {
    var svg = root.querySelector("svg.dm-stage"), mk = markers(svg, 4.5);
    var scene = el("g", {}, svg), S = 70, US = 1.1;
    var bias = (root.getAttribute("data-bias") || "0.55,0").split(",").map(Number);
    var P = [{ r: [-1.3, 0.6], a: 25 }, { r: [0.9, 1.15], a: -70 }, { r: [1.15, -0.85], a: 140 }, { r: [-0.55, -1.4], a: 75 }];
    var base = P.map(function (p) { var a = p.a * Math.PI / 180; return { r: p.r, e: [Math.cos(a), Math.sin(a)] }; });
    var rot = root.querySelector("[data-role=rot]"), mir = root.querySelector("[data-role=mir]"),
      naive = root.querySelector("[data-role=naive]"), rotv = root.querySelector("[data-role=rotv]"),
      tab = root.querySelector("[data-role=invtab]"), ro = root.querySelector("[data-role=readout]");
    function T(v, th, m) { var x = m ? -v[0] : v[0], y = v[1], c = Math.cos(th), s = Math.sin(th); return [c * x - s * y, s * x + c * y]; }
    function model(parts) {
      var u = [0, 0], coef = [];
      parts.forEach(function (p) {
        var x = [-p.r[0], -p.r[1]], r = nrm(x), c = dot(x, p.e) / r, al = 0.6 * c / (r * r), be = 0.7 / r;
        u[0] += al * x[0] + be * p.e[0]; u[1] += al * x[1] + be * p.e[1];
        coef.push({ r: r, c: c, al: al, be: be, x: x });
      });
      return { u: u, coef: coef };
    }
    var u0 = model(base).u;
    // fixed lab axes (do not rotate)
    var ax = el("g", {}, svg);
    el("line", { x1: -185, y1: 150, x2: -147, y2: 150, "class": "lm", "marker-end": mk.fm }, ax);
    el("line", { x1: -185, y1: 150, x2: -185, y2: 112, "class": "lm", "marker-end": mk.fm }, ax);
    txt(ax, -142, 154, "lab x", { "font-size": 10, "class": "t-mute" });
    txt(ax, -196, 106, "lab y", { "font-size": 10, "class": "t-mute" });
    txt(ax, 194, -154, "toy coefficients, not a trained model", { "font-size": 10, "text-anchor": "end", "class": "t-mute" });
    function arrow(p0, v, cls, m, w, k) {
      var x1 = p0[0] * S, y1 = -p0[1] * S;
      var l = el("line", { x1: x1, y1: y1, x2: x1 + v[0] * k, y2: y1 - v[1] * k, "class": cls, "marker-end": m }, scene);
      if (w) l.setAttribute("stroke-width", w);
    }
    function render() {
      var th = (+rot.value) * Math.PI / 180, m = mir && mir.checked, nv = naive && naive.checked;
      rotv.textContent = rot.value + "°";
      var parts = base.map(function (p) { return { r: T(p.r, th, m), e: T(p.e, th, m) }; });
      var res = model(parts), u = res.u.slice(), expect = T(u0, th, m);
      if (nv) { u[0] += bias[0]; u[1] += bias[1]; expect = T([u0[0] + bias[0], u0[1] + bias[1]], th, m); }
      clear(scene);
      parts.forEach(function (p) {
        el("line", { x1: p.r[0] * S, y1: -p.r[1] * S, x2: 0, y2: 0, "class": "lv dash", "stroke-opacity": .45, "stroke-width": 1.4 }, scene);
      });
      parts.forEach(function (p, i) {
        el("circle", { cx: p.r[0] * S, cy: -p.r[1] * S, r: 11, "class": "fp" }, scene);
        txt(scene, p.r[0] * S, -p.r[1] * S + 4, String(i + 1), { "text-anchor": "middle", "font-size": 11, "class": "t-mono", style: "fill:var(--dm-bg)" });
        arrow([p.r[0] + p.e[0] * .17, p.r[1] + p.e[1] * .17], p.e, "lv", mk.fv, 2.6, .62 * S);
      });
      el("circle", { cx: 0, cy: 0, r: 5, "class": "fo" }, scene);
      txt(scene, 8, 18, "x_f", { "font-size": 11, "class": "t-o t-mono" });
      el("line", { x1: 0, y1: 0, x2: expect[0] * S * US, y2: -expect[1] * S * US, "class": "lm", "stroke-width": 8, "stroke-opacity": .3 }, scene);
      arrow([0, 0], u, nv ? "lb" : "lo", nv ? mk.fb : mk.fo, 3.4, S * US);
      txt(scene, u[0] * S * US + (u[0] >= 0 ? 6 : -6), -u[1] * S * US - 6, "u",
        { "font-size": 13, "font-weight": 650, "class": nv ? "t-b" : "t-o", "text-anchor": u[0] >= 0 ? "start" : "end" });
      if (tab) tab.innerHTML = res.coef.map(function (c, i) {
        return "<tr><td>" + (i + 1) + "</td><td class='dm-inv'>" + c.r.toFixed(3) + "</td><td class='dm-inv'>" + f3(c.c) +
          "</td><td class='dm-inv'>" + f3(c.al) + "</td><td class='dm-inv'>" + f3(c.be) + "</td></tr>";
      }).join("");
      var lab = root.querySelectorAll("[data-role=lab]");
      if (lab.length) { lab[0].textContent = f3(parts[0].e[0]); lab[1].textContent = f3(res.coef[0].x[0]); lab[2].textContent = f3(u[0]); }
      var err = Math.hypot(u[0] - expect[0], u[1] - expect[1]);
      ro.innerHTML = "|u − g·u<sub>original</sub>| = " + (err < 1e-12 ? "0 (round-off)" : err.toFixed(3)) + " &nbsp; " +
        (err < 1e-9 ? (nv ? "<span class='dm-badge dm-b-no'>rotate or mirror to see it break</span>" : "<span class='dm-badge dm-b-ok'>equivariant</span>")
          : "<span class='dm-badge dm-b-no'>broken: the fixed vector ignores g</span>") +
        "<br><span style='font-size:.78rem;opacity:.8'>grey band = where u must point if the model is equivariant</span>";
    }
    [rot, mir, naive].forEach(function (n) { if (n) { n.addEventListener("input", render); n.addEventListener("change", render); } });
    render();
  }

  /* ------------------------------------------------------------------------------------------------
     2. Superposition: u(x) = sum_j G(x - r_j) s_j with the exact one-sphere Stokes kernel of Lesson 01b,
        evaluated in the plane z = 0 (all vectors in-plane, so the 3D formula gives an in-plane result). */
  function superDemo(root) {
    var svg = root.querySelector("svg.dm-stage"), mk = markers(svg, 4), mkF = markers(svg, 2.6);
    var a = 0.5, S = 46, W = 6.2, H = 4.4;          // sphere radius 0.5 (diameter 1), as in the toy
    var spheres = [{ r: [-1.6, 0.9], s: [0, -1] }, { r: [0.4, 1.3], s: [0.25, -1] }, { r: [1.7, -0.3], s: [0, -1] },
      { r: [-0.6, -1.2], s: [-0.2, -1] }];
    var q = [0.15, -0.05];
    var scr = root.querySelector("[data-role=screen]"), fld = root.querySelector("[data-role=field]"),
      ro = root.querySelector("[data-role=readout]"), tab = root.querySelector("[data-role=tab]");
    var gField = el("g", {}, svg), gMain = el("g", {}, svg), gTop = el("g", {}, svg);
    function G(x, s, L) {
      var r = nrm(x); if (r < a) return null;
      var xh = [x[0] / r, x[1] / r], xs = dot(xh, s);
      var st = 3 * a / (4 * r), dp = a * a * a / (4 * r * r * r);
      var u = [st * (s[0] + xh[0] * xs) + dp * (s[0] - 3 * xh[0] * xs), st * (s[1] + xh[1] * xs) + dp * (s[1] - 3 * xh[1] * xs)];
      if (L) { var f = Math.exp(-(r - a) / L); u[0] *= f; u[1] *= f; }
      return u;
    }
    function P(v) { return [v[0] * S, -v[1] * S]; }
    var colours = ["#3b7dd8", "#c8409f", "#22995f", "#b08000"];
    function render() {
      var L = scr.checked ? 1 : 0;
      clear(gField); clear(gMain);
      if (fld.checked) {
        for (var gx = -W / 2 + .35; gx < W / 2; gx += .5) for (var gy = -H / 2 + .3; gy < H / 2; gy += .5) {
          var u = [0, 0], inside = false;
          spheres.forEach(function (sp) { var g = G([gx - sp.r[0], gy - sp.r[1]], sp.s, L); if (!g) inside = true; else { u[0] += g[0]; u[1] += g[1]; } });
          if (inside) continue;
          var p = P([gx, gy]), m = Math.min(nrm(u), 1.2), k = 18 * m / (nrm(u) || 1);
          el("line", { x1: p[0], y1: p[1], x2: p[0] + u[0] * k, y2: p[1] - u[1] * k, "class": "lm", "stroke-width": 1, "stroke-opacity": .6, "marker-end": mkF.fm }, gField);
        }
      }
      var total = [0, 0], tip = P(q), terms = [], blocked = false;
      spheres.forEach(function (sp, i) {
        var c = P(sp.r);
        el("circle", { cx: c[0], cy: c[1], r: a * S, "class": "fp", "fill-opacity": .9 }, gMain);
        el("line", { x1: c[0], y1: c[1], x2: c[0] + sp.s[0] * 30, y2: c[1] - sp.s[1] * 30, "class": "lv", "stroke-width": 2.2, "marker-end": mk.fv }, gMain);
        txt(gMain, c[0] - a * S - 3, c[1] - a * S + 4, String(i + 1), { "font-size": 11, "class": "t-mono", style: "fill:" + colours[i] + ";font-weight:700" });
        var g = G([q[0] - sp.r[0], q[1] - sp.r[1]], sp.s, L);
        if (!g) { blocked = true; return; }
        terms.push(g); total[0] += g[0]; total[1] += g[1];
      });
      var K = Math.min(230, 80 / Math.max(nrm(total), 1e-9));   // keep the chain inside the stage
      if (!blocked) {
        terms.forEach(function (g, i) {
          var x2 = tip[0] + g[0] * K, y2 = tip[1] - g[1] * K;
          var l = el("line", { x1: tip[0], y1: tip[1], x2: x2, y2: y2, stroke: colours[i], "stroke-width": 2.4, fill: "none", "marker-end": mk.fm }, gMain);
          tip = [x2, y2];
        });
        var q0 = P(q);
        el("line", { x1: q0[0], y1: q0[1], x2: q0[0] + total[0] * K, y2: q0[1] - total[1] * K, "class": "lo", "stroke-width": 3.4, "marker-end": mk.fo }, gMain);
      }
      if (tab) tab.innerHTML = spheres.map(function (sp, i) {
        var g = terms[i], r = nrm([q[0] - sp.r[0], q[1] - sp.r[1]]);
        return "<tr><td><span style='color:" + colours[i] + ";font-weight:700'>" + (i + 1) + "</span></td><td>" + r.toFixed(2) + "</td><td>" +
          (g ? f3(g[0]) + ", " + f3(g[1]) : "inside") + "</td></tr>";
      }).join("") + "<tr><td class='dm-o'>sum</td><td></td><td class='dm-o'>" + (blocked ? "—" : f3(total[0]) + ", " + f3(total[1])) + "</td></tr>";
      ro.innerHTML = blocked ? "the query point is inside a sphere: drag it out" :
        "u(x<sub>f</sub>) = Σ G(x<sub>f</sub> − r<sub>j</sub>) s<sub>j</sub>, |u| = " + nrm(total).toFixed(3) +
        " &nbsp;<span style='opacity:.8'>(" + (L ? "screened, L = 1" : "unscreened Stokes") + "; the chain is drawn at a larger scale than the field arrows)</span>";
      gTop.querySelectorAll("[data-i]").forEach(function (n) {
        var i = +n.getAttribute("data-i"), c = i < 0 ? P(q) : P(spheres[i].r);
        n.setAttribute("cx", c[0]); n.setAttribute("cy", c[1]);
      });
    }
    function clamp(v) { return [Math.max(-W / 2 + .3, Math.min(W / 2 - .3, v[0])), Math.max(-H / 2 + .3, Math.min(H / 2 - .3, v[1]))]; }
    spheres.forEach(function (sp, i) {
      var h = el("circle", { r: a * S, "class": "dm-hit drag", "data-i": i, tabindex: 0, role: "button", "aria-label": "sphere " + (i + 1) + ": drag to move" }, gTop);
      draggable(svg, h, function (p) { sp.r = clamp([p.x / S, -p.y / S]); render(); });
    });
    var qh = el("circle", { r: 6, "class": "fo drag", "fill-opacity": .75, stroke: "var(--dm-bg)", "stroke-width": 1.5, "data-i": -1, tabindex: 0, role: "button", "aria-label": "query point: drag to move" }, gTop);
    draggable(svg, qh, function (p) { q = clamp([p.x / S, -p.y / S]); render(); });
    // keyboard: arrow keys move the focused handle
    gTop.addEventListener("keydown", function (e) {
      var i = e.target.getAttribute && e.target.getAttribute("data-i"); if (i === null) return;
      var d = { ArrowLeft: [-.1, 0], ArrowRight: [.1, 0], ArrowUp: [0, .1], ArrowDown: [0, -.1] }[e.key]; if (!d) return;
      e.preventDefault(); i = +i;
      if (i < 0) q = clamp([q[0] + d[0], q[1] + d[1]]); else spheres[i].r = clamp([spheres[i].r[0] + d[0], spheres[i].r[1] + d[1]]);
      render();
    });
    [scr, fld].forEach(function (n) { n.addEventListener("change", render); });
    render();
  }

  /* ------------------------------------------------------------------------------------------------
     3. Damped Picard: error along the two extreme modes of I + A, e_k = (1 - alpha mu)^k e_0.
        mu_min = 0.528, mu_max = 2.361 are the spectrum ends printed by Lesson 03a for its snapshot.   */
  function dampDemo(root) {
    var MU = [+root.getAttribute("data-mu-min"), +root.getAttribute("data-mu-max")];
    var sl = root.querySelector("[data-role=alpha]"), av = root.querySelector("[data-role=alphav]"),
      line = root.querySelector("svg[data-role=line]"), plot = root.querySelector("svg[data-role=plot]"),
      ro = root.querySelector("[data-role=readout]"), mkL = markers(line, 4);
    var amax = 2 / MU[1], abest = 2 / (MU[0] + MU[1]);
    function render() {
      var al = +sl.value; av.textContent = al.toFixed(3);
      var fac = MU.map(function (m) { return 1 - al * m; }), c = Math.max(Math.abs(fac[0]), Math.abs(fac[1]));
      // number line of the factors
      clear(line);
      var X = function (v) { return 190 + v * 100; };
      el("rect", { x: X(-1), y: 26, width: 200, height: 22, rx: 4, "class": "fbg" }, line);
      el("rect", { x: X(-1), y: 26, width: 200, height: 22, rx: 4, fill: "none", "class": "lg", "stroke-width": 1.2 }, line);
      [-1.5, -1, -0.5, 0, 0.5, 1].forEach(function (t) {
        el("line", { x1: X(t), y1: 48, x2: X(t), y2: 54, "class": "lm" }, line);
        txt(line, X(t), 66, (t < 0 ? "−" : "") + Math.abs(t), { "font-size": 10, "text-anchor": "middle", "class": "t-mute t-mono" });
      });
      txt(line, X(0), 20, "converges if every factor lies in (−1, 1)", { "font-size": 10.5, "text-anchor": "middle", "class": "t-g" });
      fac.forEach(function (f, i) {
        var x = Math.max(X(-1.8), Math.min(X(1.05), X(f))), bad = Math.abs(f) >= 1;
        el("circle", { cx: x, cy: 37, r: 6, "class": bad ? "fb" : (i ? "fv" : "fs") }, line);
        txt(line, Math.max(70, Math.min(262, x)), 90 + i * 13, (i ? "1 − αμ_max" : "1 − αμ_min") + " = " + f3(f, 3).trim(),
          { "font-size": 10.5, "text-anchor": "middle", "class": "t-mono " + (bad ? "t-b" : (i ? "t-v" : "t-s")) });
      });
      // log error vs k
      clear(plot);
      var K = 40, x0 = 44, y0 = 12, w = 300, h = 150, lo = -12, hi = 4;
      var PX = function (k) { return x0 + k / K * w; }, PY = function (l) { return y0 + (hi - Math.max(lo, Math.min(hi, l))) / (hi - lo) * h; };
      for (var t = lo; t <= hi; t += 4) {
        el("line", { x1: x0, y1: PY(t), x2: x0 + w, y2: PY(t), "class": "gridl" }, plot);
        txt(plot, x0 - 6, PY(t) + 3, "1e" + t, { "font-size": 9.5, "text-anchor": "end", "class": "t-mute t-mono" });
      }
      el("line", { x1: x0, y1: PY(-10), x2: x0 + w, y2: PY(-10), "class": "lg dash", "stroke-width": 1 }, plot);
      txt(plot, x0 + w, PY(-10) - 4, "tol 1e−10", { "font-size": 9.5, "text-anchor": "end", "class": "t-g" });
      [0, 10, 20, 30, 40].forEach(function (k) { txt(plot, PX(k), y0 + h + 14, String(k), { "font-size": 9.5, "text-anchor": "middle", "class": "t-mute t-mono" }); });
      txt(plot, x0 + w / 2, y0 + h + 28, "update k", { "font-size": 10, "text-anchor": "middle", "class": "t-mute" });
      ["fs", "fv"].forEach(function (cls, i) {
        var d = "", lf = Math.log10(Math.abs(fac[i]) || 1e-300);
        for (var k = 0; k <= K; k++) d += (k ? "L" : "M") + PX(k).toFixed(1) + "," + PY(k * lf).toFixed(1);
        el("path", { d: d, "class": i ? "lv" : "ls", "stroke-width": 2 }, plot);
      });
      txt(plot, x0 + 4, y0 + 10, "|error| along each mode, log scale", { "font-size": 10, "class": "t-mute" });
      var n = c < 1 ? Math.ceil(-10 / Math.log10(c)) : Infinity;
      ro.innerHTML = "contraction factor c(α) = max |1 − αμ| = " + c.toFixed(4) + " &nbsp; " +
        (c < 1 ? "<span class='dm-badge dm-b-ok'>converges</span> ~" + n + " updates to shrink the error 1e10×"
          : "<span class='dm-badge dm-b-no'>diverges</span> the μ_max mode grows by " + c.toFixed(3) + "× per update") +
        "<br><span style='opacity:.8'>α_max = 2/μ_max = " + amax.toFixed(3) + ", fastest α = 2/(μ_min+μ_max) = " + abest.toFixed(3) + "</span>";
    }
    root.querySelectorAll("[data-alpha]").forEach(function (b) {
      b.addEventListener("click", function () { sl.value = b.getAttribute("data-alpha") === "best" ? abest.toFixed(3) : b.getAttribute("data-alpha"); render(); });
    });
    sl.addEventListener("input", render);
    render();
  }

  /* ------------------------------------------------------------------------------------------------
     4. Q/K/V with d = 2 (the worked case of Lesson 05b): drag the query direction; scores, softmax, output. */
  function qkvDemo(root) {
    var svg = root.querySelector("svg.dm-stage"), mk = markers(svg, 4.5), bars = root.querySelector("[data-role=bars]"),
      ro = root.querySelector("[data-role=readout]"), ang = root.querySelector("[data-role=angle]"),
      len = root.querySelector("[data-role=len]"), angv = root.querySelector("[data-role=anglev]"), lenv = root.querySelector("[data-role=lenv]");
    // five keys (2D) and scalar values; illustrative numbers
    var Kk = [[1.2, 0.3], [0.2, 1.1], [-1.0, 0.6], [-0.4, -1.2], [0.9, -0.9]], V = [2.0, -1.0, 0.5, 1.5, -0.5];
    var S = 62, g = el("g", {}, svg);
    function render() {
      var th = (+ang.value) * Math.PI / 180, L = +len.value;
      angv.textContent = ang.value + "°"; lenv.textContent = L.toFixed(1);
      var Q = [L * Math.cos(th), L * Math.sin(th)];
      var s = Kk.map(function (k) { return dot(Q, k) / Math.SQRT2; }), w = softmax(s);
      var out = w.reduce(function (acc, wi, i) { return acc + wi * V[i]; }, 0);
      clear(g);
      el("circle", { cx: 0, cy: 0, r: S * 1.0, "class": "gridl" }, g);
      el("circle", { cx: 0, cy: 0, r: S * 2.0, "class": "gridl" }, g);
      Kk.forEach(function (k, i) {
        var op = .25 + .75 * w[i] / Math.max.apply(null, w);
        el("line", { x1: 0, y1: 0, x2: k[0] * S, y2: -k[1] * S, "class": "ls", "stroke-width": 1.5 + 5 * w[i], "stroke-opacity": op, "marker-end": mk.fs }, g);
        txt(g, k[0] * S * 1.18, -k[1] * S * 1.18 + 4, "K" + (i + 1), { "font-size": 11, "text-anchor": "middle", "class": "t-s t-mono" });
      });
      el("line", { x1: 0, y1: 0, x2: Q[0] * S, y2: -Q[1] * S, "class": "la", "stroke-width": 3, "marker-end": mk.fa }, g);
      txt(g, Q[0] * S * 1.12 + 4, -Q[1] * S * 1.12, "Q_j", { "font-size": 12, "class": "t-a t-mono t-bold" });
      bars.innerHTML = "<span style='color:var(--dm-muted)'>key (value)</span><span style='color:var(--dm-muted)'>weight w<sub>jk</sub></span><span style='color:var(--dm-muted)'>w ← score s<sub>jk</sub></span>" +
        w.map(function (wi, i) {
          return "<span>K" + (i + 1) + " (V=" + V[i] + ")</span><span><span class='dm-bar' style='display:block;width:" + (wi * 100).toFixed(1) + "%'></span></span><span>" +
            wi.toFixed(2) + " ← " + f3(s[i], 2).trim() + "</span>";
        }).join("");
      ro.innerHTML = "out<sub>j</sub> = Σ<sub>k</sub> w<sub>jk</sub> V<sub>k</sub> = " + w.map(function (wi, i) { return wi.toFixed(2) + "·" + V[i]; }).join(" + ") +
        " = <b>" + out.toFixed(3) + "</b><br><span style='opacity:.8'>a longer Q sharpens the softmax (it acts as an inverse temperature); the weights always sum to 1</span>";
    }
    [ang, len].forEach(function (n) { n.addEventListener("input", render); });
    render();
  }

  /* ------------------------------------------------------------------------------------------------
     5. Permutation: relabel tokens; attention rows and columns move together; the summed output is unchanged.
        With a positional encoding added by slot index, relabelling changes the answer.                 */
  function permDemo(root) {
    var gA = root.querySelector("svg[data-role=attn]"), ro = root.querySelector("[data-role=readout]"),
      pe = root.querySelector("[data-role=pe]"), order = [0, 1, 2, 3, 4], N = 5;
    var X = [[1.0, 0.2], [0.3, 1.2], [-0.8, 0.5], [-0.2, -1.0], [0.9, -0.7]];         // token features (illustrative)
    var WQ = [[0.9, -0.4], [0.5, 1.1]], WK = [[1.0, 0.3], [-0.6, 0.8]], WV = [[0.7, 0.2], [-0.3, 0.9]];
    var PE = [[0.0, 0.9], [0.8, 0.0], [0.0, -0.9], [-0.8, 0.0], [0.5, 0.5]];          // added by slot, not by particle
    var cols = ["#2f6fd0", "#c0399a", "#1f8a5b", "#d9680f", "#7350d0"];
    function mv(W, x) { return [W[0][0] * x[0] + W[0][1] * x[1], W[1][0] * x[0] + W[1][1] * x[1]]; }
    function forward(ord, usePE) {
      var Xs = ord.map(function (p, slot) { var x = X[p]; return usePE ? [x[0] + PE[slot][0], x[1] + PE[slot][1]] : x; });
      var Q = Xs.map(function (x) { return mv(WQ, x); }), K = Xs.map(function (x) { return mv(WK, x); }), V = Xs.map(function (x) { return mv(WV, x); });
      var A = Q.map(function (q) { return softmax(K.map(function (k) { return dot(q, k) / Math.SQRT2; })); });
      var O = A.map(function (row) { return row.reduce(function (acc, w, k) { return [acc[0] + w * V[k][0], acc[1] + w * V[k][1]]; }, [0, 0]); });
      var sum = O.reduce(function (a, o) { return [a[0] + o[0], a[1] + o[1]]; }, [0, 0]);
      return { A: A, O: O, sum: sum };
    }
    var ref = null;
    function render() {
      var usePE = pe.checked, r = forward(order, usePE), r0 = forward([0, 1, 2, 3, 4], usePE);
      clear(gA);
      var c = 30, o = 34;
      for (var i = 0; i < N; i++) {
        txt(gA, o + i * c + c / 2, 26, "#" + (order[i] + 1), { "font-size": 10, "text-anchor": "middle", "class": "t-mono", style: "fill:" + cols[order[i]] + ";font-weight:700" });
        txt(gA, 16, o + i * c + c / 2 + 4, "#" + (order[i] + 1), { "font-size": 10, "text-anchor": "middle", "class": "t-mono", style: "fill:" + cols[order[i]] + ";font-weight:700" });
        txt(gA, o + i * c + c / 2, 12, "slot " + (i + 1), { "font-size": 8, "text-anchor": "middle", "class": "t-mute" });
      }
      for (var j = 0; j < N; j++) for (var k = 0; k < N; k++) {
        var w = r.A[j][k];
        el("rect", { x: o + k * c + 1, y: o + j * c + 1, width: c - 2, height: c - 2, rx: 3, "class": "fbg" }, gA);
        el("rect", { x: o + k * c + 1, y: o + j * c + 1, width: c - 2, height: c - 2, rx: 3, "class": "fa", "fill-opacity": (0.08 + 0.85 * w).toFixed(2) }, gA);
        txt(gA, o + k * c + c / 2, o + j * c + c / 2 + 3.5, w.toFixed(2).replace(/^0/, ""), { "font-size": 9, "text-anchor": "middle", "class": "t-mono" });
      }
      // per-particle output compared with the unshuffled run
      var maxDiff = 0;
      var rows = order.map(function (p, slot) {
        var o1 = r.O[slot], o0 = r0.O[p], d = Math.hypot(o1[0] - o0[0], o1[1] - o0[1]); maxDiff = Math.max(maxDiff, d);
        return "<span style='color:" + cols[p] + ";font-weight:700'>#" + (p + 1) + "</span> (" + f3(o1[0], 3).trim() + ", " + f3(o1[1], 3).trim() + ")";
      });
      var dS = Math.hypot(r.sum[0] - r0.sum[0], r.sum[1] - r0.sum[1]);
      ro.innerHTML = "order: " + order.map(function (p) { return "#" + (p + 1); }).join(" ") + "<br>output per particle: " + rows.join(" &nbsp;") +
        "<br>largest change of any particle's output vs. the original order: " + (maxDiff < 1e-12 ? "0" : maxDiff.toFixed(3)) +
        " &nbsp;|&nbsp; change of Σ outputs: " + (dS < 1e-12 ? "0" : dS.toFixed(3)) + " &nbsp;" +
        (maxDiff < 1e-12 ? "<span class='dm-badge dm-b-ok'>" + (usePE ? "original order" : "equivariant: same outputs, new rows") + "</span>"
          : "<span class='dm-badge dm-b-no'>the slot index leaked into the answer</span>");
    }
    root.querySelector("[data-role=shuffle]").addEventListener("click", function () {
      for (var i = N - 1; i > 0; i--) { var j = Math.floor(Math.random() * (i + 1)), t = order[i]; order[i] = order[j]; order[j] = t; }
      render();
    });
    root.querySelector("[data-role=reset]").addEventListener("click", function () { order = [0, 1, 2, 3, 4]; render(); });
    pe.addEventListener("change", render);
    render();
  }

  /* ------------------------------------------------------------------------------------------------
     6. M x M tables of one head (illustrative numbers, M = 5): Q.K/sqrt(d), + pair bias, row softmax. */
  function tablesDemo(root) {
    var QK = [[0.6, 0.2, -0.3, 0.1, -0.5], [0.1, 0.7, 0.4, -0.2, 0.0], [-0.4, 0.3, 0.5, 0.2, -0.1], [0.2, -0.1, 0.3, 0.6, 0.4], [-0.3, 0.0, -0.2, 0.5, 0.8]];
    var BI = [[0.9, -0.4, 0.3, -1.2, 0.7], [-0.8, 1.3, 0.6, -0.1, -1.0], [0.2, 1.1, 0.6, -0.9, 0.4], [-1.5, -0.3, -0.5, 1.1, 0.5], [0.8, -1.2, 0.0, 0.9, 1.4]];
    var M = 5, sel = 0, useB = root.querySelector("[data-role=usebias]");
    var g = root.querySelectorAll("svg[data-role=grid]"), ro = root.querySelector("[data-role=readout]"), rb = root.querySelector("[data-role=rows]");
    function weights() { return QK.map(function (row, j) { return softmax(row.map(function (s, k) { return s + (useB.checked ? BI[j][k] : 0); })); }); }
    function grid(svg, mat, mode, dim) {
      clear(svg); var c = 34, o = 22;
      for (var k = 0; k < M; k++) {
        txt(svg, o + k * c + c / 2, 14, "k" + (k + 1), { "text-anchor": "middle", "font-size": 10, "class": "t-mute t-mono" });
        txt(svg, 10, o + k * c + c / 2 + 4, "j" + (k + 1), { "text-anchor": "middle", "font-size": 10, "class": "t-mute t-mono" });
      }
      for (var j = 0; j < M; j++) for (k = 0; k < M; k++) {
        var v = mat[j][k], op, cls;
        if (mode === "w") { op = Math.min(1, v * 1.6); cls = "fa"; } else { op = Math.min(1, Math.abs(v) / 1.5); cls = v >= 0 ? "fg" : "fb"; }
        el("rect", { x: o + k * c + 1, y: o + j * c + 1, width: c - 2, height: c - 2, rx: 3, "class": "fbg" }, svg);
        el("rect", { x: o + k * c + 1, y: o + j * c + 1, width: c - 2, height: c - 2, rx: 3, "class": cls, "fill-opacity": dim ? .06 : (0.12 + 0.5 * op).toFixed(2) }, svg);
        txt(svg, o + k * c + c / 2, o + j * c + c / 2 + 4, mode === "w" ? v.toFixed(2) : (v >= 0 ? "" : "−") + Math.abs(v).toFixed(1),
          { "text-anchor": "middle", "font-size": 10, "class": "t-mono", opacity: dim ? .35 : 1 });
      }
      el("rect", { x: o - 1, y: o + sel * c, width: M * c + 2, height: c, rx: 4, "class": "la", "stroke-width": 2.2, style: "fill:none" }, svg);
    }
    function draw() {
      var W = weights(); grid(g[0], QK, "s"); grid(g[1], BI, "s", !useB.checked); grid(g[2], W, "w");
      var row = W[sel], best = row.indexOf(Math.max.apply(null, row));
      ro.innerHTML = "out<sub>j" + (sel + 1) + "</sub> = " + row.map(function (w, k) { return w.toFixed(2) + "·V<sub>" + (k + 1) + "</sub>"; }).join(" + ") +
        "<br><span style='opacity:.8'>token j" + (sel + 1) + " listens most to k" + (best + 1) + (useB.checked ? ". The bias map (middle) reshapes who it listens to, using geometry only."
          : ". Without the bias (B0) only the token scores decide.") + "</span>";
    }
    for (var i = 0; i < M; i++) (function (i) {
      var b = document.createElement("button"); b.className = "dm-btn"; b.type = "button"; b.textContent = "j" + (i + 1);
      b.setAttribute("aria-pressed", i === 0 ? "true" : "false");
      b.addEventListener("click", function () { sel = i; rb.querySelectorAll("button").forEach(function (x, ix) { x.setAttribute("aria-pressed", ix === i ? "true" : "false"); }); draw(); });
      rb.appendChild(b);
    })(i);
    useB.addEventListener("change", draw);
    draw();
  }

  /* ------------------------------------------------------------------------------------------------
     7. Toggle between alternative SVG layers (pre-norm / post-norm block).                            */
  function toggleDemo(root) {
    var btns = root.querySelectorAll("[data-show]"), cap = root.querySelectorAll("[data-cap]");
    function show(name) {
      root.querySelectorAll("[data-layer]").forEach(function (n) { n.style.display = n.getAttribute("data-layer") === name ? "" : "none"; });
      btns.forEach(function (b) { b.setAttribute("aria-pressed", b.getAttribute("data-show") === name ? "true" : "false"); });
      cap.forEach(function (n) { n.style.display = n.getAttribute("data-cap") === name ? "" : "none"; });
    }
    btns.forEach(function (b) { b.addEventListener("click", function () { show(b.getAttribute("data-show")); }); });
    show(btns[0].getAttribute("data-show"));
  }

  var KINDS = { rotate: rotateDemo, superposition: superDemo, damping: dampDemo, qkv: qkvDemo, permutation: permDemo,
    tables: tablesDemo, toggle: toggleDemo, tokens: tokensDemo };
  /* wide diagrams scroll sideways on phones: say so when they overflow */

  /* ------------------------------------------------------------------------------------------------
     C2 tokens demo (Lesson 05h): which particles become tokens for one query point.
     Toy 2D slice in units of the particle diameter d. Mean spacing s = (pi / (6 phi))^(1/3) d (3D spacing
     for volume fraction phi). Modes: M nearest (A0, B), a fixed radius, and C2's density-adaptive radius
     r_c = r0 * lambda, lambda = clip(s / s_ref, 1, 2.5), s_ref = spacing at phi = 26.2 %. Token weight =
     the p = 6 polynomial envelope (DimeNet / NequIP form) used by C2. Toy sizes: M = 24, r0 = 3 d.      */
  function tokensDemo(root) {
    var svg = root.querySelector("svg.dm-stage"), ro = root.querySelector("[data-role=readout]");
    var W = 24, H = 16, S = 14, M = 24, R0 = 3, P6 = 6;
    var PHI = [0.0168, 0.0565, 0.1341, 0.2622];
    var sp = function (phi) { return Math.pow(Math.PI / (6 * phi), 1 / 3); };
    var SREF = sp(PHI[3]);
    var fi = 3, mode = "adaptive", q = [0.6, -0.4], lastHtml = "";
    var gBg = el("g", {}, svg), gMain = el("g", {}, svg), gTop = el("g", {}, svg);
    var cache = {};
    function lcg(seed) { var x = seed >>> 0; return function () { x = (1664525 * x + 1013904223) >>> 0; return x / 4294967296; }; }
    function points(k) {
      if (cache[k]) return cache[k];
      var s = sp(PHI[k]), n = Math.round(W * H / (s * s)), rnd = lcg(7027 + k), pts = [], tries = 0;
      while (pts.length < n && tries < 400000) {
        tries++;
        var c = [(rnd() - .5) * W, (rnd() - .5) * H], ok = true;
        for (var i = 0; i < pts.length && ok; i++) { var dx = pts[i][0] - c[0], dy = pts[i][1] - c[1]; if (dx * dx + dy * dy < 1.0) ok = false; }
        if (ok) pts.push(c);
      }
      return (cache[k] = pts);
    }
    function env(r, rc) {
      if (r >= rc) return 0;
      var u = r / rc, p = P6;
      return 1 - (p + 1) * (p + 2) / 2 * Math.pow(u, p) + p * (p + 2) * Math.pow(u, p + 1) - p * (p + 1) / 2 * Math.pow(u, p + 2);
    }
    function P(v) { return [v[0] * S, -v[1] * S]; }
    function render() {
      clear(gBg); clear(gMain);
      var pts = points(fi), s = sp(PHI[fi]), lam = Math.min(Math.max(s / SREF, 1), 2.5);
      var d = pts.map(function (c, i) { return { i: i, r: Math.hypot(c[0] - q[0], c[1] - q[1]) }; });
      d.sort(function (a, b) { return a.r - b.r; });
      var w = new Array(pts.length).fill(0), rc = null, rmax = 0, ntok = 0;
      if (mode === "nearest") {
        d.slice(0, M).forEach(function (o) { w[o.i] = 1; rmax = Math.max(rmax, o.r); }); ntok = Math.min(M, pts.length);
      } else {
        rc = mode === "fixed" ? R0 : R0 * lam;
        d.forEach(function (o) { var e = env(o.r, rc); if (e > 0) { w[o.i] = e; ntok++; rmax = Math.max(rmax, o.r); } });
      }
      var qq = P(q);
      if (rc !== null) {
        el("circle", { cx: qq[0], cy: qq[1], r: rc * S, "class": "lo", style: "stroke-width:1.6;stroke-dasharray:5 4" }, gBg);
        el("circle", { cx: qq[0], cy: qq[1], r: rc * S, "class": "fo", "fill-opacity": .06, stroke: "none" }, gBg);
      } else if (rmax > 0) {
        el("circle", { cx: qq[0], cy: qq[1], r: rmax * S, "class": "lm", style: "stroke-width:1.2;stroke-dasharray:2 4" }, gBg);
      }
      pts.forEach(function (c, i) {
        var p = P(c);
        if (w[i] > 0) el("line", { x1: qq[0], y1: qq[1], x2: p[0], y2: p[1], "class": "lo", style: "stroke-width:1.1;stroke-opacity:" + (0.15 + 0.6 * w[i]).toFixed(3) }, gMain);
        el("circle", { cx: p[0], cy: p[1], r: 0.5 * S, "class": w[i] > 0 ? "fs" : "fm", "fill-opacity": w[i] > 0 ? (0.35 + 0.65 * w[i]).toFixed(3) : 0.18 }, gMain);
      });
      var label = { nearest: "M = " + M + " nearest (as A0 and B, with a toy M)", fixed: "fixed radius r = " + R0 + " d", adaptive: "adaptive radius r_c = " + R0 + " d × λ, λ = " + lam.toFixed(2) }[mode];
      var html = "φ = " + (100 * PHI[fi]).toFixed(2) + " % · mean spacing " + s.toFixed(2) + " d · " + label +
        "<br><b>" + ntok + " tokens</b>, farthest token at " + rmax.toFixed(1) + " d" +
        (mode === "nearest" ? " (the count is fixed, so the reach changes with density, and the edge is a hard cut)" :
         mode === "fixed" ? " (the reach is fixed, so the count collapses in dilute suspensions)" :
         " (reach scales with the spacing, so the count stays roughly constant; weights fade smoothly to 0 at r_c)");
      if (html !== lastHtml) { ro.innerHTML = html; lastHtml = html; }
      qh.setAttribute("cx", qq[0]); qh.setAttribute("cy", qq[1]);
      root.querySelectorAll("[data-phi]").forEach(function (b) { b.setAttribute("aria-pressed", +b.getAttribute("data-phi") === fi ? "true" : "false"); });
      root.querySelectorAll("[data-mode]").forEach(function (b) { b.setAttribute("aria-pressed", b.getAttribute("data-mode") === mode ? "true" : "false"); });
    }
    function clamp(v) { return [Math.max(-4, Math.min(4, v[0])), Math.max(-1.5, Math.min(1.5, v[1]))]; }   // away from the edges: no periodic images
    var qh = el("circle", { r: 6, "class": "fo drag", "fill-opacity": .85, stroke: "var(--dm-bg)", "stroke-width": 1.5, tabindex: 0, role: "button", "aria-label": "query point: drag or use the arrow keys" }, gTop);
    draggable(svg, qh, function (p) { q = clamp([p.x / S, -p.y / S]); render(); });
    qh.addEventListener("keydown", function (e) {
      var dd = { ArrowLeft: [-.25, 0], ArrowRight: [.25, 0], ArrowUp: [0, .25], ArrowDown: [0, -.25] }[e.key]; if (!dd) return;
      e.preventDefault(); q = clamp([q[0] + dd[0], q[1] + dd[1]]); render();
    });
    root.querySelectorAll("[data-phi]").forEach(function (b) { b.addEventListener("click", function () { fi = +b.getAttribute("data-phi"); render(); }); });
    root.querySelectorAll("[data-mode]").forEach(function (b) { b.addEventListener("click", function () { mode = b.getAttribute("data-mode"); render(); }); });
    render();
  }

  function swipeHints() {
    document.querySelectorAll(".dm-scroll").forEach(function (sc) {
      var hint = sc.previousElementSibling && sc.previousElementSibling.classList.contains("dm-swipe") ? sc.previousElementSibling : null;
      var over = sc.scrollWidth > sc.clientWidth + 4;
      if (over && !hint) {
        hint = document.createElement("div"); hint.className = "dm-swipe"; hint.textContent = "\u2190 swipe sideways to see the whole diagram \u2192";
        sc.parentNode.insertBefore(hint, sc);
      } else if (!over && hint) hint.remove();
    });
  }
  function init() {
    swipeHints(); window.addEventListener("resize", swipeHints);
    document.querySelectorAll("[data-dm]").forEach(function (root) {
      var f = KINDS[root.getAttribute("data-dm")];
      if (f && !root.__dm) { root.__dm = true; try { f(root); } catch (e) { console.error("demo " + root.getAttribute("data-dm"), e); } }
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
