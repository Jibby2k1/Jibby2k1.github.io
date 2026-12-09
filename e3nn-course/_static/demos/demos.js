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


  /* ------------------------------------------------------------------------------------------------
     C2 step-through (Lesson 05h): highlight one block of the architecture, show its maths (static,
     MathJax-typeset sections in the fragment) and a physical picture of that step. Toy 2D slice in
     world units of pixels with particle diameter D = 14, drawn at lambda = 1.3 (context 3 d lambda,
     tokens 4 d lambda, probe 2.5 d lambda). Besides the fixed particles j, k, the slice is filled with a
     seeded random packing whose nearest-neighbour spacing (about 2 d) matches a slice of a suspension
     at that lambda. Steps 7, 8 and 10 zoom in (positions magnified; text and line widths are not). The
     context vectors in step 5, the arrows in steps 8-9 and the shadow wedge in step 10 are schematic. */
  function c2stepsDemo(root) {
    var svg = root.querySelector("svg[data-role=scene]"), mk = markers(svg, 4.5);
    var scene = el("g", {}, svg), read = root.querySelector("[data-role=readout]"), live = root.querySelector("[data-role=live]");
    var steps = [].slice.call(root.querySelectorAll(".dm-step"));
    var tabs = [].slice.call(root.querySelectorAll("[data-go]"));
    var blocks = [].slice.call(root.querySelectorAll(".dm-steps-diag [data-b]"));
    var D = 14, R = D / 2, LAM = 1.3, RCTX = 3 * D * LAM, RDEC = 4 * D * LAM, RSH = 2.5 * D * LAM;
    var J = 0, K = 1, X0 = [30, -13], X = X0.slice();
    var P = [[-20, 6], [5, 2]];
    (function pack() {                    /* seeded packing, kept clear of x and of the line of sight j -> x */
      var seed = 12345, tries = 0;
      function rnd() { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; }
      function segDist(p, a, b) {
        var ab = [b[0] - a[0], b[1] - a[1]], t = Math.max(0, Math.min(1, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / (ab[0] * ab[0] + ab[1] * ab[1])));
        return Math.hypot(p[0] - a[0] - t * ab[0], p[1] - a[1] - t * ab[1]);
      }
      while (P.length < 46 && tries++ < 6000) {
        var c = [-152 + 304 * rnd(), -97 + 194 * rnd()], ok = true;
        for (var i = 0; i < P.length && ok; i++) if (Math.hypot(c[0] - P[i][0], c[1] - P[i][1]) < 22) ok = false;
        if (ok && Math.hypot(c[0] - X0[0], c[1] - X0[1]) < 16) ok = false;
        if (ok && segDist(c, P[J], X0) < 15) ok = false;
        if (ok) P.push(c);
      }
    })();
    var E = P.map(function (p, i) { var a = Math.PI / 2 + 0.45 * Math.sin(1.7 * i + 0.3); return [Math.cos(a), Math.sin(a)]; });
    var cur = 0, n = steps.length, C = [0, 0], Z = 1;
    function env(u) { if (u >= 1) return 0; var u6 = Math.pow(u, 6); return 1 - 28 * u6 + 48 * u6 * u - 21 * u6 * u * u; }
    function sub(a, b) { return [a[0] - b[0], a[1] - b[1]]; }
    function add(a, b) { return [a[0] + b[0], a[1] + b[1]]; }
    function mul(a, s) { return [a[0] * s, a[1] * s]; }
    function unit(a) { var l = nrm(a) || 1; return [a[0] / l, a[1] / l]; }
    function dist(a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1]); }
    function M(p) { return [(p[0] - C[0]) * Z, (p[1] - C[1]) * Z]; }
    function arrowS(s, v, cls, w) {
      return el("line", { x1: s[0], y1: s[1], x2: s[0] + v[0], y2: s[1] + v[1], "class": cls, style: "stroke-width:" + (w || 2),
        "marker-end": mk[cls.replace("l", "f")] }, scene);
    }
    function line(p, q, cls, w, op) { var a = M(p), b = M(q); return el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], "class": cls, style: "stroke-width:" + (w || 1.5), opacity: op === undefined ? 1 : op }, scene); }
    function circle(c, r, cls, extra) { var s = M(c), a = { cx: s[0], cy: s[1], r: r * Z, "class": cls }; for (var k in extra || {}) a[k] = extra[k]; return el("circle", a, scene); }
    function label(p, s, cls, dx, dy, fs) { var m = M(p); return txt(scene, m[0] + (dx || 0), m[1] + (dy || 0), s, { "font-size": fs || 9, "class": cls || "t-mono" }); }
    function particles(opts) {
      opts = opts || {};
      P.forEach(function (p, i) {
        var op = opts.op ? opts.op(i) : 1;
        circle(p, R, "fp", { opacity: op });
        if (opts.slip !== false) arrowS(add(M(p), mul(E[i], R * Z)), mul(E[i], 10), "lv", 1.4).setAttribute("opacity", op);
      });
    }
    /* the query point is one persistent element on its own layer: a drag survives the redraws */
    var qg = el("g", { "class": "drag dm-q", tabindex: 0, role: "button", "aria-label": "query point x: drag it, or use the arrow keys" }, svg);
    el("circle", { r: 13, "class": "dm-hit" }, qg);
    el("circle", { r: 4.5, fill: "none", "class": "lo", style: "stroke-width:2.2" }, qg);
    var qlab = txt(qg, 7, -7, "x", { "font-size": 10, "class": "t-o t-bold" });
    function tryMove(w) {
      var s = M(w); if (Math.abs(s[0]) > 152 || Math.abs(s[1]) > 98) return;
      for (var i = 0; i < P.length; i++) if (dist(w, P[i]) < R + 2) return;
      X = w; draw();
    }
    draggable(svg, qg, function (pt) { tryMove([pt.x / Z + C[0], pt.y / Z + C[1]]); });
    qg.addEventListener("keydown", function (e) {
      var d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (!d || e.altKey || e.ctrlKey || e.metaKey) return;
      e.preventDefault(); e.stopPropagation(); tryMove(add(X, mul(d, 4 / Z)));
    });
    var qShown = false;
    function query(lab) { qShown = true; qlab.style.display = lab === false ? "none" : ""; }
    function placeQuery() {
      var s = M(X); qg.setAttribute("transform", "translate(" + s[0] + "," + s[1] + ")");
      qg.style.display = qShown ? "" : "none"; qg.setAttribute("tabindex", qShown ? 0 : -1);
    }
    function geom() {
      var a = sub(X, P[J]), b = sub(P[K], P[J]), na = nrm(a), t = dot(a, b) / (na * na);
      var rp = Math.sqrt(Math.max(dot(b, b) - Math.pow(dot(b, a) / na, 2), 0));
      return { a: a, b: b, c: sub(X, P[K]), t: t, rp: rp, na: na };
    }
    /* per-step view, fixed when the step is entered (so dragging never moves the view) */
    var VIEW = { 6: function () { return [[-5, 2], 1.9]; }, 7: function () { var mid = mul(add(P[J], X), 0.5), span = dist(P[J], X) + 90; return [add(mid, [45, 22]), Math.min(1.9, 250 / span)]; }, 9: function () { return [[-5, 2], 1.9]; } };
    function within(p) { var s = M(p); return Math.abs(s[0]) <= 152 && Math.abs(s[1]) <= 98; }
    var DRAW = [
      function () {             /* 1 inputs */
        particles(); query();
        read.textContent = "N = " + P.length + " particles in this slice · output: u(x) at the teal query point";
      },
      function () {             /* 2 lambda */
        var i, j, p;
        for (i = -2; i <= 2; i++) for (j = -2; j <= 2; j++) {
          p = [-80 + i * 17 + (j % 2) * 4, j * 17]; circle(p, 5, "fp");
          p = [80 + i * 34 + (j % 2) * 8, j * 34]; if (Math.abs(p[1]) < 70) circle(p, 5, "fp");
        }
        circle([-80, 0], 38, "la dash", { fill: "none" }); circle([80, 0], 76, "la dash", { fill: "none" });
        txt(scene, -80, 84, "dense: λ = 1", { "font-size": 10, "text-anchor": "middle", "class": "t-mono" });
        txt(scene, 80, 96, "dilute: λ = 2 (radius × 2)", { "font-size": 10, "text-anchor": "middle", "class": "t-mono" });
        read.textContent = "the cutoff r0·λ grows with the spacing, so both circles hold about the same number of particles";
      },
      function () {             /* 3 embed */
        particles({ op: function (i) { return i === J ? 1 : 0.25; } });
        var s = M(P[J]);
        [1.0, 0.7, -0.5, 0.35].forEach(function (f, c) { arrowS(add(s, [-9 + 6 * c, 0]), mul(E[J], 34 * f), "lv", 1.8); });
        el("rect", { x: s[0] - 50, y: s[1] - 40, width: 30, height: 18, rx: 4, "class": "bs" }, scene);
        txt(scene, s[0] - 35, s[1] - 27, "h⁰", { "font-size": 10, "text-anchor": "middle", "class": "t-s t-bold" });
        txt(scene, s[0] + 8, s[1] + 50, "v⁰_c = ℓ_c e_j (all along e_j)", { "font-size": 9, "class": "t-v" });
        read.textContent = "particle j: 64 invariant scalars h⁰ (blue) · 16 vectors v⁰ = ℓ_c e_j, all parallel to its slip (orange)";
      },
      function () {             /* 4 context */
        var nb = 0;
        particles({ op: function (i) { return i === J || dist(P[i], P[J]) < RCTX ? 1 : 0.22; } });
        circle(P[J], RCTX, "ls dash", { fill: "none" });
        P.forEach(function (p, i) {
          var d = dist(p, P[J]);
          if (i !== J && d < RCTX) { nb++; var w = env(d / RCTX); line(p, P[J], "ls", 1 + 3 * w, 0.25 + 0.75 * w); }
        });
        label(P[J], "j", "t-bold", -4, -10, 10);
        label([P[J][0], P[J][1] + RCTX], "3 d·λ", "t-s t-mono", -12, 11);
        read.textContent = "in this 2D slice j attends to " + nb + " neighbours inside 3 d·λ (and itself; in 3D, 40–73 in Case 13); line width = envelope weight · every particle, 3 layers";
      },
      function () {             /* 5 context per particle (schematic) */
        P.forEach(function (p, i) {
          circle(p, R, "fp");
          for (var c = 0; c < 3; c++) {
            var a = Math.atan2(E[i][1], E[i][0]) + 0.9 * Math.sin(2.3 * i + 1.9 * c), L = 8 + 4 * Math.abs(Math.cos(i + c));
            arrowS(M(p), [L * Math.cos(a), L * Math.sin(a)], "lv", 1.2);
          }
        });
        read.textContent = "after 3 layers every particle carries its own context c_j (schematic vectors): no longer all along e_j";
      },
      function () {             /* 6 tokens */
        var ws = [];
        particles({ op: function (i) { return dist(P[i], X) < RDEC ? 1 : 0.22; }, slip: false });
        circle(X, RDEC, "lo dash", { fill: "none" });
        P.forEach(function (p) { var d = dist(p, X); if (d < RDEC) { var w = env(d / RDEC); ws.push(w); line(p, X, "lo", 0.8 + 2.6 * w, 0.2 + 0.8 * w); } });
        query();
        ws.sort(function (a, b) { return b - a; });
        read.textContent = "tokens in this slice: " + ws.length + " (a 3D sphere holds many more) · largest envelope weights " + ws.slice(0, 5).map(function (w) { return w.toFixed(2); }).join(", ") +
          (ws.length > 5 ? ", …" : "") + " · drag x";
      },
      function () {             /* 7 probe (zoomed) */
        var g = geom(), foot = add(P[J], mul(g.a, g.t)), on = g.t > 0 && g.t < 1.5 && g.rp / (D * LAM) < 0.5;
        particles({ op: function (i) { return i === J || i === K || dist(P[i], P[J]) < RSH ? 1 : 0.18; }, slip: false });
        circle(P[J], RSH, "la dash", { fill: "none" });
        line(P[J], X, "lo", 2); line(P[J], P[K], "la", 2);
        line(P[K], X, "lm dash", 1.4); line(P[K], foot, "lm", 1);
        circle(foot, 1.2, "fm");
        label(P[J], "j", "t-bold", -4, -17, 11); label(P[K], "k", "t-bold t-a", -3, -17, 11);
        label(add(P[J], mul(g.a, 0.72)), "a", "t-o t-bold", 0, 15, 11); label(add(P[J], mul(g.b, 0.45)), "b", "t-a t-bold", -2, -8, 11);
        label(add(P[K], mul(g.c, 0.5)), "c", "t-mute t-bold", 2, -6, 11);
        label([P[J][0] - RSH * 0.72, P[J][1] + RSH * 0.72], "2.5 d·λ", "t-a t-mono", -24, 12);
        query();
        read.textContent = "t = " + g.t.toFixed(2) + " (position of k along j→x, 0 at j, 1 at x) · d⊥ (distance of k from that line) = " + (g.rp / D).toFixed(2) + " d = " + (g.rp / (D * LAM)).toFixed(2) +
          " in λ units · " + (on ? "k is on the line of sight (0 < t < 1.5, d⊥ < 0.5 λ-units)" : "k is off the line of sight") + " · in 3D j has about 17 probe neighbours · drag x";
      },
      function () {             /* 8 decoder (zoomed on x, schematic coefficients that turn with the geometry) */
        var g = geom(), ah = unit(g.a), pa = [-ah[1], ah[0]], ch = unit(g.c), bh = unit(g.b), o = M(X);
        particles({ op: function (i) { return i === J ? 1 : 0.18; } });
        line(P[J], X, "lm dash", 1.2);
        label(P[J], "j", "t-bold", -4, -17, 11);
        var terms = [[mul(ah, 50), "lo", "α a"], [mul(E[J], 42), "lv", "β e_j"],
          [mul([Math.cos(-0.9) * E[J][0] - Math.sin(-0.9) * E[J][1], Math.sin(-0.9) * E[J][0] + Math.cos(-0.9) * E[J][1]], 40), "lv", "Σ γ v_jc"], [mul(unit(add(mul(ch, 0.8), mul(bh, 0.3))), 40), "la", "Σ δ w_jc"]];
        var s0 = o.slice();
        terms.forEach(function (tm, ti) {
          var nv = nrm(tm[0]) || 1, sd = ti === 3 ? -1 : 1, pn = [sd * tm[0][1] / nv, -sd * tm[0][0] / nv];
          arrowS(o, tm[0], tm[1], 2.2);
          txt(scene, o[0] + tm[0][0] * 0.5 + pn[0] * 12, o[1] + tm[0][1] * 0.5 + pn[1] * 12 + 3, tm[2],
            { "font-size": 10, "text-anchor": "middle", "class": tm[1].replace("l", "t-") + " t-bold" });
          o = add(o, tm[0]);
        });
        arrowS(s0, sub(o, s0), "lo", 3.2);
        txt(scene, o[0] + 6, o[1] + 6, "F_j(x)", { "font-size": 11, "class": "t-o t-bold" });
        query(false);
        read.textContent = "F_j(x) = α a + β e_j + Σ γ_c v_jc + Σ δ_c w_jc · invariant coefficients times vectors that turn with the input (schematic values) · drag x";
      },
      function () {             /* 9 sum (schematic fields) */
        var tot = [0, 0];
        particles({ op: function (i) { return dist(P[i], X) < RDEC ? 1 : 0.2; }, slip: false });
        P.forEach(function (p, i) {
          var a = sub(X, p), d = nrm(a);
          if (d < RDEC) {
            var w = env(d / RDEC), f = add(mul(E[i], 14 * w), mul(a, -0.07 * w * dot(a, E[i]) / d));
            line(p, X, "lm", 0.5, 0.45);
            arrowS(M(p), f, "lo", 1.3).setAttribute("opacity", 0.75); tot = add(tot, f);
          }
        });
        var ut = mul(tot, 0.35);
        arrowS(M(X), ut, "lo", 3.2);
        label(add(X, ut), "u(x)", "t-o t-bold", 4, 6, 10);
        query(false);
        read.textContent = "u(x) = Σ_j env · F_j(x): each token's field (small arrows, drawn at the particle) adds at x · schematic values · drag x";
      },
      function () {             /* 10 shadow (zoomed, schematic) */
        var g = geom(), dir = unit(g.b), perp = [-dir[1], dir[0]], L = 60, hw = 0.42;
        var s0 = add(P[K], mul(perp, R)), s1 = add(P[K], mul(perp, -R));
        var e0 = add(add(P[K], mul(dir, L)), mul(perp, R + L * hw)), e1 = add(add(P[K], mul(dir, L)), mul(perp, -R - L * hw));
        el("polygon", { points: [s0, e0, e1, s1].map(function (p) { return M(p).join(","); }).join(" "), "class": "bb", opacity: 0.55 }, scene);
        particles({ op: function (i) { return i === J || i === K ? 1 : 0.22; }, slip: false });
        label(P[J], "j", "t-bold", -4, -17, 11); label(P[K], "k", "t-bold t-a", -3, -17, 11);
        label(add(P[K], mul(dir, 34)), "j's field weaker here", "t-b", -44, 40, 10);
        var q = sub(X, P[K]), along = dot(q, dir), across = Math.abs(dot(q, perp)), inside = along > 0 && along < L && across < R + along * hw;
        query();
        read.textContent = (inside ? "x is in k's shadow (as seen from j): the probe weakens j's field here" : "x is outside k's shadow: j's field is barely changed by k here (except right at k's surface)") + " · drag x";
      }
    ];
    function draw() { clear(scene); qShown = false; DRAW[cur](); placeQuery(); }
    function show(i, focusTab, silent) {
      cur = Math.max(0, Math.min(n - 1, i));
      var v = VIEW[cur] ? VIEW[cur]() : [[0, 0], 1]; C = v[0]; Z = v[1];
      if (!within(X)) { X = X0.slice(); if (VIEW[cur]) { v = VIEW[cur](); C = v[0]; Z = v[1]; } }
      steps.forEach(function (s, k) { s.hidden = k !== cur; });
      tabs.forEach(function (b, k) { b.setAttribute("aria-selected", k === cur ? "true" : "false"); b.tabIndex = k === cur ? 0 : -1; });
      if (focusTab) tabs[cur].focus();
      var hl = (steps[cur].getAttribute("data-blocks") || "").split(" ");
      blocks.forEach(function (b) { var on = hl.indexOf(b.getAttribute("data-b")) >= 0; b.classList.toggle("dm-hl", on); b.classList.toggle("dm-dim", !on); });
      root.querySelector("[data-role=count]").textContent = (cur + 1) + " / " + n;
      var h = steps[cur].querySelector("h4"); if (live && h && !silent && !focusTab) live.textContent = "Step " + h.textContent;
      draw();
    }
    tabs.forEach(function (b) {
      b.addEventListener("click", function () { show(+b.getAttribute("data-go")); });
      b.addEventListener("keydown", function (e) {
        if (e.altKey || e.ctrlKey || e.metaKey) return;
        var k = { ArrowRight: cur + 1, ArrowLeft: cur - 1, Home: 0, End: n - 1 }[e.key];
        if (k !== undefined) { e.preventDefault(); e.stopPropagation(); show(k, true); }
      });
    });
    var BLOCK_STEP = { inputs: 0, lambda: 1, embed: 2, ctx: 3, cj: 4, tokens: 5, probe: 6, dec: 7, sum: 8, out: 8 };
    blocks.forEach(function (b) {
      var go = BLOCK_STEP[b.getAttribute("data-b")];
      if (go === undefined) return;
      b.style.cursor = "pointer"; b.setAttribute("tabindex", 0); b.setAttribute("role", "button");
      b.setAttribute("aria-label", "go to step " + (go + 1));
      b.addEventListener("click", function () { show(go); });
      b.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(go); } });
    });
    root.querySelector("[data-role=prev]").addEventListener("click", function () { show(cur - 1); });
    root.querySelector("[data-role=next]").addEventListener("click", function () { show(cur + 1); });
    root.addEventListener("keydown", function (e) {
      if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || e.defaultPrevented) return;
      var t = e.target; if (t.closest && (t.closest("mjx-container") || t.closest("input, textarea, select"))) return;
      if (e.key === "ArrowRight") { show(cur + 1); e.preventDefault(); }
      else if (e.key === "ArrowLeft") { show(cur - 1); e.preventDefault(); }
    });
    show(0, false, true);
  }


  /* ------------------------------------------------------------------------------------------------
     A0 / B step-through (Lessons 02b and 05f): same engine as the C2 step-through, with data-model="a0"
     or "b". Toy 2D slice in world units of pixels (particle diameter D = 14) with the same seeded packing.
     The slice shows the nearest 12 (A0) or 14 (B) particles; in 3D the models use 64 and 96. Arrows,
     attention weights and refined states are schematic; step 7 of B shades with the toy shielding rule of
     Lesson 05a (sigma 0.95, width 1 d, tau 0.1), not with B's learned behaviour. Steps that single out
     particle j (and k) refuse drags that would take them out of the nearest set.                         */
  function archStepsDemo(root) {
    var model = root.getAttribute("data-model") === "b" ? "b" : "a0";
    var svg = root.querySelector("svg[data-role=scene]"), mk = markers(svg, 4.5);
    var scene = el("g", {}, svg), read = root.querySelector("[data-role=readout]"), live = root.querySelector("[data-role=live]");
    var steps = [].slice.call(root.querySelectorAll(".dm-step"));
    var tabs = [].slice.call(root.querySelectorAll("[data-go]"));
    var blocks = [].slice.call(root.querySelectorAll(".dm-steps-diag [data-b]"));
    var D = 14, R = D / 2, J = 0, K = 1, X0 = [30, -13], X = X0.slice(), MS = model === "b" ? 14 : 12, M3 = model === "b" ? 96 : 64;
    var P = [[-20, 6], [5, 2]];
    (function pack() {
      var seed = 12345, tries = 0;
      function rnd() { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; }
      function segDist(p, a, b) {
        var ab = [b[0] - a[0], b[1] - a[1]], t = Math.max(0, Math.min(1, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / (ab[0] * ab[0] + ab[1] * ab[1])));
        return Math.hypot(p[0] - a[0] - t * ab[0], p[1] - a[1] - t * ab[1]);
      }
      while (P.length < 46 && tries++ < 6000) {
        var c = [-152 + 304 * rnd(), -97 + 194 * rnd()], ok = true;
        for (var i = 0; i < P.length && ok; i++) if (Math.hypot(c[0] - P[i][0], c[1] - P[i][1]) < 22) ok = false;
        if (ok && Math.hypot(c[0] - X0[0], c[1] - X0[1]) < 16) ok = false;
        if (ok && segDist(c, P[J], X0) < 15) ok = false;
        if (ok) P.push(c);
      }
    })();
    var E = P.map(function (p, i) { var a = Math.PI / 2 + 0.45 * Math.sin(1.7 * i + 0.3); return [Math.cos(a), Math.sin(a)]; });
    var cur = 0, n = steps.length, C = [0, 0], Z = 1;
    function sub(a, b) { return [a[0] - b[0], a[1] - b[1]]; }
    function add(a, b) { return [a[0] + b[0], a[1] + b[1]]; }
    function mul(a, s) { return [a[0] * s, a[1] * s]; }
    function unit(a) { var l = nrm(a) || 1; return [a[0] / l, a[1] / l]; }
    function dist(a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1]); }
    function sig(z) { return 1 / (1 + Math.exp(-z)); }
    function M(p) { return [(p[0] - C[0]) * Z, (p[1] - C[1]) * Z]; }
    function arrowS(s, v, cls, w) {
      return el("line", { x1: s[0], y1: s[1], x2: s[0] + v[0], y2: s[1] + v[1], "class": cls, style: "stroke-width:" + (w || 2),
        "marker-end": mk[cls.split(" ")[0].replace(/^l/, "f")] }, scene);
    }
    function line(p, q, cls, w, op) { var a = M(p), b = M(q); return el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], "class": cls, style: "stroke-width:" + (w || 1.5), opacity: op === undefined ? 1 : op }, scene); }
    function circle(c, r, cls, extra) { var s = M(c), a = { cx: s[0], cy: s[1], r: r * Z, "class": cls }; for (var k in extra || {}) a[k] = extra[k]; return el("circle", a, scene); }
    function label(p, s, cls, dx, dy, fs) { var m = M(p); return txt(scene, m[0] + (dx || 0), m[1] + (dy || 0), s, { "font-size": fs || 9, "class": cls || "t-mono" }); }
    function chip(p, s, cls, dx, dy) {
      var m = M(p), w = 7 + 5.6 * s.length;
      el("rect", { x: m[0] + dx, y: m[1] + dy, width: w, height: 16, rx: 4, "class": cls }, scene);
      txt(scene, m[0] + dx + w / 2, m[1] + dy + 11.5, s, { "font-size": 9, "text-anchor": "middle", "class": "t-mono" });
    }
    function particles(opts) {
      opts = opts || {};
      P.forEach(function (p, i) {
        var op = opts.op ? opts.op(i) : 1;
        circle(p, R, "fp", { opacity: op });
        if (opts.slip !== false) arrowS(add(M(p), mul(E[i], R * Z)), mul(E[i], 10), "lv", 1.4).setAttribute("opacity", op);
      });
    }
    function nearest(x) {
      x = x || X;
      return P.map(function (p, i) { return [dist(p, x), i]; }).sort(function (a, b) { return a[0] - b[0]; }).slice(0, MS).map(function (a) { return a[1]; });
    }
    var qg = el("g", { "class": "drag dm-q", tabindex: 0, role: "button", "aria-roledescription": "draggable point", "aria-label": "query point x_f: drag it, or use the arrow keys" }, svg);
    el("circle", { r: 13, "class": "dm-hit" }, qg);
    el("circle", { r: 4.5, fill: "none", "class": "lo", style: "stroke-width:2.2" }, qg);
    var qlab = txt(qg, 7, -7, "x_f", { "font-size": 10, "class": "t-o t-bold" });
    /* steps that single out j (and k) need them among the nearest; margins keep arrows and labels on the canvas */
    var NEED = model === "b" ? { 1: [J], 2: [J], 3: [J], 4: [J], 6: [J, K] } : { 2: [J], 3: [J], 4: [J], 6: [J, K] };
    var PAD = { 4: [100, 45], 5: [112, 62], 6: [112, 52] };
    function okAt(w) {
      var s = M(w), pad = PAD[cur] || [152, 98];
      if (Math.abs(s[0]) > pad[0] || Math.abs(s[1]) > pad[1]) return false;
      for (var i = 0; i < P.length; i++) if (dist(w, P[i]) < R + 2) return false;
      var nb = nearest(w);
      return (NEED[cur] || []).every(function (i) { return nb.indexOf(i) >= 0; });
    }
    function tryMove(w) { if (!okAt(w)) return; X = w; draw(); }
    draggable(svg, qg, function (pt) { tryMove([pt.x / Z + C[0], pt.y / Z + C[1]]); });
    qg.addEventListener("keydown", function (e) {
      var d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (!d || e.altKey || e.ctrlKey || e.metaKey) return;
      e.preventDefault(); e.stopPropagation(); tryMove(add(X, mul(d, 4 / Z)));
      clearTimeout(qg._t); qg._t = setTimeout(function () { if (live) live.textContent = read.textContent; }, 400);
    });
    var qShown = false;
    function query(lab) { qShown = true; qlab.style.display = lab === false ? "none" : ""; }
    function placeQuery() {
      var s = M(X); qg.setAttribute("transform", "translate(" + s[0] + "," + s[1] + ")");
      qg.style.display = qShown ? "" : "none"; qg.setAttribute("tabindex", qShown ? 0 : -1);
    }
    function toyW(xf, k) {      /* Lesson 05a: weight of k on the line of sight from j to xf */
      var a = sub(xf, P[J]), b = sub(P[k], P[J]), na2 = dot(a, a) || 1, t = dot(a, b) / na2;
      var rp = Math.sqrt(Math.max(dot(b, b) - dot(b, a) * dot(b, a) / na2, 0));
      return { w: Math.exp(-Math.pow(rp / D, 2)) * sig(t / 0.1) * sig((1 - t) / 0.1), t: t, rp: rp };
    }
    function toyMsg(i) {        /* schematic per-neighbour contribution (not a trained model) */
      var a = sub(X, P[i]), d = nrm(a) || 1, w = 1 / (1 + Math.pow(d / 30, 2));
      return add(mul(E[i], 15 * w), mul(a, -0.06 * w * dot(a, E[i]) / d));
    }
    function sumStep(note) {
      var nb = nearest(), tot = [0, 0];
      particles({ op: function (i) { return nb.indexOf(i) >= 0 ? 1 : 0.2; }, slip: false });
      nb.forEach(function (i) { var f = toyMsg(i); line(P[i], X, "lm", 0.5, 0.45); arrowS(M(P[i]), f, "lo", 1.3).setAttribute("opacity", 0.75); tot = add(tot, f); });
      var ut = mul(tot, 0.35);
      arrowS(M(X), ut, "lo", 3.2); label(add(X, ut), "u(x_f)", "t-o t-bold", 4, 6, 10);
      query(false);
      read.textContent = note + " · small arrows: each neighbour's term at x_f, drawn at its particle; thick arrow: their sum · schematic values · drag x_f";
    }
    var shadeKey = null, shadeD = "";
    function shieldScene(isB) {
      var g = toyW(X, K), on = g.t > 0 && g.t < 1 && g.rp < D;
      var nb = nearest(), Sk = 1 - 0.95 * g.w, S = 1;
      nb.forEach(function (i) { if (i !== J) S *= 1 - 0.95 * toyW(X, i).w; });
      if (!isB) S = 1;
      if (isB) {               /* shade the x_f positions where k alone shadows j (weight above 1/e); fixed per view, so cached */
        var key = C.join() + "," + Z;
        if (shadeKey !== key) {
          var d = [];
          for (var sy = -105; sy < 105; sy += 1.5) {
            var x0 = null;
            for (var sx = -160; sx <= 161.5; sx += 1.5) {
              var inside = sx <= 160 && toyW([sx / Z + C[0], sy / Z + C[1]], K).w > Math.exp(-1);
              if (inside && x0 === null) x0 = sx;
              if (!inside && x0 !== null) { d.push("M" + x0 + " " + sy + "h" + (sx - x0) + "v1.5h" + (x0 - sx) + "z"); x0 = null; }
            }
          }
          shadeKey = key; shadeD = d.join("");
        }
        el("path", { d: shadeD, "class": "fb", opacity: 0.28, "shape-rendering": "crispEdges" }, scene);
      }
      particles({ op: function (i) { return i === J || i === K ? 1 : 0.18; }, slip: false });
      line(P[J], X, "lm dash", 1.2);
      label(P[J], "j", "t-bold", -4, -17, 11); label(P[K], "k", "t-bold t-a", -3, -17, 11);
      var m = toyMsg(J), s = M(X), base = mul(unit(m), 40);
      arrowS(s, base, "lm dash", 1.6);
      if (S * 40 > 3) arrowS(s, mul(base, S), "lo", 2.8);
      txt(scene, -152, -90, isB ? "at x_f: solid = j's term with the toy factors, dashed = without" : "at x_f: j's message with k (solid) and without k (dashed) coincide", { "font-size": 9.5, "class": "t-mute" });
      if (isB) {
        txt(scene, -152, -78, "shaded: where k alone shadows j", { "font-size": 9.5, "class": "t-b" });
        txt(scene, -152, -66, "solid = " + S.toFixed(2) + " × dashed", { "font-size": 9.5, "class": "t-o t-bold" });
      }
      query();
      read.textContent = "t (position of k along j→x_f, 0 at j, 1 at x_f) = " + g.t.toFixed(2) + " · d⊥ (distance of k from that line) = " + (g.rp / D).toFixed(2) + " d · " +
        (on ? "k is on the line of sight" : "k is off the line of sight") + " · " +
        (isB ? "toy factor from k alone, 1 − σw: " + Sk.toFixed(2) + " · from all tokens: " + S.toFixed(2) + " (Lesson 05a's rule, σ = 0.95; B can learn effects like this)"
             : "j's message is unchanged: it depends on (x_fj, e_j, s_j) only") + " · drag x_f";
    }
    var DRAWS = {
      a0: [
        function () { particles(); query(); read.textContent = "N = " + P.length + " particles in this slice · output: u(x_f) at the teal query point"; },
        function () {
          var nb = nearest(), rM = dist(P[nb[nb.length - 1]], X);
          particles({ op: function (i) { return nb.indexOf(i) >= 0 ? 1 : 0.22; }, slip: false });
          circle(X, rM, "lm dash", { fill: "none" });
          nb.forEach(function (i) { line(P[i], X, "lo", 1.2, 0.7); });
          query();
          read.textContent = "the " + MS + " nearest in this slice stand for M = " + M3 + " in 3D · reach to the farthest: " + (rM / D).toFixed(1) + " d · drag x_f to see the reach change";
        },
        function () {
          particles({ op: function (i) { return i === J ? 1 : 0.22; } });
          chip(P[J], "s_j = (|q_j|, ρ, φ_j)", "box2", -60, -44); chip(P[J], "→ y_j: 200 gates ≥ 0", "bs", -60, -24);
          label(P[J], "j", "t-bold", -4, 20, 10);
          read.textContent = "scalar branch: neighbour j's three numbers only; it never sees where j is or which way it moves";
        },
        function () {
          var a = sub(X, P[J]), s0 = M(P[J]);
          particles({ op: function (i) { return i === J ? 1 : 0.22; }, slip: false });
          arrowS(s0, sub(M(X), s0), "lv", 2.2); arrowS(s0, mul(E[J], 30), "lv", 2.2);
          label(add(P[J], mul(a, 0.5)), "x_fj", "t-v t-bold", 0, -6, 10); label(P[J], "e_j", "t-v t-bold", 6, 30, 10);
          label(P[J], "j", "t-bold", -12, -8, 10);
          query();
          read.textContent = "vector branch input: x_fj and e_j · invariants it can use through the norm activation: |x_fj| = " + (nrm(a) / D).toFixed(2) +
            " d, x̂_fj·e_j = " + (dot(unit(a), E[J])).toFixed(2) + " · drag x_f";
        },
        function () {
          var a = unit(sub(X, P[J])), s = M(X), t1 = mul(a, 26), t2 = mul(E[J], 30);
          particles({ op: function (i) { return i === J ? 1 : 0.22; } });
          line(P[J], X, "lm dash", 1);
          arrowS(s, t1, "lv", 2.2); arrowS(add(s, t1), t2, "lv", 2.2); arrowS(s, add(t1, t2), "lo", 3);
          txt(scene, s[0] + t1[0] * 0.5, s[1] + t1[1] * 0.5 - 6, "a_j x_fj", { "font-size": 10, "text-anchor": "middle", "class": "t-v t-bold" });
          txt(scene, s[0] + t1[0] + 8, s[1] + t1[1] + t2[1] * 0.5, "b_j e_j", { "font-size": 10, "class": "t-v t-bold" });
          txt(scene, s[0] + t1[0] + t2[0] + 6, s[1] + t1[1] + t2[1] + 12, "m_j", { "font-size": 11, "class": "t-o t-bold" });
          label(P[J], "j", "t-bold", -4, -12, 10);
          query(false);
          read.textContent = "m_j = a_j x_fj + b_j e_j: always in the plane of j's own two arrows (the span property) · schematic values · drag x_f";
        },
        function () { sumStep("u(x_f) = Σ_j m_j over the " + MS + " nearest in this slice (M = " + M3 + " in 3D); same weights for every neighbour"); },
        function () { shieldScene(false); },
        function () {
          particles({ slip: false });
          P.forEach(function (p, i) {
            var w = [0, 0];
            P.forEach(function (o, k) { var d = dist(o, p); if (k !== i && d < 34) w = add(w, mul(E[k], 0.35 * (34 - d) / 34)); });
            var base = mul(E[i], 12), ref = mul(sub(E[i], w), 12);
            arrowS(add(M(p), mul(E[i], R)), base, "lm", 1.2).setAttribute("opacity", 0.55);
            arrowS(add(M(p), mul(E[i], R)), ref, "lv", 1.5);
          });
          read.textContent = "base states (grey) vs refined states (orange): each slip is corrected by the flow its neighbours drag along · schematic";
        }
      ],
      b: [
        function () {
          var nb = nearest();
          particles({ op: function (i) { return nb.indexOf(i) >= 0 ? 1 : 0.25; } });
          nb.forEach(function (i) { line(P[i], X, "lo", 1, 0.55); });
          query();
          read.textContent = "the " + MS + " nearest in this slice stand for B's 96 tokens · drag x_f";
        },
        function () {
          var a = sub(X, P[J]), s0 = M(P[J]), nb = nearest();
          particles({ op: function (i) { return i === J ? 1 : nb.indexOf(i) >= 0 ? 0.45 : 0.18; }, slip: false });
          arrowS(s0, sub(M(X), s0), "lm", 1.4); arrowS(s0, mul(E[J], 28), "lv", 2);
          chip(P[J], "h_j ∈ ℝ⁴⁸", "bs", -70, -30);
          label(P[J], "j", "t-bold", 8, -8, 10);
          query();
          read.textContent = "token j from invariants only: r_j = " + (nrm(a) / D).toFixed(2) + " d, x̂_fj·e_j = " + dot(unit(a), E[J]).toFixed(2) +
            ", |q_j|, ρ, φ_j, |e_j| and RBF(r_j) · drag x_f";
        },
        function () {
          var nb = nearest();
          particles({ op: function (i) { return nb.indexOf(i) >= 0 ? 1 : 0.18; }, slip: false });
          nb.forEach(function (k) { if (k !== J) { var d = dist(P[k], P[J]); line(P[J], P[k], "la", 1.2, Math.max(0.15, 1 - d / 120)); } });
          label(P[J], "j", "t-bold", -4, -12, 10);
          query();
          read.textContent = "pair invariants P_jk for j and every other token (all " + MS + "×" + MS + " pairs are used; 96×96 in B) → bias b_jk added to the attention logits";
        },
        function () {
          var nb = nearest(), ws = nb.map(function (k) { return [k, Math.exp(-dist(P[k], P[J]) / (2 * D))]; }), z = 0;
          ws.forEach(function (w) { z += w[1]; });
          particles({ op: function (i) { return nb.indexOf(i) >= 0 ? 1 : 0.18; }, slip: false });
          ws.forEach(function (w) {
            if (w[0] === J) circle(P[J], R + 3, "ls", { fill: "none", style: "stroke-width:" + (0.6 + 7 * w[1] / z) });
            else line(P[J], P[w[0]], "ls", 0.6 + 7 * w[1] / z, 0.35 + 0.65 * Math.min(1, 3 * w[1] / z));
          });
          label(P[J], "j", "t-bold", -4, -12, 10);
          query();
          read.textContent = "token j attends to every token, itself included (ring) (line width = schematic weight a_jk) · 3 blocks, 4 heads · only attention mixes tokens";
        },
        function () {
          var nb = nearest();
          particles({ op: function (i) { return nb.indexOf(i) >= 0 ? 1 : 0.18; }, slip: false });
          nb.forEach(function (i) { circle(P[i], R + 3, "ls", { fill: "none" }); });
          chip(P[J], "(α_j, β_j)", "bs", -64, -26);
          query();
          read.textContent = "each token ends with two invariant numbers (α_j, β_j), which now depend on all the tokens";
        },
        function () { sumStep("u(x_f) = Σ_j α_j x_fj + β_j e_j over the " + MS + " tokens of this slice (96 in B)"); },
        function () { shieldScene(true); },
        function () {
          var nb = nearest(), rM = dist(P[nb[nb.length - 1]], X);
          particles({ op: function (i) { return nb.indexOf(i) >= 0 ? 1 : 0.22; }, slip: false });
          circle(X, rM, "lm dash", { fill: "none" });
          nb.forEach(function (j) { nb.forEach(function (k) { if (j < k) line(P[j], P[k], "la", 0.5, 0.25); }); });
          query();
          read.textContent = "attention pairs here: " + MS + "² = " + (MS * MS) + " for this one query point (96² = 9,216 in B, for every query point) · reach " + (rM / D).toFixed(1) + " d · drag x_f";
        }
      ]
    };
    var DRAW = DRAWS[model];
    var VIEW = { 6: function () { return [[-5, 2], 1.9]; } };
    var BLOCK_STEP = model === "b" ? { inputs: 0, tok: 1, pair: 2, blk: 3, head: 4, sum: 5, out: 5 }
      : { state: 7, inputs: 0, nbr: 1, sb: 2, vb: 3, prod: 4, head: 4, sum: 5, out: 5 };
    function draw() { clear(scene); qShown = false; DRAW[cur](); placeQuery(); }
    function show(i, focusTab, silent) {
      cur = Math.max(0, Math.min(n - 1, i));
      var v = VIEW[cur] ? VIEW[cur]() : [[0, 0], 1]; C = v[0]; Z = v[1];
      if (!okAt(X)) X = X0.slice();
      steps.forEach(function (s, k) { s.hidden = k !== cur; });
      tabs.forEach(function (b, k) { b.setAttribute("aria-selected", k === cur ? "true" : "false"); b.tabIndex = k === cur ? 0 : -1; });
      if (focusTab) tabs[cur].focus();
      var hl = (steps[cur].getAttribute("data-blocks") || "").split(" ");
      blocks.forEach(function (b) { var on = hl.indexOf(b.getAttribute("data-b")) >= 0; b.classList.toggle("dm-hl", on); b.classList.toggle("dm-dim", !on); });
      root.querySelector("[data-role=count]").textContent = (cur + 1) + " / " + n;
      var h = steps[cur].querySelector("h4"); if (live && h && !silent && !focusTab) live.textContent = "Step " + h.textContent;
      draw();
    }
    tabs.forEach(function (b) {
      b.addEventListener("click", function () { show(+b.getAttribute("data-go")); });
      b.addEventListener("keydown", function (e) {
        if (e.altKey || e.ctrlKey || e.metaKey) return;
        var k = { ArrowRight: cur + 1, ArrowLeft: cur - 1, Home: 0, End: n - 1 }[e.key];
        if (k !== undefined) { e.preventDefault(); e.stopPropagation(); show(k, true); }
      });
    });
    blocks.forEach(function (b) {
      var go = BLOCK_STEP[b.getAttribute("data-b")];
      if (go === undefined) return;
      b.style.cursor = "pointer"; b.setAttribute("tabindex", 0); b.setAttribute("role", "button");
      b.setAttribute("aria-label", b.querySelector("text").textContent + ": go to step " + tabs[go].textContent);
      b.addEventListener("click", function () { show(go); });
      b.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(go); } });
    });
    root.querySelector("[data-role=prev]").addEventListener("click", function () { show(cur - 1); });
    root.querySelector("[data-role=next]").addEventListener("click", function () { show(cur + 1); });
    root.addEventListener("keydown", function (e) {
      if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || e.defaultPrevented) return;
      var t = e.target; if (t.closest && (t.closest("mjx-container") || t.closest("input, textarea, select"))) return;
      if (e.key === "ArrowRight") { show(cur + 1); e.preventDefault(); }
      else if (e.key === "ArrowLeft") { show(cur - 1); e.preventDefault(); }
    });
    show(0, false, true);
  }

  var KINDS = { rotate: rotateDemo, superposition: superDemo, damping: dampDemo, qkv: qkvDemo, permutation: permDemo,
    tables: tablesDemo, toggle: toggleDemo, tokens: tokensDemo, c2steps: c2stepsDemo, archsteps: archStepsDemo };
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
