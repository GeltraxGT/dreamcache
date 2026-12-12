"use strict";
/* DreamCache demo simulation.
   Simulation — synthetic sessions, real prediction rules.
   Implements DREAM-0001 in miniature: order-2 Markov prediction with
   backoff to order-1 then global popularity, frequent-subsequence boost
   (support >= 3), budgeted greedy dream cycles (estimated cost = mean
   observed compute cost, or 1.0 initially), TTL evaporation, and full
   formed / popped / evaporated / wasted accounting. No external resources. */

var TTL_TICKS = 5;          // a dream lives for this many subsequent requests
var PREDICT_K = 4;          // predictions considered per dream cycle
var TRAIN_SESSIONS = 220;   // synthetic history sessions used for training
var LIVE_SESSIONS = 3;      // concurrent simulated sessions
var MAX_STREAM_ROWS = 9;
var MAX_BUBBLES = 18;

/* Deterministic RNG (mulberry32) so each workload/reset replays identically. */
function mulberry32(seed) {
  var a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    var t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function pick(rng, items) { return items[Math.floor(rng() * items.length)]; }
function chance(rng, p) { return rng() < p; }

/* ---- Synthetic workloads (labelled synthetic; distributions documented) ---- */
/* shopping: funnel  / -> product(s) -> /cart -> /checkout -> /pay -> /thanks,
   with drop-off at each stage. Predictable by design. */
function shoppingSession(rng) {
  var keys = ["/"];
  var views = 1 + Math.floor(rng() * 3);
  for (var i = 0; i < views; i++) keys.push("/products/" + (1 + Math.floor(rng() * 8)));
  if (!chance(rng, 0.78)) return keys;
  keys.push("/cart");
  if (!chance(rng, 0.82)) return keys;
  keys.push("/checkout");
  if (!chance(rng, 0.85)) return keys;
  keys.push("/pay");
  if (chance(rng, 0.9)) keys.push("/thanks");
  return keys;
}
/* browsing: wander home / categories / products / search, rarely cart. */
function browsingSession(rng) {
  var keys = ["/"];
  var steps = 4 + Math.floor(rng() * 7);
  for (var i = 0; i < steps; i++) {
    var r = rng();
    if (r < 0.3) keys.push(pick(rng, ["/category/shoes", "/category/hats", "/category/coats"]));
    else if (r < 0.72) keys.push("/products/" + (1 + Math.floor(rng() * 8)));
    else if (r < 0.84) keys.push("/search");
    else if (r < 0.93) keys.push("/");
    else keys.push("/cart");
  }
  return keys;
}
/* random: adversarial uniform walk over the key pool. Prediction SHOULD fail;
   the counters are expected to show that honestly. */
/* A wide key pool, so shareable dreams cannot cover it by brute force:
   with no sequence structure to learn, prediction should visibly fail. */
var RANDOM_POOL = ["/", "/cart", "/checkout", "/pay", "/thanks", "/search",
  "/category/shoes", "/category/hats", "/category/coats"];
for (var rp = 1; rp <= 36; rp++) RANDOM_POOL.push("/products/" + rp);
function randomSession(rng) {
  var keys = [], steps = 5 + Math.floor(rng() * 6);
  for (var i = 0; i < steps; i++) keys.push(pick(rng, RANDOM_POOL));
  return keys;
}
var WORKLOADS = {
  shopping: { seed: 1103, session: shoppingSession },
  browsing: { seed: 2207, session: browsingSession },
  random:   { seed: 3313, session: randomSession }
};

/* Origin compute cost in abstract units, by key class (deterministic). */
function computeCost(key) {
  if (key === "/checkout" || key === "/pay") return 9;
  if (key.indexOf("/products/") === 0) return 5;
  if (key === "/search") return 6;
  if (key === "/cart") return 4;
  if (key.indexOf("/category/") === 0) return 3;
  return 2;
}

/* ---- Predictor: order-2 Markov + backoff + subsequence boost (SPEC §3) ---- */
function Predictor() {
  this.order2 = new Map();  // "a|b" -> Map(next -> count)
  this.order1 = new Map();  // "a"   -> Map(next -> count)
  this.global = new Map();  // key   -> count
  this.patterns = new Map(); // "a|b|c|d" frequent subsequences -> support
  this.observations = 0;
}
function bump(map, ctx, key) {
  if (!map.has(ctx)) map.set(ctx, new Map());
  var inner = map.get(ctx);
  inner.set(key, (inner.get(key) || 0) + 1);
}
/* Record one real request; history is the session's keys before it. */
Predictor.prototype.observe = function (history, key) {
  this.observations++;
  this.global.set(key, (this.global.get(key) || 0) + 1);
  var n = history.length;
  if (n >= 1) bump(this.order1, history[n - 1], key);
  if (n >= 2) bump(this.order2, history[n - 2] + "|" + history[n - 1], key);
  if (n >= 3) {
    var pat = history[n - 3] + "|" + history[n - 2] + "|" + history[n - 1] + "|" + key;
    this.patterns.set(pat, (this.patterns.get(pat) || 0) + 1);
  }
};
Predictor.prototype.predict = function (history, k) {
  var n = history.length, dist = null;
  if (n >= 2) {
    var ctx2 = this.order2.get(history[n - 2] + "|" + history[n - 1]);
    if (ctx2 && total(ctx2) >= 2) dist = ctx2;      // too few -> back off
  }
  if (!dist && n >= 1) dist = this.order1.get(history[n - 1]) || null;
  if (!dist) dist = this.global;
  if (!dist || dist.size === 0) return [];
  var sum = total(dist), out = [], self = this;
  dist.forEach(function (count, key) {
    var p = count / sum;
    /* Frequent-subsequence boost: a candidate continuing a mined pattern
       (support >= 3) matching the history tail is multiplied by
       1 + 0.1 * min(support, 5); renormalised below. */
    if (n >= 3) {
      var pat = history[n - 3] + "|" + history[n - 2] + "|" + history[n - 1] + "|" + key;
      var support = self.patterns.get(pat) || 0;
      if (support >= 3) p *= 1 + 0.1 * Math.min(support, 5);
    }
    out.push([key, p]);
  });
  var boosted = out.reduce(function (s, e) { return s + e[1]; }, 0);
  out.forEach(function (e) { e[1] = e[1] / boosted; }); // sums to <= 1.0
  out.sort(function (a, b) { return b[1] - a[1] || (a[0] < b[0] ? -1 : 1); });
  return out.slice(0, k || 3);
};
function total(map) { var s = 0; map.forEach(function (v) { s += v; }); return s; }

/* ---- Simulation engine (SPEC §4 lifecycle, §5 budget accounting) ---- */
function Simulation(workloadName, budget) {
  var spec = WORKLOADS[workloadName];
  this.workloadName = workloadName;
  this.budget = budget;
  this.predictor = new Predictor();
  this.dreams = new Map();       // key -> dream (shareable across sessions)
  this.tick = 0;
  this.costSum = 0; this.costCount = 0;   // for mean observed cost estimate
  this.stats = { requests: 0, hits: 0, formed: 0, popped: 0,
                 evaporated: 0, dreamUnits: 0, wastedUnits: 0 };
  /* Train on synthetic history (observations only, no dreaming). */
  var trainRng = mulberry32(spec.seed);
  for (var i = 0; i < TRAIN_SESSIONS; i++) {
    var hist = [], session = spec.session(trainRng);
    for (var j = 0; j < session.length; j++) {
      this.predictor.observe(hist, session[j]); hist.push(session[j]);
    }
  }
  this.rng = mulberry32(spec.seed * 7 + 1);
  this.sessionSeq = 0;
  this.sessions = [];
  for (var s = 0; s < LIVE_SESSIONS; s++) this.sessions.push(this.newSession());
  this.onEvent = function () {};  // UI hook: (type, payload)
}
Simulation.prototype.newSession = function () {
  this.sessionSeq++;
  return { id: this.sessionSeq, queue: WORKLOADS[this.workloadName].session(this.rng),
           history: [] };
};
Simulation.prototype.meanCost = function () {
  return this.costCount ? this.costSum / this.costCount : 1.0;
};
Simulation.prototype.charge = function (cost) { this.costSum += cost; this.costCount++; };

Simulation.prototype.expireDreams = function () {
  var self = this;
  this.dreams.forEach(function (dream, key) {
    if (dream.expiresAt <= self.tick) {
      self.dreams.delete(key);
      self.stats.evaporated++;
      self.stats.wastedUnits += dream.cost;
      self.onEvent("evaporated", dream);
    }
  });
};
/* One live step: serve the next request of the next session, then dream. */
Simulation.prototype.step = function () {
  var session = this.sessions.shift();
  if (session.queue.length === 0) session = this.newSession();
  var key = session.queue.shift();
  this.tick++;
  this.expireDreams();
  this.stats.requests++;
  var dream = this.dreams.get(key), source;
  if (dream) {
    this.dreams.delete(key);
    this.stats.hits++; this.stats.popped++;
    source = "dream";
    this.onEvent("popped", dream);
  } else {
    source = "origin";
    this.charge(computeCost(key));
  }
  this.onEvent("request", { sessionId: session.id, key: key, source: source });
  this.predictor.observe(session.history, key);
  session.history.push(key);
  this.dreamCycle(session.history);
  this.sessions.push(session);
};
Simulation.prototype.dreamCycle = function (history) {
  if (this.budget <= 0) return;
  var estimate = this.meanCost(), spentEstimate = 0;
  var predictions = this.predictor.predict(history, PREDICT_K);
  for (var i = 0; i < predictions.length; i++) {
    var key = predictions[i][0], prob = predictions[i][1];
    if (this.dreams.has(key)) continue;              // already dreaming it
    if (spentEstimate + estimate > this.budget) break; // hard budget cap
    spentEstimate += estimate;
    var cost = computeCost(key);                      // actual cost charged
    this.charge(cost);
    var dream = { key: key, prob: prob, cost: cost,
                  expiresAt: this.tick + TTL_TICKS };
    this.dreams.set(key, dream);
    this.stats.formed++;
    this.stats.dreamUnits += cost;
    this.onEvent("formed", dream);
  }
};

/* ---- UI wiring ---- */
function $(id) { return document.getElementById(id); }
function pct(num, den) { return den ? Math.round((100 * num) / den) + "%" : "—"; }

function init() {
  var reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var sim = null, timer = null, paused = false;
  var bubbleByDream = new WeakMap();

  function renderCounters() {
    var s = sim.stats;
    $("stat-hit-rate").textContent = pct(s.hits, s.requests);
    $("stat-accuracy").textContent = pct(s.popped, s.formed);
    $("stat-wasted").textContent =
      s.wastedUnits + " units (" + pct(s.wastedUnits, s.dreamUnits) + ")";
    $("stat-requests").textContent = s.requests;
    $("stat-formed").textContent = s.formed;
    $("stat-popped").textContent = s.popped;
    $("stat-evaporated").textContent = s.evaporated;
  }
  function trimList(list, max) {
    while (list.children.length > max) list.removeChild(list.lastChild);
  }
  function onEvent(type, payload) {
    if (type === "request") {
      var li = document.createElement("li");
      var left = document.createElement("span");
      var sess = document.createElement("span");
      sess.className = "session"; sess.textContent = "session " + payload.sessionId + "  ";
      var key = document.createElement("span");
      key.className = "key"; key.textContent = payload.key;
      left.appendChild(sess); left.appendChild(key);
      var badge = document.createElement("span");
      if (payload.source === "dream") {
        badge.className = "badge badge-hit"; badge.textContent = "✓ Dream hit";
      } else {
        badge.className = "badge badge-origin"; badge.textContent = "Origin fetch";
      }
      li.appendChild(left); li.appendChild(badge);
      var stream = $("stream");
      stream.insertBefore(li, stream.firstChild);
      trimList(stream, MAX_STREAM_ROWS);
    } else if (type === "formed") {
      var bubble = document.createElement("li");
      bubble.className = "dream dream-live";
      var k = document.createElement("span");
      k.className = "key"; k.textContent = payload.key + " ";
      var p = document.createElement("span");
      p.className = "prob"; p.textContent = Math.round(payload.prob * 100) + "%";
      var status = document.createElement("span");
      status.className = "status"; status.textContent = "● Live — dreaming";
      bubble.appendChild(k); bubble.appendChild(p); bubble.appendChild(status);
      bubbleByDream.set(payload, bubble);
      var list = $("dreams");
      list.insertBefore(bubble, list.firstChild);
      trimList(list, MAX_BUBBLES);
    } else { /* popped | evaporated */
      var el = bubbleByDream.get(payload);
      if (el && el.parentNode) {
        el.className = "dream " + (type === "popped" ? "dream-popped" : "dream-evaporated");
        el.querySelector(".status").textContent = type === "popped"
          ? "✓ Popped — dream hit"
          : "○ Evaporated — wasted " + payload.cost + " units";
      }
    }
    renderCounters();
  }
  function start() {
    stop();
    timer = window.setInterval(function () { sim.step(); }, reducedMotion ? 1500 : 850);
  }
  function stop() { if (timer) { window.clearInterval(timer); timer = null; } }
  function reset() {
    sim = new Simulation($("workload").value, Number($("budget").value));
    sim.onEvent = onEvent;
    $("stream").innerHTML = "";
    $("dreams").innerHTML = "";
    renderCounters();
    if (!paused) start();
  }

  $("workload").addEventListener("change", reset);
  $("budget").addEventListener("input", function () {
    $("budget-value").textContent = this.value + " units";
    if (sim) sim.budget = Number(this.value);
  });
  $("pause").addEventListener("click", function () {
    paused = !paused;
    this.textContent = paused ? "Resume" : "Pause";
    this.setAttribute("aria-pressed", String(paused));
    if (paused) stop(); else start();
  });
  $("reset").addEventListener("click", reset);

  reset();
  $("loading").hidden = true;   // loading state first, never blank
  $("app").hidden = false;
}

try {
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else { init(); }
} catch (err) {
  var loading = document.getElementById("loading");
  if (loading) loading.textContent =
    "The simulation failed to start (" + err.message + "). " +
    "The rules it implements are specified in SPEC.md (DREAM-0001).";
}
