"""Build the interactive latent-graph viewer from the sweep's attention dumps.

Usage, after a sweep that ran with ``attention_dump.enabled``:

    uv run python -m src.attention_viewer --dumps output/attention \
        --model M6 --out output/attention_viewer.html

Produces one self-contained HTML file: three sliders (kappa, sigma, and the
time step t), the head-averaged attention matrix drawn as a heatmap, the true
wiring overlaid as rings on demand, and live readouts of the two numbers that
matter (entropy as a share of the uniform maximum ln N, and AUC against the
true wiring), plus an entropy-over-time strip so drift is visible at a
glance.

What the sliders mean, stated on the page as well: t is genuine evolution —
the latent graph is recomputed at every step from that step's inputs — while
kappa and sigma jump between separately trained cells of the protocol grid.

Design notes: frames are quantised to uint8 against a per-cell fixed scale so
brightness is comparable ACROSS time within a cell (the evolution question),
entropy and AUC are precomputed here from the full-precision frames so
quantisation cannot distort them, and everything is embedded so the file
works with no server. For the full protocol grid the file lands around
10-15 MB, which a local browser opens without complaint.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

import numpy as np

_NAME = re.compile(r"attn_k(?P<k>[0-9.]+)_s(?P<s>[0-9.]+)_seed(?P<seed>\d+)_"
                   r"(?P<model>M\d)\.npz")


def _entropy_pct(frame: np.ndarray) -> float:
    """Mean row entropy as a percentage of the uniform maximum ln N.

    100 means every series attends uniformly (the thesis's collapse
    signature); low values mean the attention has committed to structure.
    """
    p = frame.astype(np.float64)
    p = p / p.sum(axis=1, keepdims=True)
    ent = -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1).mean()
    return float(100.0 * ent / np.log(frame.shape[0]))


def _auc(frame: np.ndarray, adjacency: np.ndarray) -> float:
    """AUC of one frame against the true wiring, diagonal excluded."""
    mask = ~np.eye(adjacency.shape[0], dtype=bool)
    scores = frame.astype(np.float64)[mask]
    labels = adjacency[mask].astype(bool)
    pos, neg = scores[labels], scores[~labels]
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(order.size)
    ranks[order] = np.arange(1, order.size + 1)
    return float((ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2)
                 / (pos.size * neg.size))


def collect(dump_dir: Path, model: str) -> dict:
    """Read every dump for one model into the structure the page embeds."""
    cells = []
    for path in sorted(dump_dir.glob("*.npz")):
        m = _NAME.match(path.name)
        if m is None or m["model"] != model:
            continue
        data = np.load(path)
        frames = data["frames"].astype(np.float32)          # (F, N, N)
        adjacency = data["adjacency"]
        # Fixed per-cell scale so brightness is comparable across time.
        scale = float(np.quantile(frames, 0.999)) or 1.0
        quantised = np.clip(frames / scale * 255, 0, 255).astype(np.uint8)
        cells.append({
            "kappa": float(m["k"]), "sigma": float(m["s"]),
            "seed": int(m["seed"]),
            "steps": data["steps"].tolist(),
            "val_end": int(data["val_end"]) if "val_end" in data else 0,
            "window": int(data["window"]) if "window" in data else 0,
            "n": int(frames.shape[1]),
            "scale": scale,
            "entropy": [round(_entropy_pct(f), 2) for f in frames],
            "auc": [round(_auc(f, adjacency), 3) for f in frames],
            "edges": np.stack(np.nonzero(adjacency), axis=1).tolist(),
            "b64": base64.b64encode(quantised.tobytes()).decode(),
        })
    if not cells:
        raise SystemExit(f"no {model} dumps found in {dump_dir}")
    return {"model": model,
            "kappas": sorted({c["kappa"] for c in cells}),
            "sigmas": sorted({c["sigma"] for c in cells}),
            "cells": cells}


_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<title>Latent Graph Viewer</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;background:#fbfaf7;color:#1f2429;
     margin:0;padding:28px 16px;display:flex;justify-content:center}
main{max-width:980px}
h1{font-size:22px;margin:0 0 2px} .sub{color:#5c646e;margin:0 0 18px;font-size:13.5px}
.controls{display:flex;gap:26px;flex-wrap:wrap;align-items:center;margin-bottom:12px;
  background:#fff;border:1px solid #dedbd3;border-radius:8px;padding:12px 16px}
.ctl{display:flex;align-items:center;gap:8px;font-family:ui-monospace,monospace;font-size:13px}
.ctl output{font-weight:600;min-width:46px}
input[type=range]{accent-color:#d97f2e}
.row{display:flex;gap:20px;flex-wrap:wrap;align-items:flex-start}
canvas{image-rendering:pixelated;border:1px solid #dedbd3;border-radius:4px;background:#fff}
.readouts{font-family:ui-monospace,monospace;font-size:13px;line-height:2;
  background:#fff;border:1px solid #dedbd3;border-radius:8px;padding:12px 16px;min-width:240px}
.readouts b{font-size:16px}
.note{color:#5c646e;font-size:12.5px;max-width:960px;margin-top:14px}
label.tog{font-size:13px;display:flex;gap:6px;align-items:center}
#strip{border:1px solid #dedbd3;border-radius:4px;background:#fff}
</style></head><body><main>
<h1>The latent graph, live</h1>
<p class="sub">Head-averaged attention of __MODEL__ at each captured step. t scrubs real evolution
(the graph is recomputed every step from that step's inputs); &kappa; and &sigma; jump between
separately trained cells of the grid. Rings are the TRUE wiring: attention has found structure
exactly when brightness lands inside the rings.</p>
<div class="controls">
  <div class="ctl"><label>&kappa;</label><input id="k" type="range" min="0" max="0" step="1"><output id="kv"></output></div>
  <div class="ctl"><label>&sigma;</label><input id="s" type="range" min="0" max="0" step="1"><output id="sv"></output></div>
  <div class="ctl"><label>t</label><input id="t" type="range" min="0" max="0" step="1" style="width:230px"><output id="tv"></output></div>
  <label class="tog"><input id="rings" type="checkbox" checked> true edges</label>
  <label class="tog"><input id="play" type="checkbox"> play</label>
</div>
<div class="row">
  <canvas id="cv" width="500" height="500"></canvas>
  <div>
    <div class="readouts" id="ro"></div>
    <p style="font-size:12.5px;color:#5c646e;margin:10px 0 4px">row entropy over t (100% = uniform)</p>
    <canvas id="strip" width="420" height="90"></canvas>
  </div>
</div>
<p class="note">Reading it: a matrix row is one series' attention over all sources.
A uniform grey wash at ~100% entropy is the thesis's collapse signature; bright pixels inside
the rings with falling entropy and AUC &rarr; 1 is the latent graph genuinely recovering the wiring.
Watch the &kappa;=0 column stay structureless (nothing exists to find) and structure sharpen as
&kappa; rises; watch fog &sigma; wash it back out. The grey band in the strip marks the test segment.</p>
<script>
const DATA = __DATA__;
const cells = {};
for (const c of DATA.cells) {
  c.frames = Uint8Array.from(atob(c.b64), ch => ch.charCodeAt(0));
  delete c.b64;
  cells[c.kappa + "|" + c.sigma] = c;
}
const $ = id => document.getElementById(id);
const kS=$("k"), sS=$("s"), tS=$("t");
kS.max = DATA.kappas.length - 1; sS.max = DATA.sigmas.length - 1;
const cv=$("cv"), ctx=cv.getContext("2d");
const strip=$("strip"), sctx=strip.getContext("2d");
function cell(){ return cells[DATA.kappas[kS.value] + "|" + DATA.sigmas[sS.value]]; }
function draw(){
  const c = cell(); if(!c){ ctx.clearRect(0,0,500,500); return; }
  tS.max = c.steps.length - 1;
  const ti = Math.min(+tS.value, c.steps.length - 1);
  const n = c.n, px = 500 / n, off = ti * n * n;
  const img = ctx.createImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    const v = c.frames[off + i];             // 0..255 on the cell's fixed scale
    img.data[4*i]   = 255 - v * 0.86;        // white -> deep blue ramp
    img.data[4*i+1] = 255 - v * 0.62;
    img.data[4*i+2] = 255 - v * 0.24;
    img.data[4*i+3] = 255;
  }
  const tmp = document.createElement("canvas");
  tmp.width = n; tmp.height = n;
  tmp.getContext("2d").putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0,0,500,500);
  ctx.drawImage(tmp, 0, 0, 500, 500);
  if ($("rings").checked) {
    ctx.strokeStyle = "#1f2429"; ctx.lineWidth = 1;
    for (const [i, j] of c.edges) ctx.strokeRect(j*px+0.5, i*px+0.5, px-1, px-1);
  }
  $("kv").textContent = DATA.kappas[kS.value];
  $("sv").textContent = DATA.sigmas[sS.value];
  $("tv").textContent = "step " + c.steps[ti];
  const inTest = c.steps[ti] + c.window >= c.val_end;
  $("ro").innerHTML =
    "entropy <b>" + c.entropy[ti].toFixed(1) + "%</b> of uniform max<br>" +
    "AUC vs true wiring <b>" + c.auc[ti].toFixed(3) + "</b><br>" +
    "segment: " + (inTest ? "test" : "train/val") + "<br>" +
    "uniform value 1/N = " + (1/c.n).toFixed(4) +
    " &middot; scale max " + c.scale.toFixed(3);
  // entropy strip
  sctx.clearRect(0,0,420,90);
  const F = c.steps.length;
  const firstTest = c.steps.findIndex(s => s + c.window >= c.val_end);
  if (firstTest > 0) { sctx.fillStyle = "#f0eee8";
    sctx.fillRect(firstTest/(F-1)*420, 0, 420, 90); }
  const lo = Math.min(...c.entropy), hi = 100;
  const yOf = e => 8 + (hi - e) / Math.max(hi - lo, 1e-6) * 74;
  sctx.strokeStyle = "#3b6fd4"; sctx.lineWidth = 1.5; sctx.beginPath();
  c.entropy.forEach((e, i) => { const x = i/(F-1)*420;
    i ? sctx.lineTo(x, yOf(e)) : sctx.moveTo(x, yOf(e)); });
  sctx.stroke();
  sctx.strokeStyle = "#d97f2e";
  sctx.beginPath(); sctx.moveTo(ti/(F-1)*420, 0); sctx.lineTo(ti/(F-1)*420, 90); sctx.stroke();
}
for (const el of [kS, sS, tS, $("rings")]) el.addEventListener("input", draw);
let timer = null;
$("play").addEventListener("change", ev => {
  if (ev.target.checked) timer = setInterval(() => {
    tS.value = (+tS.value + 1) % (+tS.max + 1); draw(); }, 120);
  else clearInterval(timer);
});
draw();
</script></main></body></html>"""


def build(dump_dir: Path, model: str, out: Path) -> Path:
    """Assemble and write the viewer page."""
    data = collect(dump_dir, model)
    html = _PAGE.replace("__MODEL__", model).replace(
        "__DATA__", json.dumps(data))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dumps", default="output/attention")
    parser.add_argument("--model", default="M6")
    parser.add_argument("--out", default="output/attention_viewer.html")
    args = parser.parse_args()
    path = build(Path(args.dumps), args.model, Path(args.out))
    size = path.stat().st_size / 1e6
    print(f"wrote {path} ({size:.1f} MB) — open it in a browser")


if __name__ == "__main__":
    main()
