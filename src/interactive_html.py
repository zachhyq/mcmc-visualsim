"""Self-contained interactive HTML5 Canvas MCMC visualizer."""

from __future__ import annotations

from html import escape
from pathlib import Path


def render_interactive_html(
    name: str,
    output_path: str | Path,
    width: int = 860,
    height: int = 330,
    n_chains: int = 10,
    sigma_local: float = 5.5,
    sigma_global: float = 100.0,
    global_jump_prob: float = 0.05,
) -> Path:
    """Write a standalone interactive MCMC explorer HTML file."""
    safe_name = escape(name, quote=True)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Interactive MCMC Name Explorer — {safe_name}</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #cbd5e1;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #1d4ed8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 16px;
    }}
    .header {{
      width: 100%;
      max-width: 1020px;
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .header h1 {{
      margin: 0;
      font-size: 1.25rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }}
    .header p {{
      margin: 0;
      font-size: 0.85rem;
      color: var(--muted);
    }}
    .controls {{
      width: 100%;
      max-width: 1020px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 16px;
      display: flex;
      flex-wrap: wrap;
      gap: 14px 20px;
      align-items: center;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .ctrl-group {{
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .ctrl-group label {{
      font-weight: 600;
      color: var(--text);
    }}
    input[type="text"] {{
      padding: 5px 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.88rem;
      width: 140px;
      color: var(--text);
    }}
    input[type="range"] {{
      width: 96px;
      accent-color: var(--accent);
    }}
    .val {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.8rem;
      color: var(--text);
      min-width: 36px;
    }}
    button {{
      padding: 6px 12px;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: #fff;
      color: var(--text);
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
    }}
    button.primary {{
      background: var(--text);
      color: #fff;
      border-color: var(--text);
    }}
    button:hover {{ opacity: 0.9; }}
    .stage-wrap {{
      position: relative;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
      max-width: 100%;
      overflow-x: auto;
    }}
    canvas {{
      display: block;
      cursor: crosshair;
      border-radius: 6px;
    }}
    .toggles {{
      width: 100%;
      max-width: 1020px;
      display: flex;
      gap: 18px;
      flex-wrap: wrap;
      font-size: 0.82rem;
      color: var(--muted);
    }}
    .toggles label {{
      display: flex;
      align-items: center;
      gap: 6px;
      cursor: pointer;
    }}
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Multi-Chain Metropolis-Hastings Name Explorer</h1>
      <p>Click anywhere on the canvas to drop a chain · Two-tier Gaussian target density</p>
    </div>
    <p id="statusText">Running</p>
  </div>

  <div class="controls">
    <div class="ctrl-group">
      <label for="nameInput">Target</label>
      <input id="nameInput" type="text" value="{safe_name}" maxlength="18" />
      <button id="applyNameBtn" class="primary">Apply</button>
    </div>

    <div class="ctrl-group">
      <button id="playPauseBtn">Pause</button>
      <button id="resetBtn">Reset</button>
    </div>

    <div class="ctrl-group">
      <label for="sigmaSlider">Proposal σ</label>
      <input id="sigmaSlider" type="range" min="1.5" max="16" step="0.5" value="{sigma_local}" />
      <span class="val" id="sigmaVal">{sigma_local:.1f}px</span>
    </div>

    <div class="ctrl-group">
      <label for="chainsSlider">Chains</label>
      <input id="chainsSlider" type="range" min="2" max="16" step="1" value="{n_chains}" />
      <span class="val" id="chainsVal">{n_chains}</span>
    </div>

    <div class="ctrl-group">
      <label for="jumpSlider">Global Jump</label>
      <input id="jumpSlider" type="range" min="0" max="20" step="1" value="{int(global_jump_prob * 100)}" />
      <span class="val" id="jumpVal">{int(global_jump_prob * 100)}%</span>
    </div>

    <div class="ctrl-group">
      <label for="speedSlider">Speed</label>
      <input id="speedSlider" type="range" min="1" max="20" step="1" value="5" />
      <span class="val" id="speedVal">5x</span>
    </div>
  </div>

  <div class="stage-wrap">
    <canvas id="mcmcCanvas" width="{width + 96}" height="{height + 96}"></canvas>
  </div>

  <div class="toggles">
    <label><input type="checkbox" id="showDensity" checked /> Show target density glow</label>
    <label><input type="checkbox" id="showTrails" checked /> Show trajectory lines</label>
    <label><input type="checkbox" id="showRejects" checked /> Show rejected proposals (red)</label>
    <label><input type="checkbox" id="showHeads" checked /> Show active chain heads</label>
  </div>

  <script>
    const PLOT_W = {width};
    const PLOT_H = {height};
    const ML = 72, MT = 24;
    const SIGMA_GLOBAL = {sigma_global};
    const CHAIN_COLORS = [
      "#1e293b", "#0f766e", "#1d4ed8", "#334155",
      "#0369a1", "#4338ca", "#0d9488", "#475569",
      "#2563eb", "#1e40af", "#0f172a", "#0284c7",
      "#0e7490", "#3730a3", "#1e3a8a", "#3f3f46"
    ];

    const canvas = document.getElementById("mcmcCanvas");
    const ctx = canvas.getContext("2d");

    // Persistent offscreen layer for accumulated dots & trails
    const accumCanvas = document.createElement("canvas");
    accumCanvas.width = PLOT_W;
    accumCanvas.height = PLOT_H;
    const accumCtx = accumCanvas.getContext("2d");

    // Offscreen layer for target density backdrop
    const bgDensityCanvas = document.createElement("canvas");
    bgDensityCanvas.width = PLOT_W;
    bgDensityCanvas.height = PLOT_H;
    const bgDensityCtx = bgDensityCanvas.getContext("2d");

    let density = new Float32Array(PLOT_W * PLOT_H);
    let chains = [];
    let totalProposals = 0;
    let totalAccepted = 0;
    let running = true;
    let recentRejects = [];

    const BINS_X = 64, BINS_Y = 28;
    let histX = new Uint32Array(BINS_X);
    let histY = new Uint32Array(BINS_Y);

    function randn() {{
      let u = 0, v = 0;
      while (u === 0) u = Math.random();
      while (v === 0) v = Math.random();
      return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
    }}

    function gaussianKernel1D(sigma) {{
      const radius = Math.max(1, Math.ceil(sigma * 3));
      const size = radius * 2 + 1;
      const k = new Float32Array(size);
      let sum = 0;
      for (let i = -radius; i <= radius; i++) {{
        const val = Math.exp(-(i * i) / (2 * sigma * sigma));
        k[i + radius] = val;
        sum += val;
      }}
      for (let i = 0; i < size; i++) k[i] /= sum;
      return {{ k, radius }};
    }}

    function blur2D(src, w, h, sigma) {{
      const {{ k, radius }} = gaussianKernel1D(sigma);
      const tmp = new Float32Array(w * h);
      const out = new Float32Array(w * h);
      for (let y = 0; y < h; y++) {{
        const row = y * w;
        for (let x = 0; x < w; x++) {{
          let acc = 0;
          for (let i = -radius; i <= radius; i++) {{
            const xx = x + i;
            if (xx >= 0 && xx < w) acc += src[row + xx] * k[i + radius];
          }}
          tmp[row + x] = acc;
        }}
      }}
      for (let y = 0; y < h; y++) {{
        for (let x = 0; x < w; x++) {{
          let acc = 0;
          for (let i = -radius; i <= radius; i++) {{
            const yy = y + i;
            if (yy >= 0 && yy < h) acc += tmp[yy * w + x] * k[i + radius];
          }}
          out[y * w + x] = acc;
        }}
      }}
      return out;
    }}

    function buildTarget(text) {{
      const off = document.createElement("canvas");
      off.width = PLOT_W;
      off.height = PLOT_H;
      const octx = off.getContext("2d");
      octx.fillStyle = "#000";
      octx.fillRect(0, 0, PLOT_W, PLOT_H);

      const clean = (text || "ZACHARY").trim() || "ZACHARY";
      let fontSize = 160;
      octx.textBaseline = "middle";
      octx.textAlign = "left";

      const measureSpaced = (fs) => {{
        octx.font = `900 ${{fs}}px "Arial Black", "Arial Bold", "DejaVu Sans", sans-serif`;
        const spacing = fs * 0.12;
        let w = 0;
        for (let i = 0; i < clean.length; i++) {{
          w += octx.measureText(clean[i]).width;
          if (i < clean.length - 1) w += spacing;
        }}
        return {{ w, spacing }};
      }};

      while (fontSize > 20) {{
        const {{ w }} = measureSpaced(fontSize);
        if (w <= PLOT_W * 0.80 && fontSize <= PLOT_H * 0.58) break;
        fontSize -= 2;
      }}
      const {{ w: totalW, spacing }} = measureSpaced(fontSize);
      let cx = (PLOT_W - totalW) / 2;
      const cy = PLOT_H * 0.54;
      octx.fillStyle = "#fff";
      for (let i = 0; i < clean.length; i++) {{
        octx.fillText(clean[i], cx, cy);
        cx += octx.measureText(clean[i]).width + spacing;
      }}

      const imgData = octx.getImageData(0, 0, PLOT_W, PLOT_H).data;
      const mask = new Float32Array(PLOT_W * PLOT_H);
      for (let i = 0; i < mask.length; i++) {{
        mask[i] = imgData[i * 4] > 128 ? 1.0 : 0.0;
      }}

      const core = blur2D(mask, PLOT_W, PLOT_H, 2.5);
      const halo = blur2D(mask, PLOT_W, PLOT_H, 22.0);
      let maxD = 0;
      for (let i = 0; i < density.length; i++) {{
        density[i] = 1.0 * core[i] + 0.16 * halo[i] + 6e-4;
        if (density[i] > maxD) maxD = density[i];
      }}

      // Render subtle target density glow backdrop
      const bgImg = bgDensityCtx.createImageData(PLOT_W, PLOT_H);
      for (let i = 0; i < density.length; i++) {{
        const norm = Math.min(1, density[i] / (maxD || 1));
        const alpha = Math.floor(Math.pow(norm, 0.55) * 34);
        bgImg.data[i * 4] = 100;
        bgImg.data[i * 4 + 1] = 116;
        bgImg.data[i * 4 + 2] = 139;
        bgImg.data[i * 4 + 3] = alpha;
      }}
      bgDensityCtx.putImageData(bgImg, 0, 0);
    }}

    function evalDensity(x, y) {{
      if (x < 0 || x > PLOT_W - 1 || y < 0 || y > PLOT_H - 1) return 0;
      const x0 = Math.floor(x), y0 = Math.floor(y);
      const x1 = Math.min(x0 + 1, PLOT_W - 1);
      const y1 = Math.min(y0 + 1, PLOT_H - 1);
      const dx = x - x0, dy = y - y0;
      const v00 = density[y0 * PLOT_W + x0];
      const v10 = density[y0 * PLOT_W + x1];
      const v01 = density[y1 * PLOT_W + x0];
      const v11 = density[y1 * PLOT_W + x1];
      return v00 * (1 - dx) * (1 - dy) + v10 * dx * (1 - dy) + v01 * (1 - dx) * dy + v11 * dx * dy;
    }}

    function initChains() {{
      const kCount = parseInt(document.getElementById("chainsSlider").value, 10);
      chains = [];
      for (let k = 0; k < kCount; k++) {{
        const x = PLOT_W * (0.10 + (0.80 * k) / Math.max(1, kCount - 1)) + randn() * 8;
        const y = PLOT_H * (0.22 + Math.random() * 0.56);
        const cx = Math.max(1, Math.min(PLOT_W - 2, x));
        const cy = Math.max(1, Math.min(PLOT_H - 2, y));
        chains.push({{ x: cx, y: cy, p: evalDensity(cx, cy), color: CHAIN_COLORS[k % CHAIN_COLORS.length] }});
      }}
      accumCtx.clearRect(0, 0, PLOT_W, PLOT_H);
      histX.fill(0);
      histY.fill(0);
      totalProposals = 0;
      totalAccepted = 0;
      recentRejects = [];
    }}

    function stepSampler() {{
      const sigmaLocal = parseFloat(document.getElementById("sigmaSlider").value);
      const jumpProb = parseFloat(document.getElementById("jumpSlider").value) / 100.0;
      const showTrails = document.getElementById("showTrails").checked;

      for (let k = 0; k < chains.length; k++) {{
        const c = chains[k];
        const isGlobal = Math.random() < jumpProb;
        const sigma = isGlobal ? SIGMA_GLOBAL : sigmaLocal;
        const px = c.x + randn() * sigma;
        const py = c.y + randn() * sigma;
        const pp = evalDensity(px, py);
        const alpha = Math.min(1, pp / Math.max(c.p, 1e-12));
        totalProposals++;

        if (Math.random() < alpha) {{
          totalAccepted++;
          if (showTrails && !isGlobal) {{
            accumCtx.strokeStyle = c.color;
            accumCtx.globalAlpha = 0.16;
            accumCtx.lineWidth = 0.8;
            accumCtx.beginPath();
            accumCtx.moveTo(c.x, c.y);
            accumCtx.lineTo(px, py);
            accumCtx.stroke();
          }}
          accumCtx.fillStyle = c.color;
          accumCtx.globalAlpha = 0.34;
          accumCtx.beginPath();
          accumCtx.arc(px, py, 2.9, 0, Math.PI * 2);
          accumCtx.fill();
          accumCtx.globalAlpha = 1.0;

          const bx = Math.min(BINS_X - 1, Math.max(0, Math.floor((px / PLOT_W) * BINS_X)));
          const by = Math.min(BINS_Y - 1, Math.max(0, Math.floor((py / PLOT_H) * BINS_Y)));
          histX[bx]++;
          histY[by]++;

          c.x = px;
          c.y = py;
          c.p = pp;
        }} else {{
          if (px >= 0 && px <= PLOT_W && py >= 0 && py <= PLOT_H) {{
            recentRejects.push({{ x1: c.x, y1: c.y, x2: px, y2: py, life: 1.0 }});
            if (recentRejects.length > 90) recentRejects.shift();
          }}
        }}
      }}
    }}

    function drawFrame() {{
      const W = canvas.width, H = canvas.height;
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(0, 0, W, H);

      // Plot frame
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.fillRect(ML, MT, PLOT_W, PLOT_H);
      ctx.strokeRect(ML, MT, PLOT_W, PLOT_H);

      // Grid
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      for (let gx = 0; gx <= PLOT_W; gx += 100) {{
        ctx.moveTo(ML + gx, MT);
        ctx.lineTo(ML + gx, MT + PLOT_H);
      }}
      for (let gy = 0; gy <= PLOT_H; gy += 80) {{
        ctx.moveTo(ML, MT + gy);
        ctx.lineTo(ML + PLOT_W, MT + gy);
      }}
      ctx.stroke();

      if (document.getElementById("showDensity").checked) {{
        ctx.drawImage(bgDensityCanvas, ML, MT);
      }}

      ctx.drawImage(accumCanvas, ML, MT);

      // Rejected proposal flashes
      if (document.getElementById("showRejects").checked) {{
        for (let i = recentRejects.length - 1; i >= 0; i--) {{
          const r = recentRejects[i];
          ctx.strokeStyle = `rgba(239, 68, 68, ${{(r.life * 0.45).toFixed(2)}})`;
          ctx.lineWidth = 1.0;
          ctx.beginPath();
          ctx.moveTo(ML + r.x1, MT + r.y1);
          ctx.lineTo(ML + r.x2, MT + r.y2);
          ctx.stroke();
          r.life -= 0.06;
          if (r.life <= 0) recentRejects.splice(i, 1);
        }}
      }}

      // Active chain heads
      if (document.getElementById("showHeads").checked) {{
        for (const c of chains) {{
          ctx.fillStyle = "#ffffff";
          ctx.strokeStyle = c.color;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(ML + c.x, MT + c.y, 4.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }}
      }}

      // Marginal histograms
      let maxHX = 1, maxHY = 1;
      for (let i = 0; i < BINS_X; i++) if (histX[i] > maxHX) maxHX = histX[i];
      for (let i = 0; i < BINS_Y; i++) if (histY[i] > maxHY) maxHY = histY[i];

      ctx.fillStyle = "rgba(100, 116, 139, 0.48)";
      const bwX = PLOT_W / BINS_X;
      for (let i = 0; i < BINS_X; i++) {{
        if (!histX[i]) continue;
        const bh = (histX[i] / maxHX) * 46;
        ctx.fillRect(ML + i * bwX, MT + PLOT_H + 8, Math.max(1, bwX - 1.2), bh);
      }}
      const bhY = PLOT_H / BINS_Y;
      for (let i = 0; i < BINS_Y; i++) {{
        if (!histY[i]) continue;
        const bw = (histY[i] / maxHY) * 46;
        ctx.fillRect(ML - 8 - bw, MT + i * bhY, bw, Math.max(1, bhY - 1.2));
      }}

      // Telemetry HUD
      const hudW = 216, hudH = 98;
      const hudX = ML + PLOT_W - hudW - 10, hudY = MT + 10;
      ctx.fillStyle = "rgba(255, 255, 255, 0.90)";
      ctx.strokeStyle = "#cbd5e1";
      ctx.lineWidth = 1;
      ctx.fillRect(hudX, hudY, hudW, hudH);
      ctx.strokeRect(hudX, hudY, hudW, hudH);

      ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = "#0f172a";
      ctx.textAlign = "left";
      ctx.fillText("LIVE MCMC TELEMETRY", hudX + 10, hudY + 18);

      const rate = totalProposals > 0 ? ((totalAccepted / totalProposals) * 100).toFixed(1) : "0.0";
      const rows = [
        ["Algorithm", "RandomWalkMH"],
        ["Target", `'${{document.getElementById("nameInput").value.trim() || "ZACHARY"}}'`],
        [`Samples (${{chains.length}}ch)`, totalAccepted.toLocaleString()],
        ["Accept Rate", `${{rate}}%`],
      ];
      ctx.font = "400 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      rows.forEach(([k, v], idx) => {{
        const y = hudY + 38 + idx * 15;
        ctx.fillStyle = "#64748b";
        ctx.textAlign = "left";
        ctx.fillText(k, hudX + 10, y);
        ctx.fillStyle = "#1e293b";
        ctx.textAlign = "right";
        ctx.fillText(v, hudX + hudW - 10, y);
      }});
    }}

    function loop() {{
      if (running) {{
        const speed = parseInt(document.getElementById("speedSlider").value, 10);
        for (let i = 0; i < speed; i++) stepSampler();
      }}
      drawFrame();
      requestAnimationFrame(loop);
    }}

    // UI wiring
    document.getElementById("applyNameBtn").addEventListener("click", () => {{
      buildTarget(document.getElementById("nameInput").value);
      initChains();
    }});
    document.getElementById("nameInput").addEventListener("keydown", (e) => {{
      if (e.key === "Enter") {{
        buildTarget(e.target.value);
        initChains();
      }}
    }});
    document.getElementById("playPauseBtn").addEventListener("click", (e) => {{
      running = !running;
      e.target.textContent = running ? "Pause" : "Play";
      document.getElementById("statusText").textContent = running ? "Running" : "Paused";
    }});
    document.getElementById("resetBtn").addEventListener("click", initChains);
    document.getElementById("sigmaSlider").addEventListener("input", (e) => {{
      document.getElementById("sigmaVal").textContent = `${{parseFloat(e.target.value).toFixed(1)}}px`;
    }});
    document.getElementById("chainsSlider").addEventListener("input", (e) => {{
      document.getElementById("chainsVal").textContent = e.target.value;
      initChains();
    }});
    document.getElementById("jumpSlider").addEventListener("input", (e) => {{
      document.getElementById("jumpVal").textContent = `${{e.target.value}}%`;
    }});
    document.getElementById("speedSlider").addEventListener("input", (e) => {{
      document.getElementById("speedVal").textContent = `${{e.target.value}}x`;
    }});
    canvas.addEventListener("click", (e) => {{
      const rect = canvas.getBoundingClientRect();
      const x = ((e.clientX - rect.left) * (canvas.width / rect.width)) - ML;
      const y = ((e.clientY - rect.top) * (canvas.height / rect.height)) - MT;
      if (x >= 0 && x < PLOT_W && y >= 0 && y < PLOT_H && chains.length > 0) {{
        const c = chains[Math.floor(Math.random() * chains.length)];
        c.x = x;
        c.y = y;
        c.p = evalDensity(x, y);
      }}
    }});

    buildTarget(document.getElementById("nameInput").value);
    initChains();
    requestAnimationFrame(loop);
  </script>
</body>
</html>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
