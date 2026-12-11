"""I-V report rendering: self-contained HTML with inline SVG.

Panel 1: I-V curve, log|J| vs V (single series).
Panel 2: carrier-density profiles n(x), p(x) at a selectable bias, with
decade-crossing markers (载流子密度跨越量级的位置) drawn on the curves.

Palette slots follow the validated reference palette (blue slot 1,
orange slot 2); text uses ink tokens, never series colors.
"""
from __future__ import annotations

import html
import json
import math

# categorical slots (reference palette, light / dark)
C1 = ("#2a78d6", "#3987e5")     # electron / I-V line
C2 = ("#eb6834", "#d95926")     # hole

_HEAD = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>{title}</title>
<style>
.viz-root {{
  color-scheme: light;
  --surface-1: #fcfcfb; --page: #f9f9f7;
  --text-primary: #0b0b0b; --text-secondary: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7;
  --series-1: {c1l}; --series-2: {c2l};
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) .viz-root {{
    color-scheme: dark;
    --surface-1: #1a1a19; --page: #0d0d0d;
    --text-primary: #f0efec; --text-secondary: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835;
    --series-1: {c1d}; --series-2: {c2d};
  }}
}}
:root[data-theme="dark"] .viz-root {{
  color-scheme: dark;
  --surface-1: #1a1a19; --page: #0d0d0d;
  --text-primary: #f0efec; --text-secondary: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835;
  --series-1: {c1d}; --series-2: {c2d};
}}
.viz-root {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  background: var(--page); color: var(--text-primary); margin: 0; padding: 24px; }}
.panel {{ background: var(--surface-1); border: 1px solid var(--grid);
  border-radius: 8px; padding: 16px 20px; margin: 0 auto 20px; max-width: 980px; }}
.panel h2 {{ margin: 0 0 4px; font-size: 15px; }}
.panel .sub {{ color: var(--text-secondary); font-size: 12px; margin-bottom: 10px; }}
svg text {{ fill: var(--muted); font-size: 11px; }}
.legend {{ display: flex; gap: 18px; font-size: 12px; color: var(--text-secondary);
  margin: 4px 0 8px; }}
.legend .sw {{ display: inline-block; width: 14px; height: 3px; border-radius: 2px;
  vertical-align: middle; margin-right: 6px; }}
.readout {{ font-size: 12px; color: var(--text-secondary); min-height: 18px;
  font-variant-numeric: tabular-nums; }}
select {{ font: inherit; color: var(--text-primary); background: var(--surface-1);
  border: 1px solid var(--axis); border-radius: 4px; padding: 2px 6px; }}
table {{ border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }}
th, td {{ border-bottom: 1px solid var(--grid); padding: 3px 10px; text-align: right; }}
th {{ color: var(--text-secondary); font-weight: 600; }}
details summary {{ cursor: pointer; color: var(--text-secondary); font-size: 12px; }}
</style></head><body><div class="viz-root">
"""


def _fmt_eng(x: float, unit: str) -> str:
    if x == 0 or not math.isfinite(x):
        return f"0 {unit}"
    e = math.floor(math.log10(abs(x)) / 3) * 3
    e = max(-12, min(12, e))
    prefixes = {-12: "p", -9: "n", -6: "µ", -3: "m", 0: "", 3: "k", 6: "M", 9: "G", 12: "T"}
    return f"{x / 10**e:.3g} {prefixes[e]}{unit}"


class _Canvas:
    """Maps data -> SVG coords for one panel."""

    def __init__(self, x0, x1, y0, y1, width, height, left, top):
        self.x0, self.x1 = x0, x1
        self.ly0, self.ly1 = y0, y1          # log10 range
        self.w, self.h = width, height
        self.left, self.top = left, top

    def sx(self, x: float) -> float:
        return self.left + (x - self.x0) / (self.x1 - self.x0) * self.w

    def sy(self, ylog: float) -> float:
        return self.top + (self.ly1 - ylog) / (self.ly1 - self.ly0) * self.h


def _nice_ticks(v0: float, v1: float, n: int = 6) -> list[float]:
    if v0 == v1:
        return [v0]
    step = (v1 - v0) / n
    mag = 10 ** math.floor(math.log10(step))
    for m in (1, 2, 2.5, 5, 10):
        if step <= m * mag:
            step = m * mag
            break
    t0 = math.ceil(v0 / step) * step
    ticks, t = [], t0
    while t <= v1 + 1e-12:
        ticks.append(round(t, 9))
        t += step
    return ticks


def _iv_panel(points: list[dict]) -> str:
    """points: [{v, j, n_cross}] — log|J| vs V line chart."""
    W, H, L, T = 940, 300, 64, 14
    vs = [p["v"] for p in points]
    js = [max(abs(p["j"]), 1e-16) for p in points]
    lj = [math.log10(j) for j in js]
    v0, v1 = min(vs), max(vs)
    y0 = math.floor(min(lj)) - 0.5
    y1 = math.ceil(max(lj)) + 0.5
    cv = _Canvas(v0, v1, y0, y1, W - L - 16, H - T - 34, L, T)

    parts = []
    # gridlines + y tick labels (decades)
    for k in range(math.ceil(y0), int(y1) + 1):
        y = cv.sy(k)
        parts.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L + cv.w}" y2="{y:.1f}" '
                     f'stroke="var(--grid)" stroke-width="1"/>')
        parts.append(f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end">'
                     f'10<tspan dy="-4" font-size="8">{k}</tspan></text>')
    for tv in _nice_ticks(v0, v1):
        x = cv.sx(tv)
        parts.append(f'<line x1="{x:.1f}" y1="{T}" x2="{x:.1f}" y2="{T + cv.h}" '
                     f'stroke="var(--grid)" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{T + cv.h + 16}" text-anchor="middle">'
                     f'{tv:g}</text>')
    # axes
    parts.append(f'<rect x="{L}" y="{T}" width="{cv.w}" height="{cv.h}" fill="none" '
                 f'stroke="var(--axis)" stroke-width="1"/>')
    parts.append(f'<text x="{L + cv.w / 2:.0f}" y="{H - 2}" text-anchor="middle" '
                 f'font-weight="600">V<tspan dy="3" font-size="8">diode</tspan>'
                 f'<tspan dy="-3"> [V]</tspan></text>')
    parts.append(f'<text x="14" y="{T + cv.h / 2:.0f}" text-anchor="middle" '
                 f'transform="rotate(-90 14 {T + cv.h / 2:.0f})" font-weight="600">'
                 f'|J| [A/cm²]</text>')
    # the curve
    pts = " ".join(f"{cv.sx(v):.1f},{cv.sy(l):.1f}" for v, l in zip(vs, lj))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="var(--series-1)" '
                 f'stroke-width="2"/>')
    for i, (v, l) in enumerate(zip(vs, lj)):
        parts.append(f'<circle cx="{cv.sx(v):.1f}" cy="{cv.sy(l):.1f}" r="3" '
                     f'fill="var(--series-1)" data-i="{i}">'
                     f'<title>{v:.3f} V, {_fmt_eng(points[i]["j"], "A/cm²")}, '
                     f'{points[i]["n_cross"]} crossings</title></circle>')
    # crosshair
    parts.append(f'<line id="xhair" x1="-10" y1="{T}" x2="-10" y2="{T + cv.h}" '
                 f'stroke="var(--muted)" stroke-width="1" stroke-dasharray="3 3" '
                 f'visibility="hidden"/>')
    return (f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" '
            f'aria-label="I-V curve">{"".join(parts)}</svg>')


def _profile_panel() -> str:
    return ('<svg id="prof" viewBox="0 0 940 320" width="100%" role="img" '
            'aria-label="carrier density profile"></svg>')


def render_iv_report(points: list[dict], profiles: list[dict], path: str,
                     title: str = "PN 结偏压扫描 I-V 报告") -> None:
    """Write the self-contained HTML report.

    points:   [{"v": V, "j": A/cm^2, "n_cross": int}]
    profiles: [{"v": V, "x_m": [...], "log_n": [...], "log_p": [...],
                "crossings": [{"carrier","decade","x_m","direction"}]}]
    """
    iv_svg = _iv_panel(points)
    rows = "".join(
        f"<tr><td>{p['v']:.3f}</td><td>{p['j']:.4e}</td><td>{p['n_cross']}</td></tr>"
        for p in points)
    options = "".join(f'<option value="{i}">{p["v"]:.3f} V</option>'
                      for i, p in enumerate(profiles))
    data_js = json.dumps(profiles)

    body = f"""{_HEAD.format(title=html.escape(title), c1l=C1[0], c1d=C1[1], c2l=C2[0], c2d=C2[1])}
<div class="panel">
  <h2>I-V 特性曲线</h2>
  <div class="sub">|J| 对数轴；悬停查看单点数据（含该偏压下的量级跨越数）</div>
  {iv_svg}
  <div class="readout" id="ro"></div>
</div>
<div class="panel">
  <h2>载流子密度分布与量级跨越位置</h2>
  <div class="sub">偏压点：<select id="sel">{options}</select>
  &nbsp;▲/▼ 标记 = 密度跨越 10 的整数次幂的位置</div>
  <div class="legend">
    <span><span class="sw" style="background:var(--series-1)"></span>电子 n(x)</span>
    <span><span class="sw" style="background:var(--series-2)"></span>空穴 p(x)</span>
  </div>
  {_profile_panel()}
  <div class="readout" id="ro2"></div>
</div>
<div class="panel">
  <details><summary>数据表（{len(points)} 点）</summary>
  <table><thead><tr><th>V [V]</th><th>J [A/cm²]</th><th>跨越数</th></tr></thead>
  <tbody>{rows}</tbody></table></details>
</div>
<script>
const PROFILES = {data_js};
const IV = {json.dumps(points)};
const C1 = getComputedStyle(document.querySelector('.viz-root')).getPropertyValue('--series-1');
const C2 = getComputedStyle(document.querySelector('.viz-root')).getPropertyValue('--series-2');

// ---- I-V crosshair readout ----
const svg1 = document.querySelector('.panel svg');
const xhair = document.getElementById('xhair');
const ro = document.getElementById('ro');
svg1.addEventListener('mousemove', (ev) => {{
  const pt = svg1.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
  const loc = pt.matrixTransform(svg1.getScreenCTM().inverse());
  let best = 0, bd = 1e9;
  IV.forEach((p, i) => {{ const d = Math.abs(p.v - (p.v, 0)); }});
  // nearest by x pixel
  const circles = svg1.querySelectorAll('circle');
  circles.forEach((c, i) => {{
    const d = Math.abs(parseFloat(c.getAttribute('cx')) - loc.x);
    if (d < bd) {{ bd = d; best = i; }}
  }});
  const c = circles[best];
  xhair.setAttribute('x1', c.getAttribute('cx')); xhair.setAttribute('x2', c.getAttribute('cx'));
  xhair.setAttribute('visibility', 'visible');
  const p = IV[best];
  ro.textContent = `V = ${{p.v.toFixed(3)}} V   J = ${{p.j.toExponential(3)}} A/cm²   跨越数 = ${{p.n_cross}}`;
}});
svg1.addEventListener('mouseleave', () => {{ xhair.setAttribute('visibility', 'hidden'); }});

// ---- density profile panel ----
const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs) {{
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  return e;
}}
function drawProfile(i) {{
  const P = PROFILES[i];
  const svg = document.getElementById('prof');
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  const W = 940, H = 320, L = 64, T = 14, w = W - L - 16, h = H - T - 34;
  const x0 = Math.min(...P.x_m), x1 = Math.max(...P.x_m);
  const all = P.log_n.concat(P.log_p);
  const y0 = Math.floor(Math.min(...all)) - 0.5, y1 = Math.ceil(Math.max(...all)) + 0.5;
  const sx = x => L + (x - x0) / (x1 - x0) * w;
  const sy = y => T + (y1 - y) / (y1 - y0) * h;
  for (let k = Math.ceil(y0); k <= y1; k++) {{
    svg.appendChild(el('line', {{x1: L, y1: sy(k), x2: L + w, y2: sy(k), stroke: 'var(--grid)'}}));
    const t = el('text', {{x: L - 6, y: sy(k) + 4, 'text-anchor': 'end'}});
    t.textContent = '10'; const ts = el('tspan', {{dy: -4, 'font-size': 8}}); ts.textContent = k;
    t.appendChild(ts); svg.appendChild(t);
  }}
  const xr = x1 - x0;
  for (let f = 0; f <= 5; f++) {{
    const xv = x0 + xr * f / 5;
    svg.appendChild(el('line', {{x1: sx(xv), y1: T, x2: sx(xv), y2: T + h, stroke: 'var(--grid)'}}));
    const t = el('text', {{x: sx(xv), y: T + h + 16, 'text-anchor': 'middle'}});
    t.textContent = (xv * 1e6).toPrecision(3); svg.appendChild(t);
  }}
  svg.appendChild(el('rect', {{x: L, y: T, width: w, height: h, fill: 'none', stroke: 'var(--axis)'}}));
  const tx = el('text', {{x: L + w / 2, y: H - 2, 'text-anchor': 'middle', 'font-weight': 600}});
  tx.textContent = 'x [µm]'; svg.appendChild(tx);
  const ty = el('text', {{x: 14, y: T + h / 2, 'text-anchor': 'middle',
    transform: `rotate(-90 14 ${{T + h / 2}})`, 'font-weight': 600}});
  ty.textContent = '密度 [m⁻³]（对数）'; svg.appendChild(ty);
  function line(arr, color) {{
    const pts = P.x_m.map((x, i) => sx(x).toFixed(1) + ',' + sy(arr[i]).toFixed(1)).join(' ');
    svg.appendChild(el('polyline', {{points: pts, fill: 'none', stroke: color, 'stroke-width': 2}}));
  }}
  line(P.log_n, 'var(--series-1)');
  line(P.log_p, 'var(--series-2)');
  // decade-crossing markers
  P.crossings.forEach(c => {{
    const color = c.carrier === 'electron' ? 'var(--series-1)' : 'var(--series-2)';
    const mk = el('polygon', {{
      points: `0,-5 4.3,2.5 -4.3,2.5`,
      transform: `translate(${{sx(c.x_m).toFixed(1)}} ${{sy(c.decade).toFixed(1)}})` +
        (c.direction === 'falling' ? ' rotate(180)' : ''),
      fill: color, stroke: 'var(--surface-1)', 'stroke-width': 1.5}});
    const tt = el('title', {{}});
    tt.textContent = `${{c.carrier}} 跨越 10^${{c.decade}} @ x=${{(c.x_m * 1e9).toFixed(2)}} nm (${{c.direction}})`;
    mk.appendChild(tt); svg.appendChild(mk);
  }});
  document.getElementById('ro2').textContent =
    `V = ${{P.v.toFixed(3)}} V — ${{P.crossings.length}} 个量级跨越位置`;
}}
const sel = document.getElementById('sel');
sel.addEventListener('change', () => drawProfile(parseInt(sel.value)));
drawProfile(0);
</script>
</div></body></html>"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(body)
