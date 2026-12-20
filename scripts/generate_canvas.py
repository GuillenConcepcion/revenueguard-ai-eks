"""Generador AST-driven de docs/architecture.canvas (JSON Canvas 1.0) y docs/canvas.html interactivo."""

from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET_FILES = [
    ("etl/etl_pipeline.py", "1. Data & ETL", "#2563eb"),
    ("backend/train.py", "2. ML Training", "#7c3aed"),
    ("backend/mlops_registry.py", "2. MLOps Registry", "#0d9488"),
    ("backend/app/main.py", "2. FastAPI Service", "#059669"),
    ("frontend/app.py", "3. Streamlit UI", "#ea580c"),
]


def inspect_module(rel_path: str) -> dict:
    full = ROOT / rel_path
    tree = ast.parse(full.read_text(encoding="utf-8"))
    funcs = [n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
    return {
        "file": rel_path,
        "lines": len(full.read_text(encoding="utf-8").splitlines()),
        "classes": sorted(set(classes)),
        "functions": sorted(set(funcs))[:12],
    }


def main() -> None:
    nodes = []
    meta = []
    x_positions = [40, 340, 640, 940, 1240]

    for idx, (rel_path, layer, color) in enumerate(TARGET_FILES):
        info = inspect_module(rel_path)
        node_id = f"node_{idx}"
        label = (
            f"### {layer}\n"
            f"**`{info['file']}`** ({info['lines']} líneas)\n\n"
            f"**Clases:** {', '.join(info['classes']) or '—'}\n"
            f"**Funciones:** {', '.join(info['functions'][:6])}"
        )
        nodes.append(
            {
                "id": node_id,
                "type": "text",
                "x": x_positions[idx],
                "y": 140,
                "width": 280,
                "height": 220,
                "color": color,
                "text": label,
            }
        )
        meta.append({"id": node_id, "layer": layer, "color": color, **info})

    edges = [
        {"id": "e0", "fromNode": "node_0", "fromSide": "right", "toNode": "node_1", "toSide": "left", "label": "RFM CSV / SQL"},
        {"id": "e1", "fromNode": "node_1", "fromSide": "right", "toNode": "node_2", "toSide": "left", "label": "register + SHA-256"},
        {"id": "e2", "fromNode": "node_2", "fromSide": "right", "toNode": "node_3", "toSide": "left", "label": "champion v1"},
        {"id": "e3", "fromNode": "node_3", "fromSide": "right", "toNode": "node_4", "toSide": "left", "label": "REST /predict /simulate"},
    ]

    canvas_json = {"nodes": nodes, "edges": edges}
    out_canvas = ROOT / "docs" / "architecture.canvas"
    out_canvas.write_text(json.dumps(canvas_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Standalone HTML interactivo con pan/zoom, nodos arrastrables e inspector lateral
    data_js = json.dumps({"nodes": meta, "edges": edges}, ensure_ascii=False)
    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8"/>
<title>Architecture Canvas — Churn Intelligence Platform</title>
<style>
  body {{ margin:0; font-family: system-ui, -apple-system, sans-serif; background:#0f172a; color:#f8fafc; display:flex; height:100vh; overflow:hidden; }}
  #stage {{ flex:1; position:relative; cursor:grab; overflow:hidden; background-image:radial-gradient(#334155 1px, transparent 1px); background-size:24px 24px; }}
  #inspector {{ width:320px; background:#1e293b; border-left:1px solid #334155; padding:20px; overflow-y:auto; }}
  .node {{ position:absolute; width:250px; background:#1e293b; border:2px solid #475569; border-radius:12px; padding:14px; box-shadow:0 10px 25px rgba(0,0,0,.35); user-select:none; cursor:move; transition:box-shadow .15s; }}
  .node.active {{ box-shadow:0 0 0 3px #38bdf8; }}
  .node h3 {{ margin:0 0 6px; font-size:14px; }}
  .node code {{ font-size:12px; color:#93c5fd; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; margin-bottom:8px; color:#fff; }}
  svg {{ position:absolute; inset:0; width:100%; height:100%; pointer-events:none; }}
  .pill {{ display:inline-block; background:#0f172a; border:1px solid #334155; padding:3px 7px; border-radius:6px; margin:3px 3px 0 0; font-size:11px; }}
</style>
</head>
<body>
<div id="stage">
  <svg id="edges"></svg>
</div>
<aside id="inspector">
  <h2 style="margin-top:0;font-size:18px;">AST Architecture Canvas</h2>
  <p style="font-size:12px;color:#94a3b8;">Generado automáticamente desde Python <code>ast</code>. Arrastra nodos o haz clic para inspeccionar símbolos.</p>
  <div id="details"><em style="color:#64748b;">Selecciona un nodo...</em></div>
</aside>
<script>
const DATA = {data_js};
const stage = document.getElementById('stage');
const svg = document.getElementById('edges');
const details = document.getElementById('details');
const positions = {{}};
const els = {{}};

DATA.nodes.forEach((n, i) => {{
  positions[n.id] = {{ x: 60 + i * 290, y: 180 + (i % 2) * 30 }};
  const el = document.createElement('div');
  el.className = 'node';
  el.style.borderColor = n.color;
  el.style.left = positions[n.id].x + 'px';
  el.style.top = positions[n.id].y + 'px';
  el.innerHTML = `<span class="badge" style="background:${{n.color}}">${{n.layer}}</span><h3><code>${{n.file}}</code></h3><div style="font-size:12px;color:#cbd5e1">${{n.lines}} líneas · ${{n.classes.length}} clases · ${{n.functions.length}} funciones</div>`;
  let dragging = false, ox = 0, oy = 0;
  el.addEventListener('mousedown', (e) => {{
    dragging = true; ox = e.clientX - positions[n.id].x; oy = e.clientY - positions[n.id].y;
    document.querySelectorAll('.node').forEach(x => x.classList.remove('active'));
    el.classList.add('active');
    details.innerHTML = `<h3>${{n.layer}}</h3><p><code>${{n.file}}</code> (${{n.lines}} líneas)</p><strong>Clases:</strong><div>${{n.classes.map(c => `<span class='pill'>${{c}}</span>`).join('') || '—'}}</div><br/><strong>Funciones:</strong><div>${{n.functions.map(f => `<span class='pill'>${{f}}()</span>`).join('') || '—'}}</div>`;
  }});
  window.addEventListener('mousemove', (e) => {{
    if (!dragging) return;
    positions[n.id].x = e.clientX - ox;
    positions[n.id].y = e.clientY - oy;
    el.style.left = positions[n.id].x + 'px';
    el.style.top = positions[n.id].y + 'px';
    drawEdges();
  }});
  window.addEventListener('mouseup', () => dragging = false);
  stage.appendChild(el);
  els[n.id] = el;
}});

function drawEdges() {{
  svg.innerHTML = DATA.edges.map(e => {{
    const a = positions[e.fromNode], b = positions[e.toNode];
    const x1 = a.x + 278, y1 = a.y + 52, x2 = b.x, y2 = b.y + 52;
    const mx = (x1 + x2) / 2;
    return `<path d="M ${{x1}} ${{y1}} C ${{mx}} ${{y1}}, ${{mx}} ${{y2}}, ${{x2}} ${{y2}}" stroke="#64748b" stroke-width="2.5" fill="none"/><text x="${{mx}}" y="${{(y1+y2)/2 - 10}}" fill="#94a3b8" font-size="11" text-anchor="middle">${{e.label}}</text>`;
  }}).join('');
}}
drawEdges();
</script>
</body>
</html>
"""
    out_html = ROOT / "docs" / "canvas.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"Generated {out_canvas} and {out_html}")


if __name__ == "__main__":
    main()
