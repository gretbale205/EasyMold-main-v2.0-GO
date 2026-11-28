# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Automatic Mold Assembly Graph, BOM CSV & Visual HTML Assembly Guide (v2.8.0).

Builds a real geometric mating adjacency graph across all mold pieces, computes
a logical bottom-up assembly sequence (and reverse disassembly sequence), and
exports:
  - `montaj_kilavuzu.html` (visual Turkish step-by-step assembly guide)
  - `parca_listesi_bom.csv` (Excel-ready BOM table)
  - `assembly_graph.json` (structured graph & BOM metadata)
"""
import bmesh
import csv
import html
import json
import os
from typing import Any, Dict, List, Optional

from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import (
    auto_mold_orchestrator as amo,
    mold_qa_validator as mqa,
    utils,
)


def _piece_code(idx: int, is_core: bool) -> str:
    """Return a globally unique piece code (A1..Z9, then P100+ for very large molds)."""
    if is_core:
        return f"CORE{idx:02d}"
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    g = (idx - 1) // 9
    if g < len(letters):
        return f"{letters[g]}{((idx - 1) % 9) + 1}"
    return f"P{idx:03d}"


def _build_piece_bvh(obj: Any) -> Optional[BVHTree]:
    try:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.transform(amo._true_matrix_world(obj))
        tree = BVHTree.FromBMesh(bm)
        bm.free()
        return tree
    except Exception:
        return None


def _measure_bvh_contact_mm2(obj_a: Any, bvh_b: Optional[BVHTree], tol_mm: float = 1.5) -> float:
    """Compute real surface-to-surface contact area (mm²) by checking all significant faces of `obj_a` against `bvh_b`."""
    if bvh_b is None or obj_a is None or getattr(obj_a, "data", None) is None:
        return 0.0
    mw = amo._true_matrix_world(obj_a)
    polys = obj_a.data.polygons
    n_p = len(polys)
    if n_p == 0:
        return 0.0
    step = max(1, n_p // 600)
    area_hit = 0.0
    for i, p in enumerate(polys):
        # Always check large seam polygons (>= 5 mm²); stride tiny tessellation triangles for speed
        is_large = (p.area >= 5.0)
        if not is_large and (i % step != 0):
            continue
        wc = mw @ p.center
        loc, _nrm, _idx, dist = bvh_b.find_nearest(wc)
        if loc is not None and dist <= tol_mm:
            area_hit += float(p.area) * (1.0 if is_large else float(step))
    return round(area_hit, 1)


def _render_step_svg(nodes: List[Dict[str, Any]], active_step: int, g_lo: Vector, g_hi: Vector) -> str:
    """Render a crisp orthographic Front (X-Z) + Top (X-Y) SVG assembly illustration for `active_step`."""
    w, h = 420, 150
    span_x = max(1.0, g_hi.x - g_lo.x)
    span_y = max(1.0, g_hi.y - g_lo.y)
    span_z = max(1.0, g_hi.z - g_lo.z)
    pad = 14.0
    panel_w = 185.0
    panel_h = 116.0

    def _map_xz(x0, z0, x1, z1):
        sc = min(panel_w / span_x, panel_h / span_z)
        rx = pad + (x0 - g_lo.x) * sc
        ry = pad + (g_hi.z - z1) * sc
        return rx, ry, max(2.0, (x1 - x0) * sc), max(2.0, (z1 - z0) * sc)

    def _map_xy(x0, y0, x1, y1):
        sc = min(panel_w / span_x, panel_h / span_y)
        rx = 215.0 + (x0 - g_lo.x) * sc
        ry = pad + (g_hi.y - y1) * sc
        return rx, ry, max(2.0, (x1 - x0) * sc), max(2.0, (y1 - y0) * sc)

    rects = []
    for n in nodes:
        if n["step"] > active_step:
            continue
        is_cur = (n["step"] == active_step)
        fill = "#2563eb" if is_cur else "#cbd5e1"
        stroke = "#1e3a8a" if is_cur else "#64748b"
        sw = "2" if is_cur else "1"
        lo = n["aabb_min"]
        hi = n["aabb_max"]
        rx, ry, rw, rh = _map_xz(lo[0], lo[2], hi[0], hi[2])
        rects.append(f"<rect x='{rx:.1f}' y='{ry:.1f}' width='{rw:.1f}' height='{rh:.1f}' fill='{fill}' fill-opacity='0.82' stroke='{stroke}' stroke-width='{sw}' rx='2'/>")
        if is_cur:
            rects.append(f"<text x='{rx + rw * 0.5:.1f}' y='{ry + rh * 0.5 + 4:.1f}' text-anchor='middle' font-size='10' font-weight='bold' fill='#fff'>{html.escape(n['code'])}</text>")
        tx, ty, tw, th = _map_xy(lo[0], lo[1], hi[0], hi[1])
        rects.append(f"<rect x='{tx:.1f}' y='{ty:.1f}' width='{tw:.1f}' height='{th:.1f}' fill='{fill}' fill-opacity='0.82' stroke='{stroke}' stroke-width='{sw}' rx='2'/>")
        if is_cur:
            rects.append(f"<text x='{tx + tw * 0.5:.1f}' y='{ty + th * 0.5 + 4:.1f}' text-anchor='middle' font-size='10' font-weight='bold' fill='#fff'>{html.escape(n['code'])}</text>")

    return (
        f"<svg viewBox='0 0 {w} {h}' width='{w}' height='{h}' xmlns='http://www.w3.org/2000/svg' "
        f"style='background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px'>"
        f"<text x='14' y='11' font-size='10' fill='#475569'>Ön Görünüm (X-Z)</text>"
        f"<text x='215' y='11' font-size='10' fill='#475569'>Üst Görünüm (X-Y)</text>"
        f"{''.join(rects)}</svg>"
    )


def build_assembly_graph(coll: Any, source: Any = None) -> Dict[str, Any]:
    """Compute unique piece IDs (A1..), REAL BVH contact-surface adjacency, cut history, dependencies & BOM."""
    if coll is None:
        return {"ok": False, "pieces": [], "edges": [], "steps": [], "summary_tr": "Aktif kalıp koleksiyonu yok."}

    raw_pieces = sorted(amo.get_group_pieces(coll), key=lambda o: (round(amo._aabb_world(o)[0].z, 1), round(amo._aabb_world(o)[0].x, 1), round(amo._aabb_world(o)[0].y, 1)))
    nodes: List[Dict[str, Any]] = []
    aabbs = []
    bvhs = []
    for idx, p in enumerate(raw_pieces, 1):
        is_core = (p.get("easymold_obj_role") == "CORE" or p.name.startswith("EM_AutoMold_Core_"))
        code = _piece_code(idx, is_core)
        p["easymold_piece_code"] = code
        lo, hi = amo._aabb_world(p)
        sz = hi - lo
        vol_cm3 = round(max(0.0, float(utils.mesh_volume(p.data))) / 1000.0, 2)
        aabbs.append((code, p, lo, hi))
        bvhs.append(_build_piece_bvh(p) if len(raw_pieces) <= 80 else None)
        nodes.append({
            "step": idx,
            "code": code,
            "name": p.name,
            "role": "MAÇA" if is_core else "ANA PARÇA",
            "dims_mm": [round(sz.x, 1), round(sz.y, 1), round(sz.z, 1)],
            "aabb_min": [round(lo.x, 2), round(lo.y, 2), round(lo.z, 2)],
            "aabb_max": [round(hi.x, 2), round(hi.y, 2), round(hi.z, 2)],
            "volume_cm3": vol_cm3,
            "center_z": round((lo.z + hi.z) * 0.5, 1),
            "neighbors": [],
            "depends_on": [],
        })

    # Discover mating edges using AABB pre-filter + REAL BVH face-to-face contact area!
    node_map = {n["code"]: n for n in nodes}
    edges: List[Dict[str, Any]] = []
    axes_n = ("X", "Y", "Z")
    for i in range(len(aabbs)):
        ca, pa, loa, hia = aabbs[i]
        for j in range(i + 1, len(aabbs)):
            cb, pb, lob, hib = aabbs[j]
            for ax_i in range(3):
                u_i, v_i = [k for k in (0, 1, 2) if k != ax_i]
                g1 = lob[ax_i] - hia[ax_i]
                g2 = loa[ax_i] - hib[ax_i]
                if not ((-8.5 <= g1 <= 1.5) or (-8.5 <= g2 <= 1.5)):
                    continue
                ou = min(hia[u_i], hib[u_i]) - max(loa[u_i], lob[u_i])
                ov = min(hia[v_i], hib[v_i]) - max(loa[v_i], lob[v_i])
                if ou >= 6.0 and ov >= 6.0:
                    real_area = _measure_bvh_contact_mm2(pa, bvhs[j]) if bvhs[j] is not None else round(ou * ov, 1)
                    if bvhs[j] is not None and real_area < 4.0:
                        continue  # Not actually touching in 3D surface geometry!
                    edges.append({
                        "a": ca,
                        "b": cb,
                        "axis": axes_n[ax_i],
                        "area_mm2": real_area if real_area > 0.0 else round(ou * ov, 1),
                        "contact_verified": bvhs[j] is not None,
                    })
                    node_map[ca]["neighbors"].append(cb)
                    node_map[cb]["neighbors"].append(ca)
                    # Dependency: higher-step piece depends on already-placed neighbor
                    if node_map[cb]["step"] > node_map[ca]["step"]:
                        node_map[cb]["depends_on"].append(ca)
                    else:
                        node_map[ca]["depends_on"].append(cb)
                    break

    cut_history = []
    try:
        cut_history = json.loads(str(coll.get("easymold_cut_history", "[]")))
    except Exception:
        cut_history = []

    bolts = [o for o in coll.objects if o.name.startswith("EM_Bolt_")]
    pins = [o for o in coll.objects if o.name.startswith("EM_Pin_") and "_Male" in o.name]
    nuts = [o for o in coll.objects if o.name.startswith("EM_Nut_")]
    vents = [o for o in coll.objects if o.name.startswith("EM_Vent_")]
    seals = [o for o in coll.objects if o.name.startswith("EM_Seal_")]

    steps: List[Dict[str, Any]] = []
    for n in nodes:
        dep_txt = ", ".join(n["depends_on"][:6]) if n["depends_on"] else "Taban / Başlangıç"
        action = (
            f"{n['code']} ({n['name']}) parçasını yerleştirin; dayandığı/bağlandığı parçalar: {dep_txt}."
            if n["step"] > 1
            else f"Ana taban parçası {n['code']} ({n['name']}) düz zemine yerleştirin."
        )
        steps.append({
            "step": n["step"],
            "code": n["code"],
            "name": n["name"],
            "neighbors": n["neighbors"],
            "depends_on": n["depends_on"],
            "instruction_tr": action,
        })

    return {
        "ok": True,
        "source_name": source.name if source is not None else str(coll.get("easymold_source_name", coll.name)),
        "collection": coll.name,
        "piece_count": len(nodes),
        "seam_count": len(edges),
        "cut_history": cut_history,
        "hardware_bom": {
            "bolts": len(bolts),
            "pin_pairs": len(pins),
            "hex_nuts": len(nuts),
            "air_vents": len(vents),
            "sealing_grooves": len(seals),
        },
        "pieces": nodes,
        "edges": edges,
        "steps": steps,
        "disassembly_order": [n["code"] for n in reversed(nodes)],
        "summary_tr": f"Gerçek temaslı montaj grafiği hazır: {len(nodes)} parça, {len(edges)} doğrulanmış birleşim, {len(steps)} montaj adımı.",
    }


def export_assembly_guide(
    coll: Any,
    out_dir: str,
    *,
    source: Any = None,
    props: Any = None,
) -> Dict[str, Any]:
    """Write `montaj_kilavuzu.html`, `parca_listesi_bom.csv`, and `assembly_graph.json` to `out_dir`."""
    graph = build_assembly_graph(coll, source=source)
    if not graph.get("ok"):
        return graph

    os.makedirs(out_dir, exist_ok=True)
    qa = mqa.run_independent_mold_qa(source, coll, props) if source is not None else None
    bambu = qa.bambu_a1_estimate if qa is not None else {}

    json_path = os.path.join(out_dir, "assembly_graph.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(graph, jf, indent=2, ensure_ascii=False)

    csv_path = os.path.join(out_dir, "parca_listesi_bom.csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as cf:
        w = csv.writer(cf)
        w.writerow(["Adım", "Parça Kodu", "Parça Adı", "Tür", "X (mm)", "Y (mm)", "Z (mm)", "Hacim (cm3)", "Komşu Parçalar"])
        for p in graph["pieces"]:
            w.writerow([p["step"], p["code"], p["name"], p["role"], p["dims_mm"][0], p["dims_mm"][1], p["dims_mm"][2], p["volume_cm3"], " ".join(p["neighbors"])])

    bom = graph["hardware_bom"]
    g_lo = Vector((
        min(n["aabb_min"][0] for n in graph["pieces"]),
        min(n["aabb_min"][1] for n in graph["pieces"]),
        min(n["aabb_min"][2] for n in graph["pieces"]),
    )) if graph["pieces"] else Vector((0, 0, 0))
    g_hi = Vector((
        max(n["aabb_max"][0] for n in graph["pieces"]),
        max(n["aabb_max"][1] for n in graph["pieces"]),
        max(n["aabb_max"][2] for n in graph["pieces"]),
    )) if graph["pieces"] else Vector((1, 1, 1))

    rows_html = []
    for st in graph["steps"]:
        n = next(x for x in graph["pieces"] if x["code"] == st["code"])
        step_svg = _render_step_svg(graph["pieces"], st["step"], g_lo, g_hi) if len(graph["pieces"]) <= 60 else ""
        rows_html.append(
            f"<tr><td><b>#{st['step']}</b></td><td><span class='badge'>{html.escape(st['code'])}</span></td>"
            f"<td>{html.escape(st['name'])}<br><small>{n['dims_mm'][0]}×{n['dims_mm'][1]}×{n['dims_mm'][2]} mm | {n['volume_cm3']} cm³</small></td>"
            f"<td>{html.escape(', '.join(st.get('depends_on', st['neighbors'])) or 'Taban')}</td>"
            f"<td>{html.escape(st['instruction_tr'])}<div style='margin-top:6px'>{step_svg}</div></td></tr>"
        )

    edge_badges = " ".join(
        f"<span class='edge'>{html.escape(e['a'])} ↔ {html.escape(e['b'])} ({e['axis']})</span>"
        for e in graph["edges"][:80]
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>EasyMold Montaj Kılavuzu — {html.escape(graph['source_name'])}</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;max-width:1050px;margin:24px auto;padding:0 16px;color:#1e293b;background:#f8fafc}}
h1,h2{{color:#0f172a}} .card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:16px;margin-bottom:16px}}
table{{width:100%;border-collapse:collapse;font-size:14px}} th,td{{border-bottom:1px solid #e2e8f0;padding:8px;text-align:left}}
th{{background:#f1f5f9}} .badge{{background:#2563eb;color:#fff;padding:2px 8px;border-radius:6px;font-weight:600}}
.edge{{display:inline-block;background:#e0f2fe;color:#0369a1;padding:3px 8px;margin:3px;border-radius:6px;font-size:12px}}
.kpi{{display:inline-block;margin-right:18px;font-size:14px}}
</style></head><body>
<h1>EasyMold Montaj ve Üretim Kılavuzu — {html.escape(graph['source_name'])}</h1>
<div class="card">
  <span class="kpi"><b>Parça:</b> {graph['piece_count']}</span>
  <span class="kpi"><b>Birleşim:</b> {graph['seam_count']}</span>
  <span class="kpi"><b>Cıvata:</b> {bom['bolts']}</span>
  <span class="kpi"><b>Pim Çifti:</b> {bom['pin_pairs']}</span>
  <span class="kpi"><b>Somun Yuvası:</b> {bom['hex_nuts']}</span>
  <span class="kpi"><b>Hava Kanalı:</b> {bom['air_vents']}</span>
  <span class="kpi"><b>Bambu A1 Tahmin:</b> ~{bambu.get('estimated_filament_g', 0)} g / ~{bambu.get('estimated_print_minutes', 0)} dk</span>
</div>
<div class="card"><h2>1. Adım Adım Montaj Sırası (Alttan Üste)</h2>
<table><thead><tr><th>Adım</th><th>Kod</th><th>Parça & Ölçü</th><th>Bağımlılıklar</th><th>Talimat & Şematik Görünüm</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table></div>
<div class="card"><h2>2. Birleşim İlişkileri Grafiği</h2><div>{edge_badges or 'Tek parça'}</div></div>
<div class="card"><h2>3. Söküm Sırası (Döküm Sonrası)</h2>
<p>Önce boydan boya sabitleme cıvatalarını çıkarın, ardından şu ters sırayla ayırın: <b>{' → '.join(graph['disassembly_order'])}</b></p></div>
</body></html>"""

    html_path = os.path.join(out_dir, "montaj_kilavuzu.html")
    with open(html_path, "w", encoding="utf-8") as hf:
        hf.write(html_doc)

    return {
        "ok": True,
        "html_path": html_path,
        "csv_path": csv_path,
        "json_path": json_path,
        "piece_count": graph["piece_count"],
        "seam_count": graph["seam_count"],
        "summary_tr": f"Montaj kılavuzu hazır ({graph['piece_count']} parça, {graph['seam_count']} birleşim) -> {html_path}",
    }
