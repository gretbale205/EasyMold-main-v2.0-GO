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
import csv
import html
import json
import os
from typing import Any, Dict, List, Optional

from mathutils import Vector

from . import (
    auto_mold_orchestrator as amo,
    mold_qa_validator as mqa,
    utils,
)


def build_assembly_graph(coll: Any, source: Any = None) -> Dict[str, Any]:
    """Compute piece IDs (A1..), mating adjacency pairs, bottom-up assembly order, and hardware BOM."""
    if coll is None:
        return {"ok": False, "pieces": [], "edges": [], "steps": [], "summary_tr": "Aktif kalıp koleksiyonu yok."}

    raw_pieces = sorted(amo.get_group_pieces(coll), key=lambda o: (round(amo._aabb_world(o)[0].z, 1), round(amo._aabb_world(o)[0].x, 1), round(amo._aabb_world(o)[0].y, 1)))
    letters = "ABCDEFGH"
    nodes: List[Dict[str, Any]] = []
    aabbs = []
    for idx, p in enumerate(raw_pieces, 1):
        is_core = (p.get("easymold_obj_role") == "CORE" or p.name.startswith("EM_AutoMold_Core_"))
        code = f"CORE{idx:02d}" if is_core else f"{letters[((idx - 1) // 9) % len(letters)]}{((idx - 1) % 9) + 1}"
        p["easymold_piece_code"] = code
        lo, hi = amo._aabb_world(p)
        sz = hi - lo
        vol_cm3 = round(max(0.0, float(utils.mesh_volume(p.data))) / 1000.0, 2)
        aabbs.append((code, p, lo, hi))
        nodes.append({
            "step": idx,
            "code": code,
            "name": p.name,
            "role": "MAÇA" if is_core else "ANA PARÇA",
            "dims_mm": [round(sz.x, 1), round(sz.y, 1), round(sz.z, 1)],
            "volume_cm3": vol_cm3,
            "center_z": round((lo.z + hi.z) * 0.5, 1),
            "neighbors": [],
        })

    # Discover all touching mating edges (A1 <-> A2 along X/Y/Z)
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
                if not ((-4.5 <= g1 <= 1.5) or (-4.5 <= g2 <= 1.5)):
                    continue
                ou = min(hia[u_i], hib[u_i]) - max(loa[u_i], lob[u_i])
                ov = min(hia[v_i], hib[v_i]) - max(loa[v_i], lob[v_i])
                if ou >= 6.0 and ov >= 6.0:
                    edges.append({"a": ca, "b": cb, "axis": axes_n[ax_i], "area_mm2": round(ou * ov, 1)})
                    node_map[ca]["neighbors"].append(cb)
                    node_map[cb]["neighbors"].append(ca)
                    break

    bolts = [o for o in coll.objects if o.name.startswith("EM_Bolt_")]
    pins = [o for o in coll.objects if o.name.startswith("EM_Pin_") and "_Male" in o.name]
    nuts = [o for o in coll.objects if o.name.startswith("EM_Nut_")]
    vents = [o for o in coll.objects if o.name.startswith("EM_Vent_")]
    seals = [o for o in coll.objects if o.name.startswith("EM_Seal_")]

    steps: List[Dict[str, Any]] = []
    for n in nodes:
        nbr_txt = ", ".join(n["neighbors"][:6]) if n["neighbors"] else "Taban / Bağımsız"
        action = (
            f"{n['code']} ({n['name']}) parçasını yerleştirin; komşu birleşimler: {nbr_txt}."
            if n["step"] > 1
            else f"Ana taban parçası {n['code']} ({n['name']}) düz zemine yerleştirin."
        )
        steps.append({"step": n["step"], "code": n["code"], "name": n["name"], "neighbors": n["neighbors"], "instruction_tr": action})

    return {
        "ok": True,
        "source_name": source.name if source is not None else str(coll.get("easymold_source_name", coll.name)),
        "collection": coll.name,
        "piece_count": len(nodes),
        "seam_count": len(edges),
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
        "summary_tr": f"Montaj grafiği hazır: {len(nodes)} parça, {len(edges)} birleşim ilişkisi, {len(steps)} montaj adımı.",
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
    rows_html = []
    for st in graph["steps"]:
        n = next(x for x in graph["pieces"] if x["code"] == st["code"])
        rows_html.append(
            f"<tr><td><b>#{st['step']}</b></td><td><span class='badge'>{html.escape(st['code'])}</span></td>"
            f"<td>{html.escape(st['name'])}</td><td>{n['dims_mm'][0]}×{n['dims_mm'][1]}×{n['dims_mm'][2]} mm</td>"
            f"<td>{html.escape(', '.join(st['neighbors']) or '-')}</td>"
            f"<td>{html.escape(st['instruction_tr'])}</td></tr>"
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
<table><thead><tr><th>Adım</th><th>Kod</th><th>Parça</th><th>Ölçü</th><th>Komşular</th><th>Talimat</th></tr></thead>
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
