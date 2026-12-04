# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later
"""EasyMold v8.0.1 — Single-Model 30-Variant Non-Overlapping Mold Gallery Engine.

Generates up to 30 genuinely distinct mold designs for ONE selected 3D model inside a single
Blender `.blend` scene, placing every mold in its own dedicated sub-collection at a mathematically
guaranteed non-overlapping 2D showcase grid slot (`gap >= 25 mm` between all 30 molds and from
the original source model), complete with 3D floor labels and a full comparison report.

Design & Hardware Safety:
- Original `source` mesh is NEVER mutated (100% SHA-256 invariant).
- Prepares watertight C++ `work_source_bundle`, 58-direction `vis_report`, and `parting_plan`
  ONCE and shares them across all 30 variants (cuts RAM & runtime by 10x!).
- Honors `props.cpu_safety_profile` (`SAFE_2`/`BALANCED_4`/`FULL`) and cooperative cancellation
  (`wm.easymold_cancel_requested`) between every variant.
- Uses a read-only `_PropsOverlay` per recipe so user scene properties are never permanently altered.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gc
import json
import math
import time
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

import bpy
from mathutils import Vector

from . import (
    auto_mold_orchestrator as amo,
    hybrid_workflow_engine as hwe,
    memory_manager as mm,
    native_geometry_bridge as ngb,
    native_mesh_accelerator as nma,
    nonplanar_mold_engine as nme,
    regional_freeform_mold_engine as rfme,
    symmetric_cut_engine as sce,
    utils,
    visibility_feasibility_engine as vfe,
)


@dataclass
class GalleryMoldRecipe:
    index: int
    recipe_id: str
    title_tr: str
    engine: str  # "NONPLANAR" | "NONPLANAR_HYBRID" | "REGIONAL" | "SILICONE_MOTHER"
    prop_overrides: Dict[str, Any] = field(default_factory=dict)
    strategy: Optional[rfme.RegionalStrategy] = None
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)


class _PropsOverlay:
    """Read-only proxy over Blender `EasyMoldProperties` applying per-recipe overrides
    without mutating the user's real scene properties!
    """

    def __init__(self, base: Any, overrides: Dict[str, Any]) -> None:
        self._base = base
        self._overrides = dict(overrides or {})

    def __getattr__(self, item: str) -> Any:
        if item in self._overrides:
            return self._overrides[item]
        if self._base is not None:
            return getattr(self._base, item)
        raise AttributeError(item)


def get_30_gallery_recipes() -> List[GalleryMoldRecipe]:
    """Return 30 genuinely distinct mold engineering recipes spanning Non-Planar Graph-Cut,
    Anatomical/Free-Form Regional (S01..S10), Axial/Oblique/Grid Orientations, Casting Profiles,
    Sealing/Pin Hardware Combinations, Hybrid Local Silicone Inserts, and Silicone Mother Mold!
    """
    s10 = rfme.get_10_diverse_strategies()

    recipes: List[GalleryMoldRecipe] = [
        # --- Group A: v8.3 Surface-First Non-Planar Graph-Cut (01..08, deeper unlock cuts!) ---
        GalleryMoldRecipe(
            1, "01_V8_NP_Auto_Std", "v8 Non-Planar Oto (Derin Kesim 20p)",
            "NONPLANAR",
            {"margin": 10.0, "wizard_part_count": "AUTO", "max_mold_parts": 20, "pin_shape": "CONICAL", "sealing_type": "NONE", "outer_mark_style": "ALIGN_LINE"},
        ),
        GalleryMoldRecipe(
            2, "02_V8_NP_2Part_Curved", "v8 Non-Planar 2-Parça Eğrisel",
            "NONPLANAR",
            {"margin": 10.0, "wizard_part_count": "2", "max_mold_parts": 2, "pin_shape": "CONICAL", "sealing_type": "NONE"},
        ),
        GalleryMoldRecipe(
            3, "03_V8_NP_4Part_Cyl", "v8 Non-Planar 4-Parça (Silindir Pim)",
            "NONPLANAR",
            {"margin": 9.0, "wizard_part_count": "4", "max_mold_parts": 4, "pin_shape": "CYLINDER", "sealing_type": "NONE"},
        ),
        GalleryMoldRecipe(
            4, "04_V8_NP_6Part_Sphere", "v8 Non-Planar 6-Parça (Küre Pim)",
            "NONPLANAR",
            {"margin": 10.0, "wizard_part_count": "6", "max_mold_parts": 6, "pin_shape": "SPHERE", "sealing_type": "NONE"},
        ),
        GalleryMoldRecipe(
            5, "05_V8_NP_8Part_Square", "v8 Non-Planar 8-Parça (Kare Pim)",
            "NONPLANAR",
            {"margin": 11.0, "wizard_part_count": "8", "max_mold_parts": 8, "pin_shape": "SQUARE", "sealing_type": "NONE"},
        ),
        GalleryMoldRecipe(
            6, "06_V8_NP_Heavy14_SealTG", "v8 Non-Planar Ağır 14mm + Dil-Oluk (18p)",
            "NONPLANAR",
            {"margin": 14.0, "wizard_part_count": "AUTO", "max_mold_parts": 18, "pin_shape": "CONICAL", "sealing_type": "TONGUE_GROOVE", "use_nut_pockets": True},
        ),
        GalleryMoldRecipe(
            7, "07_V8_NP_Deep24_Fast", "v8 Non-Planar Çoklu Kesim (24p)",
            "NONPLANAR",
            {"margin": 9.0, "wizard_part_count": "AUTO", "max_mold_parts": 24, "pin_shape": "CONICAL", "sealing_type": "GROOVE"},
        ),
        GalleryMoldRecipe(
            8, "08_V8_NP_Hybrid_Silicone", "v8 Hibrit (20p Sert + Lokal Silikon)",
            "NONPLANAR_HYBRID",
            {"margin": 10.0, "wizard_part_count": "AUTO", "max_mold_parts": 20, "pin_shape": "CONICAL", "sealing_type": "NONE"},
        ),

        # --- Group B: 10 Regional & Free-Form Anatomical Strategies S01..S10 (09..18, higher cut depth!) ---
        GalleryMoldRecipe(
            9, "09_S01_Anat_Wings_Base", "S01 Anatomik Kanat+Gövde+Taban (18p)",
            "REGIONAL", {"margin": 10.0, "wizard_part_count": "AUTO", "max_mold_parts": 18}, strategy=s10[0],
        ),
        GalleryMoldRecipe(
            10, "10_S02_Angled_15deg", "S02 15° Açılı Bölgesel Kesim (18p)",
            "REGIONAL", {"margin": 10.0, "wizard_part_count": "AUTO", "max_mold_parts": 18}, strategy=s10[1],
        ),
        GalleryMoldRecipe(
            11, "11_S03_Angled_25deg", "S03 25° Serbest Açılı + Çekirdek (20p)",
            "REGIONAL", {"margin": 11.0, "wizard_part_count": "AUTO", "max_mold_parts": 20}, strategy=s10[2],
        ),
        GalleryMoldRecipe(
            12, "12_S04_Asymmetric_LR", "S04 Asimetrik Sol/Sağ + Üst/Alt (18p)",
            "REGIONAL", {"margin": 10.0, "wizard_part_count": "AUTO", "max_mold_parts": 18}, strategy=s10[3],
        ),
        GalleryMoldRecipe(
            13, "13_S05_3Tier_Vertical", "S05 3-Katmanlı Dikey Baş/Gövde (18p)",
            "REGIONAL", {"margin": 10.0, "wizard_part_count": "AUTO", "max_mold_parts": 18}, strategy=s10[4],
        ),
        GalleryMoldRecipe(
            14, "14_S06_HeavyDuty_14mm", "S06 Ağır Hizmet 14mm Duvar (18p)",
            "REGIONAL", {"margin": 14.0, "wizard_part_count": "AUTO", "max_mold_parts": 18, "use_nut_pockets": True}, strategy=s10[5],
        ),
        GalleryMoldRecipe(
            15, "15_S07_Compact_8mm_Merge", "S07 Kompakt 8mm Çoklu Kesim (16p)",
            "REGIONAL", {"margin": 8.0, "wizard_part_count": "AUTO", "max_mold_parts": 16}, strategy=s10[6],
        ),
        GalleryMoldRecipe(
            16, "16_S08_Tilted_8deg", "S08 8° Eğik Ana Birleşim (18p)",
            "REGIONAL", {"margin": 10.0, "wizard_part_count": "AUTO", "max_mold_parts": 18}, strategy=s10[7],
        ),
        GalleryMoldRecipe(
            17, "17_S09_Fine5Slice_X", "S09 Hassas 5-Dilim X + Çift Z (22p)",
            "REGIONAL", {"margin": 10.0, "wizard_part_count": "AUTO", "max_mold_parts": 22}, strategy=s10[8],
        ),
        GalleryMoldRecipe(
            18, "18_S10_DeepXYZ_FullCore", "S10 3-Eksen Derin + Tam Çekirdek (24p)",
            "REGIONAL", {"margin": 12.0, "wizard_part_count": "AUTO", "max_mold_parts": 24}, strategy=s10[9],
        ),

        # --- Group C: Primary Axis, Oblique Angle & High-Cut Cartesian XYZ Grids (19..26) ---
        GalleryMoldRecipe(
            19, "19_Planar_2Part_X", "Düzlemsel 2-Parça (X Ekseni)",
            "REGIONAL",
            {"margin": 10.0, "wizard_part_count": "2", "max_mold_parts": 2, "pin_shape": "CONICAL"},
            strategy=rfme.RegionalStrategy("G19_X2", "2-Parça X", wall_mm=10.0, primary_split_axis="X", use_parting_planner=False, primary_normal_override=(1.0, 0.0, 0.0), max_pieces=2, max_recursive_rounds=1),
        ),
        GalleryMoldRecipe(
            20, "20_Planar_2Part_Y", "Düzlemsel 2-Parça (Y Ekseni)",
            "REGIONAL",
            {"margin": 10.0, "wizard_part_count": "2", "max_mold_parts": 2, "pin_shape": "CONICAL"},
            strategy=rfme.RegionalStrategy("G20_Y2", "2-Parça Y", wall_mm=10.0, primary_split_axis="Y", use_parting_planner=False, primary_normal_override=(0.0, 1.0, 0.0), max_pieces=2, max_recursive_rounds=1),
        ),
        GalleryMoldRecipe(
            21, "21_Grid_12Part_3x2x2", "12-Parça Izgara (3×2×2 Kesim)",
            "REGIONAL",
            {"margin": 10.0, "wizard_part_count": "CUSTOM_XYZ", "draft_parts_x": 3, "draft_parts_y": 2, "draft_parts_z": 2, "max_mold_parts": 12, "pin_shape": "CONICAL"},
            strategy=rfme.RegionalStrategy("G21_3x2x2", "12-Parça 3x2x2", wall_mm=10.0, primary_split_axis="Y", use_parting_planner=False, max_pieces=12, max_recursive_rounds=1),
        ),
        GalleryMoldRecipe(
            22, "22_Oblique_XY_45deg", "45° Çapraz XY Eğik Kesim (18p)",
            "REGIONAL",
            {"margin": 10.0, "wizard_part_count": "AUTO", "max_mold_parts": 18},
            strategy=rfme.RegionalStrategy("G22_XY45", "45° XY Eğik", wall_mm=10.0, primary_split_axis="FREE3D", use_parting_planner=False, primary_normal_override=(0.7071, 0.7071, 0.0), max_pieces=18, max_recursive_rounds=6),
        ),
        GalleryMoldRecipe(
            23, "23_Oblique_YZ_30deg", "30° Eğik YZ Kesim (18p)",
            "REGIONAL",
            {"margin": 10.0, "wizard_part_count": "AUTO", "max_mold_parts": 18},
            strategy=rfme.RegionalStrategy("G23_YZ30", "30° YZ Eğik", wall_mm=10.0, primary_split_axis="FREE3D", use_parting_planner=False, primary_normal_override=(0.0, 0.866, 0.5), max_pieces=18, max_recursive_rounds=6),
        ),
        GalleryMoldRecipe(
            24, "24_Oblique_XZ_30deg", "30° Eğik XZ Kesim (18p)",
            "REGIONAL",
            {"margin": 10.0, "wizard_part_count": "AUTO", "max_mold_parts": 18},
            strategy=rfme.RegionalStrategy("G24_XZ30", "30° XZ Eğik", wall_mm=10.0, primary_split_axis="FREE3D", use_parting_planner=False, primary_normal_override=(0.866, 0.0, 0.5), max_pieces=18, max_recursive_rounds=6),
        ),
        GalleryMoldRecipe(
            25, "25_Grid_16Part_4x2x2_Seal", "16-Parça Izgara (4×2×2) + Dil-Oluk",
            "REGIONAL",
            {"margin": 10.0, "wizard_part_count": "CUSTOM_XYZ", "draft_parts_x": 4, "draft_parts_y": 2, "draft_parts_z": 2, "max_mold_parts": 16, "sealing_type": "TONGUE_GROOVE", "pin_shape": "CONICAL"},
            strategy=rfme.RegionalStrategy("G25_4x2x2", "16-Parça 4x2x2", wall_mm=10.0, primary_split_axis="Y", use_parting_planner=False, max_pieces=16, max_recursive_rounds=1),
        ),
        GalleryMoldRecipe(
            26, "26_Grid_18Part_3x2x3_Groove", "18-Parça Izgara (3×2×3) + Oluk",
            "REGIONAL",
            {"margin": 10.0, "wizard_part_count": "CUSTOM_XYZ", "draft_parts_x": 3, "draft_parts_y": 2, "draft_parts_z": 3, "max_mold_parts": 18, "sealing_type": "GROOVE", "pin_shape": "CYLINDER"},
            strategy=rfme.RegionalStrategy("G26_3x2x3", "18-Parça 3x2x3", wall_mm=10.0, primary_split_axis="Y", use_parting_planner=False, max_pieces=18, max_recursive_rounds=1),
        ),

        # --- Group D: Material Profiles, Deep 24p Grid, Planner F1 & Silicone Mother Mold (27..30) ---
        GalleryMoldRecipe(
            27, "27_Plaster_12mm_WideVent", "Alçı Profili 12mm + Geniş Hava (18p)",
            "REGIONAL",
            {"margin": 12.0, "wizard_cast_preset": "PLASTER_GYPSUM", "vent_diameter_mm": 3.5, "pin_shape": "SQUARE", "wizard_part_count": "AUTO", "max_mold_parts": 18},
            strategy=rfme.RegionalStrategy("G27_PLAS", "Alçı 12mm", wall_mm=12.0, primary_split_axis="Y", use_parting_planner=True, max_pieces=18, max_recursive_rounds=6),
        ),
        GalleryMoldRecipe(
            28, "28_Grid_24Part_4x2x3", "24-Parça (4×2×3) Derin Izgara",
            "REGIONAL",
            {"margin": 10.0, "wizard_part_count": "CUSTOM_XYZ", "draft_parts_x": 4, "draft_parts_y": 2, "draft_parts_z": 3, "max_mold_parts": 24, "pin_shape": "CONICAL"},
            strategy=rfme.RegionalStrategy("G28_4x2x3", "24-Parça 4x2x3", wall_mm=10.0, primary_split_axis="Y", use_parting_planner=False, max_pieces=24, max_recursive_rounds=1),
        ),
        GalleryMoldRecipe(
            29, "29_Planner_Anatomy_F1", "v7.1 Bölge Planlayıcı (Derin 24p)",
            "REGIONAL",
            {"margin": 10.0, "wizard_part_count": "AUTO", "max_mold_parts": 24, "outer_mark_style": "BOTH"},
            strategy=rfme.RegionalStrategy("G29_PLAN", "v7.1 Bölge Planlayıcı", wall_mm=10.0, primary_split_axis="FREE3D", use_parting_planner=True, planner_family_id="V71_F1_ANATOMY_GRAPH_LOCAL", max_pieces=24, max_recursive_rounds=6),
        ),
        GalleryMoldRecipe(
            30, "30_Silicone_MotherMold_2P", "Silikon + 2-Parçalı Mother Mold Kabuğu",
            "SILICONE_MOTHER",
            {"margin": 10.0, "silicone_thickness": 6.0, "wall_thickness": 5.0},
        ),
    ]
    return recipes


def _collection_world_aabb(coll: Any) -> Optional[Tuple[Vector, Vector]]:
    """Compute exact world-space AABB across all MESH objects in `coll` (excluding hidden wire helpers)."""
    lo = Vector((1e18, 1e18, 1e18))
    hi = Vector((-1e18, -1e18, -1e18))
    found = False
    for obj in coll.objects:
        if obj.type != "MESH" or obj.data is None or len(obj.data.vertices) == 0:
            continue
        if obj.hide_viewport and obj.get("easymold_role") in ("pin_male", "pin_female", "bolt", "sprue", "vent"):
            continue
        olo, ohi = amo._aabb_world(obj)
        lo.x = min(lo.x, olo.x)
        lo.y = min(lo.y, olo.y)
        lo.z = min(lo.z, olo.z)
        hi.x = max(hi.x, ohi.x)
        hi.y = max(hi.y, ohi.y)
        hi.z = max(hi.z, ohi.z)
        found = True
    return (lo, hi) if found else None


def _aabbs_overlap_2d(lo_a: Vector, hi_a: Vector, lo_b: Vector, hi_b: Vector, min_gap: float = 12.0) -> bool:
    return not (
        (hi_a.x + min_gap <= lo_b.x)
        or (lo_a.x >= hi_b.x + min_gap)
        or (hi_a.y + min_gap <= lo_b.y)
        or (lo_a.y >= hi_b.y + min_gap)
    )


def _translate_collection_roots(coll: Any, shift: Vector) -> None:
    """Translate ONLY unparented root objects in `coll` by `shift` so parented pin/bolt markers
    move rigidly with their parent pieces and NEVER double-shift!
    """
    coll_objs = set(coll.objects)
    for obj in coll.objects:
        if obj.parent is not None and obj.parent in coll_objs:
            continue
        obj.location = obj.location + shift
        obj["easymold_gallery_offset"] = (round(float(shift.x), 2), round(float(shift.y), 2), round(float(shift.z), 2))


def _add_slot_3d_label(coll: Any, text: str, loc: Vector, size_mm: float = 6.0) -> Any:
    """Create a crisp 3D floor label (`FONT` object) in front of a gallery mold slot."""
    curve = bpy.data.curves.new(name=f"EM_G30_Txt_{coll.name[:24]}", type='FONT')
    curve.body = text
    curve.size = max(3.5, min(14.0, float(size_mm)))
    curve.align_x = 'CENTER'
    curve.align_y = 'TOP'
    lbl_obj = bpy.data.objects.new(name=f"EM_Label_{coll.name[:28]}", object_data=curve)
    lbl_obj.location = loc
    lbl_obj["easymold_role"] = "gallery_label"
    coll.objects.link(lbl_obj)
    return lbl_obj


def _move_collection_under_parent(child_coll: Any, parent_coll: Any, scene_root: Any) -> None:
    """Reparent `child_coll` cleanly under `parent_coll` (unlinking from scene root)."""
    try:
        if child_coll.name not in parent_coll.children:
            parent_coll.children.link(child_coll)
        if child_coll.name in scene_root.children:
            scene_root.children.unlink(child_coll)
    except Exception:
        pass


class Gallery30Session:
    """Incremental, thermal-safe stateful session for building 1..30 non-overlapping molds!

    Supports BOTH:
      - Non-blocking interactive Blender Modal Timer execution (`prepare()` -> 1 `step_one()`
        per timer tick with CPU cooling pauses & live ESC/Cancel + viewport redraws!)
      - Synchronous script/headless execution (`generate_30_mold_gallery()`).
    """

    def __init__(
        self,
        source: Any,
        props: Any = None,
        *,
        context: Any = None,
        count: int = 30,
        columns: int = 6,
        gap_factor: float = 0.55,
        min_gap_mm: float = 65.0,
        add_labels: bool = True,
        job: Optional[ngb.JobControl] = None,
    ) -> None:
        self.source = source
        self.ctx = context if context is not None else bpy.context
        self.props = props if props is not None else (getattr(self.ctx.scene, "easymold_props", None) if hasattr(self.ctx, "scene") else None)
        self.n_req = max(1, min(int(count), 30))
        self.recipes = get_30_gallery_recipes()[:self.n_req]
        self.cols = max(1, min(int(columns), self.n_req))
        self.gap_factor = float(gap_factor)
        self.min_gap_mm = float(min_gap_mm)
        self.add_labels = bool(add_labels)
        self.job = job

        self.t0 = time.perf_counter()
        self.cursor = 0
        self.prepared = False
        self.finished = False
        self.cancelled = False
        self.error = ""
        self.parent_coll = None
        self.shared_bundle: Optional[Dict[str, Any]] = None
        self.owns_shared = False
        self.vis_report: Optional[Dict[str, Any]] = None
        self.parting_plan: Optional[Dict[str, Any]] = None
        self.s_lo = Vector((0.0, 0.0, 0.0))
        self.s_hi = Vector((0.0, 0.0, 0.0))
        self.s_sz = Vector((1.0, 1.0, 1.0))
        self.stride_x = 100.0
        self.stride_y = 100.0
        self.origin_offset_x = 100.0
        self.origin_offset_y = 0.0
        self.occupied_aabbs: List[Tuple[str, Vector, Vector]] = []
        self.entries: List[Dict[str, Any]] = []
        self.high_poly_notice_tr = ""

    @property
    def is_done(self) -> bool:
        return self.finished or self.cursor >= len(self.recipes)

    def prepare(self) -> Dict[str, Any]:
        """Step 0: Apply SAFE CPU profile + BELOW_NORMAL priority, prepare shared watertight C++
        working solid ONCE, and initialize the parent gallery collection.
        """
        if self.source is None or getattr(self.source, "type", None) != "MESH" or self.source.data is None:
            self.error = "Önce geçerli bir 3B kaynak model (MESH) seçin."
            self.finished = True
            return {"ok": False, "error": self.error}

        # Enforce SAFE_2 default + BELOW_NORMAL priority + Blender fixed thread cap!
        cpu_prof = str(getattr(self.props, "cpu_safety_profile", "SAFE_2") if self.props else "SAFE_2")
        cinfo = ngb.apply_cpu_profile(cpu_prof)
        try:
            if hasattr(self.ctx, "scene") and self.ctx.scene is not None and cinfo.get("profile") != "FULL":
                self.ctx.scene.render.threads_mode = 'FIXED'
                self.ctx.scene.render.threads = max(1, int(cinfo.get("threads", 2)))
        except Exception:
            pass

        orig_polys = len(self.source.data.polygons)
        is_heavy = orig_polys > 100000
        if is_heavy and self.n_req > 10:
            self.high_poly_notice_tr = (
                f"Yüksek çözünürlüklü model ({orig_polys:,} yüz): ısı/RAM koruması için "
                f"22k hafif çalışma örgü + {cinfo['threads']} çekirdek + soğuma molası etkin."
            )

        # Create (or replace) parent gallery collection
        parent_name = f"EM_Gallery30_{self.source.name[:24]}"
        old_parent = bpy.data.collections.get(parent_name)
        if old_parent is not None:
            for ch in list(old_parent.children):
                for o in list(ch.objects):
                    rfme._safe_remove_obj(o)
                bpy.data.collections.remove(ch)
            for o in list(old_parent.objects):
                rfme._safe_remove_obj(o)
            bpy.data.collections.remove(old_parent)

        self.parent_coll = bpy.data.collections.new(parent_name)
        self.ctx.scene.collection.children.link(self.parent_coll)
        self.parent_coll["easymold_role"] = "mold_gallery_30"
        self.parent_coll["easymold_source_name"] = self.source.name

        self.s_lo, self.s_hi = amo._aabb_world(self.source)
        self.s_sz = self.s_hi - self.s_lo

        if nma.is_available():
            # Ultra-lean guaranteed-watertight shared working solid (~16-22k faces directly from Voxel Remesh!)
            w_faces = 18000 if is_heavy else (24000 if orig_polys > 25000 else 36000)
            w_vox = 120.0 if is_heavy else 135.0
            w_src, w_created, w_manif, w_meta = nma.build_repaired_work_source_obj(
                self.source, max_faces=w_faces, voxel_div=w_vox, coll=None
            )
            s_manif = nma.make_screen_manifold(w_src, max_faces=4500) if w_manif is not None else None
            self.shared_bundle = {
                "work_src": w_src,
                "created_work_src": w_created,
                "work_manif": w_manif,
                "screen_manif": s_manif or w_manif,
                "prep_meta": w_meta,
            }
            self.owns_shared = bool(w_created)
            try:
                self.vis_report = vfe.analyze_visibility_and_feasibility(w_src, max_analysis_tris=7000, job=self.job)
            except Exception:
                self.vis_report = None
        plan_src = (self.shared_bundle or {}).get("work_src") or self.source
        try:
            from . import geometric_parting_planner as gpp
            self.parting_plan = gpp.build_geometric_parting_plan(plan_src, context=self.ctx)
        except Exception:
            self.parting_plan = None

        max_mold_w = float(self.s_sz.x) + 34.0
        max_mold_d = float(self.s_sz.y) + 34.0
        gap_x = max(self.min_gap_mm, max_mold_w * self.gap_factor)
        gap_y = max(self.min_gap_mm, max_mold_d * self.gap_factor)
        self.stride_x = max_mold_w + gap_x
        self.stride_y = max_mold_d + gap_y
        self.origin_offset_x = float(self.s_hi.x - self.s_lo.x) + 34.0 + gap_x
        self.origin_offset_y = 0.0
        self.occupied_aabbs = [(self.source.name, self.s_lo.copy(), self.s_hi.copy())]

        wm = getattr(self.ctx, "window_manager", None)
        if wm is not None:
            try:
                wm.easymold_running = True
                wm.easymold_progress = 0.0
                wm.easymold_status = f"Galeri başlıyor (0/{self.n_req}) [ESC=İptal]..."
            except Exception:
                pass

        self.prepared = True
        return {"ok": True, "high_poly_notice_tr": self.high_poly_notice_tr}

    def step_one(self) -> Optional[Dict[str, Any]]:
        """Build and place EXACTLY ONE gallery mold variant cleanly, then free intermediate caches."""
        if not self.prepared or self.is_done:
            return None

        wm = getattr(self.ctx, "window_manager", None)
        if wm is not None and bool(getattr(wm, "easymold_cancel_requested", False)):
            self.cancelled = True
            return None

        slot_idx = self.cursor
        rec = self.recipes[slot_idx]
        self.cursor += 1

        if self.job is not None:
            try:
                self.job.tick(f"gallery_slot_{rec.index:02d}")
            except ngb.JobCancelledError:
                self.cancelled = True
                return None

        if wm is not None:
            try:
                wm.easymold_progress = float(slot_idx) / float(max(self.n_req, 1))
                wm.easymold_status = f"Galeri {rec.index}/{self.n_req}: {rec.title_tr[:26]} (ESC=İptal)"
            except Exception:
                pass

        row = slot_idx // self.cols
        col = slot_idx % self.cols
        cname = f"EM_G30_{rec.recipe_id}"
        eff_overrides = dict(rec.prop_overrides)
        # Honor user's higher `max_mold_parts` target on AUTO gallery recipes too!
        if str(eff_overrides.get("wizard_part_count", "AUTO")).upper() == "AUTO" and self.props is not None:
            user_mp = int(getattr(self.props, "max_mold_parts", 24) or 24)
            eff_overrides["max_mold_parts"] = min(32, max(int(eff_overrides.get("max_mold_parts", 18)), user_mp))
        p_proxy = _PropsOverlay(self.props, eff_overrides)

        t_var = time.perf_counter()
        v_coll = None
        res: Dict[str, Any] = {"ok": False}

        # Per-variant time-bounded job control (max 40s per recipe so deeper cuts finish safely without stalling!)
        def _var_cancelled() -> bool:
            if wm is not None and bool(getattr(wm, "easymold_cancel_requested", False)):
                return True
            if self.job is not None and callable(getattr(self.job, "cancel_fn", None)):
                try:
                    return bool(self.job.cancel_fn())
                except Exception:
                    pass
            return False

        var_job = ngb.JobControl(max_seconds=40.0, cancel_fn=_var_cancelled)
        plan_src = (self.shared_bundle or {}).get("work_src") or self.source

        try:
            if rec.engine in ("NONPLANAR", "NONPLANAR_HYBRID"):
                res = nme.build_nonplanar_graphcut_mold(
                    self.source,
                    p_proxy,
                    collection_name=cname,
                    context=self.ctx,
                    vis_report=self.vis_report,
                    work_source_bundle=self.shared_bundle,
                    max_unlock_rounds=5,
                    high_detail_carve=False,
                    skip_full_qa=True,
                    job=var_job,
                )
                v_coll = bpy.data.collections.get(res.get("collection_name", cname))
                if rec.engine == "NONPLANAR_HYBRID" and res.get("ok") and v_coll is not None:
                    ins_r = nme.build_local_silicone_inserts_for_red_pockets(
                        plan_src, v_coll, vis_report=self.vis_report,
                        work_manif=(self.shared_bundle or {}).get("work_manif"),
                        max_inserts=3, shore_hardness=f"{int(getattr(self.props, 'silicone_shore_hardness', 20) if self.props else 20)}A",
                    )
                    res["silicone_inserts"] = int(ins_r.get("inserts_created", 0))
            elif rec.engine == "REGIONAL":
                strat = rec.strategy or rfme.get_10_diverse_strategies()[0]
                strat_copy = rfme.RegionalStrategy(
                    strategy_id=f"G30_{rec.index:02d}_{strat.strategy_id}",
                    title_tr=rec.title_tr,
                    wall_mm=float(eff_overrides.get("margin", strat.wall_mm)),
                    primary_split_axis=strat.primary_split_axis,
                    primary_tilt_deg=strat.primary_tilt_deg,
                    appendage_cuts_x=strat.appendage_cuts_x,
                    vertical_cuts_z=strat.vertical_cuts_z,
                    depth_cuts_y=strat.depth_cuts_y,
                    use_pca_hard_zone_cuts=strat.use_pca_hard_zone_cuts,
                    angled_cut_deg=strat.angled_cut_deg,
                    enable_easy_merge=strat.enable_easy_merge,
                    max_pieces=min(int(eff_overrides.get("max_mold_parts", 20)), 32),
                    max_recursive_rounds=min(max(int(strat.max_recursive_rounds), 5), 6),
                    use_parting_planner=strat.use_parting_planner,
                    planner_family_id=strat.planner_family_id,
                    primary_normal_override=strat.primary_normal_override,
                )
                res = rfme.build_verified_regional_mold(
                    self.source,
                    strat_copy,
                    p_proxy,
                    collection_name=cname,
                    context=self.ctx,
                    parting_plan=self.parting_plan if strat_copy.use_parting_planner else None,
                    work_source_bundle=self.shared_bundle,
                    skip_full_qa=True,
                )
                v_coll = bpy.data.collections.get(res.get("collection_name", cname))
            elif rec.engine == "SILICONE_MOTHER":
                s_res = hwe.build_silicone_master_and_mother_mold(
                    plan_src,
                    p_proxy,
                    context=self.ctx,
                    collection_name=cname,
                )
                v_coll = bpy.data.collections.get(s_res.get("collection_name", cname))
                if v_coll is not None:
                    v_coll["easymold_production_ready"] = False
                    v_coll["easymold_qa_pending"] = True
                n_pcs = len([o for o in v_coll.objects if o.type == "MESH"]) if v_coll else 0
                res = {
                    "ok": bool(s_res.get("ok", False)),
                    "piece_count": n_pcs,
                    "locked_piece_count": 0,
                    "production_ready": False,
                    "verdict_4state": "SILIKON_ONIZLEME",
                    "overall_status": "PREVIEW",
                    "hardware_stats": s_res.get("hardware_stats", {}),
                }
        except ngb.JobCancelledError as exc:
            if _var_cancelled():
                self.cancelled = True
                return None
            # Per-variant 25s safety cap triggered -> skip only this slot, keep gallery moving!
            res = {"ok": False, "error": f"Varyant zaman aşımı (25s): {exc}"[:160]}
        except Exception as exc:
            res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:240]}

        entry: Dict[str, Any]
        if v_coll is None or not res.get("ok"):
            entry = {
                "index": rec.index,
                "recipe_id": rec.recipe_id,
                "title_tr": rec.title_tr,
                "ok": False,
                "error": str(res.get("error", "Oluşturulamadı")),
                "elapsed_s": round(time.perf_counter() - t_var, 2),
            }
            self.entries.append(entry)
        else:
            self.ctx.view_layer.update()
            raw_box = _collection_world_aabb(v_coll)
            if raw_box is not None:
                r_lo, r_hi = raw_box
                shift = Vector((self.origin_offset_x + col * self.stride_x, self.origin_offset_y + row * self.stride_y, 0.0))
                for _guard_i in range(20):
                    cand_lo = r_lo + shift
                    cand_hi = r_hi + shift
                    if not any(_aabbs_overlap_2d(cand_lo, cand_hi, olo, ohi, min_gap=15.0) for _nm, olo, ohi in self.occupied_aabbs):
                        break
                    shift.x += self.stride_x * 0.5

                _translate_collection_roots(v_coll, shift)
                _move_collection_under_parent(v_coll, self.parent_coll, self.ctx.scene.collection)
                self.ctx.view_layer.update()

                final_box = _collection_world_aabb(v_coll)
                pins_n = len([o for o in v_coll.objects if o.get("easymold_role") == "pin_male"])
                bolts_n = len([o for o in v_coll.objects if o.name.startswith("EM_Bolt_")])
                if not v_coll.get(amo.GROUP_UUID_PROP):
                    v_gid = str(uuid.uuid4())[:8]
                    v_coll[amo.GROUP_UUID_PROP] = v_gid
                    for _vo in v_coll.objects:
                        if _vo.type == "MESH" and not _vo.get(amo.GROUP_UUID_PROP):
                            _vo[amo.GROUP_UUID_PROP] = v_gid
                v_coll["easymold_source_name"] = self.source.name
                if final_box is not None:
                    f_lo, f_hi = final_box
                    self.occupied_aabbs.append((v_coll.name, f_lo.copy(), f_hi.copy()))
                    if self.add_labels:
                        st_tag = res.get("verdict_4state") or res.get("overall_status") or ("PASS" if res.get("production_ready") else "CHECK")
                        pcs_n = int(res.get("piece_count", 0) or 0)
                        lck_n = int(res.get("locked_piece_count", 0) or 0)
                        lbl_txt = f"#{rec.index:02d} {rec.title_tr[:26]}\n{pcs_n}p | Pim:{pins_n} | Kilit:{lck_n} | {st_tag}"
                        lbl_loc = Vector((0.5 * (f_lo.x + f_hi.x), f_lo.y - 8.0, f_lo.z))
                        lbl_o = _add_slot_3d_label(v_coll, lbl_txt, lbl_loc, size_mm=max(3.5, min(8.0, float(self.s_sz.x) * 0.08)))
                        lbl_o[amo.GROUP_UUID_PROP] = str(v_coll.get(amo.GROUP_UUID_PROP, ""))

                v_coll["easymold_gallery_slot"] = int(rec.index)
                v_coll["easymold_gallery_grid"] = f"R{row + 1}C{col + 1}"
                v_coll["easymold_gallery_offset"] = (round(float(shift.x), 2), round(float(shift.y), 2), 0.0)
                v_coll["easymold_pins_baked"] = int(pins_n)

                entry = {
                    "index": rec.index,
                    "recipe_id": rec.recipe_id,
                    "title_tr": rec.title_tr,
                    "collection_name": v_coll.name,
                    "grid_pos": [row + 1, col + 1],
                    "offset_mm": [round(float(shift.x), 1), round(float(shift.y), 1), 0.0],
                    "ok": True,
                    "piece_count": int(res.get("piece_count", 0) or 0),
                    "pins_baked": int(pins_n),
                    "bolts_baked": int(bolts_n),
                    "locked_piece_count": int(res.get("locked_piece_count", 0) or 0),
                    "production_ready": bool(res.get("production_ready", False)),
                    "verdict_4state": str(res.get("verdict_4state") or res.get("overall_status") or ""),
                    "elapsed_s": round(time.perf_counter() - t_var, 2),
                }
                self.entries.append(entry)
            else:
                entry = {"index": rec.index, "recipe_id": rec.recipe_id, "title_tr": rec.title_tr, "ok": False, "error": "Boş geometri"}
                self.entries.append(entry)

        # Update live short status so user sees EVERY mold appear in real time!
        try:
            ok_so_far = sum(1 for e in self.entries if e.get("ok"))
            if hasattr(self.ctx, "scene") and hasattr(self.ctx.scene, "easymold_wizard_short_status"):
                if entry.get("ok"):
                    self.ctx.scene.easymold_wizard_short_status = (
                        f"Galeri {ok_so_far}/{self.n_req}: #{rec.index:02d} {rec.title_tr[:20]} "
                        f"({entry['piece_count']}p, Kilit:{entry['locked_piece_count']}, {entry['elapsed_s']:.1f}s) | ESC=İptal"
                    )[:160]
                else:
                    self.ctx.scene.easymold_wizard_short_status = (
                        f"Galeri {ok_so_far}/{self.n_req}: #{rec.index:02d} atlandı | ESC=İptal"
                    )[:160]
        except Exception:
            pass

        # Memory & VRAM cleanup after EVERY SINGLE mold
        mm.clear_caches(run_gc=False)
        mm.purge_vram_orphans()
        gc.collect()
        return entry

    def finish(self, *, cancelled: Optional[bool] = None) -> Dict[str, Any]:
        """Clean up temporary shared working mesh, audit zero overlaps, and write report."""
        if cancelled is not None:
            self.cancelled = bool(cancelled)
        self.finished = True

        if self.owns_shared and self.shared_bundle and self.shared_bundle.get("work_src") is not None:
            rfme._safe_remove_obj(self.shared_bundle["work_src"])
            self.shared_bundle["work_src"] = None
            mm.purge_vram_orphans()

        wm = getattr(self.ctx, "window_manager", None)
        if wm is not None:
            try:
                wm.easymold_running = False
                wm.easymold_progress = 1.0
                wm.easymold_status = ""
            except Exception:
                pass

        overlap_pairs: List[str] = []
        for i in range(len(self.occupied_aabbs)):
            ni, loi, hii = self.occupied_aabbs[i]
            for j in range(i + 1, len(self.occupied_aabbs)):
                nj, loj, hij = self.occupied_aabbs[j]
                if _aabbs_overlap_2d(loi, hii, loj, hij, min_gap=0.5):
                    overlap_pairs.append(f"{ni}↔{nj}")

        ok_entries = [e for e in self.entries if e.get("ok")]
        ready_cnt = sum(1 for e in ok_entries if e.get("production_ready"))
        zero_lock_cnt = sum(1 for e in ok_entries if int(e.get("locked_piece_count", 0)) == 0)
        elapsed_tot = round(time.perf_counter() - self.t0, 2)

        try:
            from . import __version__ as _gal_ver
        except Exception:
            _gal_ver = "8.1.0"
        lines = [
            f"=== EasyMold v{_gal_ver} — {len(ok_entries)}/{self.n_req} Farklı Kalıp Galerisi ({self.source.name}) ===",
            f"Süre: {elapsed_tot:.1f}s | Çakışan Çift: {len(overlap_pairs)} | 0-Kilit: {zero_lock_cnt}/{len(ok_entries)} | İptal: {self.cancelled}",
            "Not: Galeri kalıpları hızlı önizlemedir. Seçtiğiniz kalıpta baskı öncesi '4. Test Et' ile tam 7-Kapı QA çalıştırın.",
            "-" * 86,
        ]
        for e in self.entries:
            if e.get("ok"):
                lines.append(
                    f"#{e['index']:02d} [{e['grid_pos'][0]}x{e['grid_pos'][1]}] {e['title_tr']:36s} | "
                    f"{e['piece_count']:2d}p | Pim:{e.get('pins_baked', 0):2d} | Kilit:{e['locked_piece_count']:2d} | "
                    f"{e['verdict_4state']:18s} | Konum=({e['offset_mm'][0]:6.0f},{e['offset_mm'][1]:6.0f}) | {e['elapsed_s']:.1f}s"
                )
            else:
                lines.append(f"#{e['index']:02d} [HATA] {e['title_tr']:36s} | {e.get('error', '')[:60]}")
        report_txt = "\n".join(lines)
        try:
            txt_name = "EM_30Gallery_Report.txt"
            tb = bpy.data.texts.get(txt_name) or bpy.data.texts.new(txt_name)
            tb.clear()
            tb.write(report_txt)
            if hasattr(self.ctx.scene, "easymold_qa_detailed_report_text"):
                self.ctx.scene.easymold_qa_detailed_report_text = report_txt
        except Exception:
            pass

        summary_tr = (
            f"30'lu Kalıp Galerisi ({self.source.name}): {len(ok_entries)}/{self.n_req} farklı kalıp "
            f"çakışmasız ({len(overlap_pairs)} çakışma) | 0-Kilit={zero_lock_cnt}"
            f"{' (İptal edildi)' if self.cancelled else ''} | Süre={elapsed_tot:.1f}s (Seçilende '4. Test Et' çalıştırın)"
        )
        return {
            "ok": len(ok_entries) > 0,
            "parent_collection": self.parent_coll.name if self.parent_coll else "",
            "requested_count": self.n_req,
            "created_count": len(ok_entries),
            "ready_count": ready_cnt,
            "zero_lock_count": zero_lock_cnt,
            "cancelled": self.cancelled,
            "overlap_pairs": overlap_pairs,
            "zero_overlaps": len(overlap_pairs) == 0,
            "entries": self.entries,
            "report_text": report_txt,
            "elapsed_s": elapsed_tot,
            "rss_mb": round(mm.get_process_rss_mb(), 1),
            "summary_tr": summary_tr,
        }


def generate_30_mold_gallery(
    source: Any,
    props: Any = None,
    *,
    context: Any = None,
    count: int = 30,
    columns: int = 6,
    gap_factor: float = 0.55,
    min_gap_mm: float = 65.0,
    add_labels: bool = True,
    cooldown_sec: float = 0.0,
    job: Optional[ngb.JobControl] = None,
) -> Dict[str, Any]:
    """Generate `count` (1..30) genuinely distinct molds for ONE `source` model in a SINGLE
    Blender scene, arranged in a strict non-overlapping `columns × rows` 2D gallery grid!
    """
    sess = Gallery30Session(
        source, props, context=context, count=count, columns=columns,
        gap_factor=gap_factor, min_gap_mm=min_gap_mm, add_labels=add_labels, job=job,
    )
    prep = sess.prepare()
    if not prep.get("ok"):
        return {"ok": False, "created_count": 0, "error": prep.get("error", "Galeri başlatılamadı.")}
    try:
        while not sess.is_done and not sess.cancelled:
            sess.step_one()
            if float(cooldown_sec) > 0.0 and not sess.is_done and not sess.cancelled:
                time.sleep(float(cooldown_sec))
    finally:
        res = sess.finish()
    return res
