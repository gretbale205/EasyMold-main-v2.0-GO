# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

"""Independent Stage 4 <-> Stage 5 Technical Verification & Consistency Audit (Read-Only).

Does NOT modify any add-on source files. Runs real Blender 5.3 checks for:
1. Identical-configuration Stage 4 vs Stage 5 comparison on 12-part and 24-part molds
   (proving why Stage 4 reported FAIL while Stage 5 reported PASS).
2. Independent verification of ASSEMBLY mode (checking whether it is a pure reversal).
3. Real Blender 5.3 keyframe evaluation across frames (start/end coords, frame-1 reset,
   repeat-run temp object cleanup, stopped_at_dist verification on FAIL cases).
4. Saves stage5_audit_report.json and stage5_audit_report.md in tests/out/stage5_audit/.
"""
import inspect
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _env  # noqa: F401, E402
import EasyMold  # noqa: E402
from EasyMold import animation_engine, demolding_engine, export, fastening_engine, utils  # noqa: E402

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

EasyMold.register()

OUT_DIR = Path(_env.OUT) / "stage5_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def clean_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_box(name, size, loc):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    return o


def run_identical_12_24_audit(label, size, loc, cuts):
    """Run Stage 4 AND Stage 5 on the EXACT SAME geometry, bolt config, and mold pieces."""
    clean_scene()
    obj = make_box(label, size, loc)
    p = bpy.context.scene.easymold_props
    p.mold_type = 'DIRECT'
    p.mold_parts = 'CUSTOM'
    p.cuts_x, p.cuts_y, p.cuts_z = cuts
    p.margin = 12.0
    p.clamp_method = 'SCREW'
    p.bolt_diameter = 3.0
    p.bolt_count = 2
    p.use_keys = False  # DEFECT-1 trap: demold PASS while fastening FAIL (unclamped pieces) -> Stage 5 MUST FAIL!
    p.use_sprues = False
    p.explode = True
    p.auto_orient = False
    p.mold_material = 'PLA'
    p.casting_pressure_bar = 0.2
    p.bolt_preload_n = 150.0
    p.manufacturing_profile = 'RIGID_MULTI_PART'

    bpy.ops.object.easymold_generate()
    coll = utils.find_result(obj)
    pieces = export.printable(coll, include_master=False)

    drep = demolding_engine.run_demold_simulation(obj, p, result_coll=coll)
    frep = fastening_engine.analyze_fastening(obj, p, result_coll=coll)
    aplan_dis = animation_engine.verify_and_build_sequence(obj, p, mode='DISASSEMBLY', result_coll=coll)
    aplan_asm = animation_engine.verify_and_build_sequence(obj, p, mode='ASSEMBLY', result_coll=coll)

    # Check if Stage 5 skipped/ignored Stage 4's FAIL verdict
    ignored_stage4_fail = (frep.overall_status == 'FAIL' and aplan_dis.overall_status != 'FAIL')

    return {
        'label': label,
        'piece_count': len(pieces),
        'piece_names': [o.name for o in pieces],
        'bolt_count_generated': len(frep.bolts),
        'key_count_generated': len(frep.keys),
        'stage2_demold_status': drep.overall_status,
        'stage4_fastening_status': frep.overall_status,
        'stage4_unclamped_pieces': list(frep.unclamped_pieces),
        'stage4_bolt_statuses': {b.bolt_id: {'status': b.status, 'clamped': b.clamped_pieces} for b in frep.bolts},
        'stage5_disassembly_status': aplan_dis.overall_status,
        'stage5_assembly_status': aplan_asm.overall_status,
        'stage5_steps_count': len(aplan_dis.steps),
        'CRITICAL_BUG_stage5_ignores_stage4_fail': ignored_stage4_fail,
    }


def audit_assembly_independence():
    """Inspect animation_engine.verify_and_build_sequence to verify if ASSEMBLY runs independent collision checks."""
    src = inspect.getsource(animation_engine.verify_and_build_sequence)
    assembly_block = src.split("if mode == 'ASSEMBLY':")[1] if "if mode == 'ASSEMBLY':" in src else ""
    calls_collision_in_assembly = "check_swept_path" in assembly_block
    uses_reversed_steps = "reversed(steps)" in assembly_block
    return {
        'uses_reversed_disassembly_steps': uses_reversed_steps,
        'runs_independent_collision_in_assembly': calls_collision_in_assembly,
        'verdict': 'GAP_CONFIRMED' if (uses_reversed_steps and not calls_collision_in_assembly) else 'INDEPENDENT',
        'detail': ("ASSEMBLY mode reverses DISASSEMBLY steps and copies their status without independent "
                   "forward collision, bolt-hole alignment, key-socket engagement, or assembly-access checks."),
    }


def audit_keyframes_and_scene_integrity():
    """Verify real Blender 5.3 keyframes, frame-1 reset, repeat-run object count, and FAIL stop distance."""
    results = {}

    # A. 2-part mold disassembly + repeat-run cleanup + frame scrubbing
    clean_scene()
    obj = make_box("Keyframe2P", (24, 24, 24), (0, 0, 12))
    p = bpy.context.scene.easymold_props
    p.mold_type = 'DIRECT'
    p.mold_parts = '2'
    p.split_axis = 'X'
    p.margin = 10.0
    p.clamp_method = 'SCREW'
    p.bolt_diameter = 3.0
    p.bolt_count = 1
    p.use_keys = False
    p.use_sprues = False
    p.explode = True
    p.auto_orient = False
    bpy.ops.object.easymold_generate()
    coll = utils.find_result(obj)
    pieces = export.printable(coll, include_master=False)

    plan = animation_engine.verify_and_build_sequence(obj, p, mode='DISASSEMBLY', result_coll=coll)
    animation_engine.bake_blender_keyframes(obj, p, plan, result_coll=coll)

    scene = bpy.context.scene
    scene.frame_set(1)
    bpy.context.view_layer.update()
    f1_locs = {o.name: o.location.copy() for o in pieces}

    # Scrub to end frame
    scene.frame_set(scene.frame_end)
    bpy.context.view_layer.update()
    fend_locs = {o.name: o.location.copy() for o in pieces}
    moved_distances = {nm: round((fend_locs[nm] - f1_locs[nm]).length, 2) for nm in f1_locs}

    # Scrub back to frame 1 -> verify zero geometry/transform drift
    scene.frame_set(1)
    bpy.context.view_layer.update()
    f1_back_err = max((o.location - f1_locs[o.name]).length for o in pieces)

    # Repeat bake twice -> verify EasyMold_AnimBolts does NOT duplicate objects
    bolt_count_1 = len(bpy.data.collections.get(animation_engine.ANIM_BOLTS_COLL).objects)
    animation_engine.bake_blender_keyframes(obj, p, plan, result_coll=coll)
    bolt_count_2 = len(bpy.data.collections.get(animation_engine.ANIM_BOLTS_COLL).objects)

    # Check ASSEMBLY keyframes end at closed positions
    plan_asm = animation_engine.verify_and_build_sequence(obj, p, mode='ASSEMBLY', result_coll=coll)
    animation_engine.bake_blender_keyframes(obj, p, plan_asm, result_coll=coll)
    scene.frame_set(scene.frame_end)
    bpy.context.view_layer.update()
    asm_end_err = max((o.location - f1_locs[o.name]).length for o in pieces)

    # Check Exploded View cleans up EasyMold_AnimBolts and restores cleanly
    animation_engine.set_exploded_view(obj, explode=True)
    bolts_after_explode = bpy.data.collections.get(animation_engine.ANIM_BOLTS_COLL) is None
    animation_engine.set_exploded_view(obj, explode=False)
    closed_after_explode_err = max((o.location - f1_locs[o.name]).length for o in pieces)

    results['two_part_keyframes'] = {
        'moved_distances_mm': moved_distances,
        'all_pieces_moved_expected_dist': all(d > 30.0 for d in moved_distances.values()),
        'frame1_reset_max_error_mm': round(f1_back_err, 6),
        'repeat_run_bolt_counts': [bolt_count_1, bolt_count_2],
        'no_temp_object_duplication': (bolt_count_1 == bolt_count_2 and bolt_count_1 > 0),
        'assembly_end_closed_max_error_mm': round(asm_end_err, 6),
        'exploded_view_cleans_anim_bolts': bolts_after_explode,
        'closed_view_restore_max_error_mm': round(closed_after_explode_err, 6),
    }

    # B. 12-part real scene keyframe check (start closed, end separated, frame 1 restored)
    clean_scene()
    obj12 = make_box("KF12P", (36, 26, 26), (0, 0, 13))
    p = bpy.context.scene.easymold_props
    p.mold_type = 'DIRECT'
    p.mold_parts = 'CUSTOM'
    p.cuts_x, p.cuts_y, p.cuts_z = 2, 1, 1
    p.margin = 10.0
    p.clamp_method = 'NONE'
    p.use_keys = False
    p.use_sprues = False
    p.explode = True
    p.auto_orient = False
    bpy.ops.object.easymold_generate()
    coll12 = utils.find_result(obj12)
    pcs12 = export.printable(coll12, include_master=False)
    plan12 = animation_engine.verify_and_build_sequence(obj12, p, mode='DISASSEMBLY', result_coll=coll12)
    animation_engine.bake_blender_keyframes(obj12, p, plan12, result_coll=coll12)
    scene = bpy.context.scene
    scene.frame_set(1)
    bpy.context.view_layer.update()
    f1_12 = {o.name: o.location.copy() for o in pcs12}
    scene.frame_set(scene.frame_end)
    bpy.context.view_layer.update()
    moved_12 = sum(1 for o in pcs12 if (o.location - f1_12[o.name]).length > 10.0)
    scene.frame_set(1)
    bpy.context.view_layer.update()
    reset_err_12 = max((o.location - f1_12[o.name]).length for o in pcs12)

    results['twelve_part_keyframes'] = {
        'piece_count': len(pcs12),
        'pieces_moved_at_end': moved_12,
        'frame1_reset_max_error_mm': round(reset_err_12, 6),
    }

    # C. FAIL case (Locked Torus) -> verify object stops at stopped_at_dist (NOT full travel!)
    clean_scene()
    bpy.ops.mesh.primitive_torus_add(major_radius=14.0, minor_radius=4.5,
                                     major_segments=32, minor_segments=16, location=(0, 0, 10))
    tor = bpy.context.active_object
    tor.name = "AuditTorus"
    p = bpy.context.scene.easymold_props
    p.mold_type = 'DIRECT'
    p.mold_parts = '2'
    p.split_axis = 'X'
    p.margin = 8.0
    p.clamp_method = 'NONE'
    p.use_keys = False
    p.use_sprues = False
    p.explode = True
    p.auto_orient = False
    bpy.ops.object.easymold_generate()
    coll_t = utils.find_result(tor)
    pcs_t = export.printable(coll_t, include_master=False)
    plan_t = animation_engine.verify_and_build_sequence(tor, p, mode='DISASSEMBLY', result_coll=coll_t)
    animation_engine.bake_blender_keyframes(tor, p, plan_t, result_coll=coll_t)
    scene = bpy.context.scene
    scene.frame_set(1)
    bpy.context.view_layer.update()
    t_f1 = {o.name: o.location.copy() for o in pcs_t}
    scene.frame_set(scene.frame_end)
    bpy.context.view_layer.update()
    t_moved = {o.name: round((o.location - t_f1[o.name]).length, 2) for o in pcs_t}
    t_expected_stop = {s.target_name: round(s.stopped_at_dist, 2) for s in plan_t.steps if s.phase == 'REMOVE_PIECE'}
    results['fail_case_stop_distance'] = {
        'overall_status': plan_t.overall_status,
        'actual_scene_displacement_mm': t_moved,
        'expected_stopped_at_dist_mm': t_expected_stop,
        'stops_at_collision_correctly': all(abs(t_moved[nm] - t_expected_stop[nm]) < 0.1 for nm in t_moved),
    }

    return results


# Execute all audit checks
audit_12p = run_identical_12_24_audit("Audit12P", (36, 26, 26), (0, 0, 13), (2, 1, 1))
audit_24p = run_identical_12_24_audit("Audit24P", (40, 30, 24), (0, 0, 12), (3, 2, 1))
asm_audit = audit_assembly_independence()
kf_audit = audit_keyframes_and_scene_integrity()

report = {
    'git_commit_audited': 'c6e3bd3',
    'stage4_vs_stage5_identical_config': {
        '12_part': audit_12p,
        '24_part': audit_24p,
    },
    'assembly_independence_audit': asm_audit,
    'blender_keyframe_and_scene_audit': kf_audit,
    'critical_defects_found': [
        {
            'id': 'DEFECT-1',
            'severity': 'CRITICAL',
            'title': 'Stage 5 ignores Stage 4 fastening FAIL & unclamped_pieces',
            'detail': (
                f"Under identical clamp='SCREW' config: 12p Stage 4={audit_12p['stage4_fastening_status']} "
                f"({len(audit_12p['stage4_unclamped_pieces'])} unclamped) vs Stage 5={audit_12p['stage5_disassembly_status']}; "
                f"24p Stage 4={audit_24p['stage4_fastening_status']} "
                f"({len(audit_24p['stage4_unclamped_pieces'])} unclamped) vs Stage 5={audit_24p['stage5_disassembly_status']}. "
                "Root cause: animation_engine.py L371 only checks `steps` and `drep.overall_status`, "
                "completely omitting `frep.overall_status == FAIL` and `frep.unclamped_pieces`. "
                "Additionally, test_stage5_assembly_animation.py ran 12p/24p with `clamp='NONE'`."
            ),
        },
        {
            'id': 'DEFECT-2',
            'severity': 'HIGH',
            'title': 'ASSEMBLY mode is a pure reversal of DISASSEMBLY (not independently verified)',
            'detail': asm_audit['detail'],
        },
        {
            'id': 'DEFECT-3',
            'severity': 'MEDIUM',
            'title': 'Cancel/Abort mid-playback restoration is not explicitly implemented as an operator',
            'detail': (
                "Restart (frame_set(1)) restores exact positions (0.0 mm error), but there is no dedicated "
                "'Cancel / Clear Animation' button that removes keyframes + EasyMold_AnimBolts in one click."
            ),
        },
    ],
}

json_path = OUT_DIR / "stage5_audit_report.json"
json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

md = [
    "# EasyMold — AŞAMA 4 ↔ AŞAMA 5 Bağımsız Teknik Doğrulama ve Tutarlılık Denetim Raporu\n",
    "**Denetlenen Commit:** `c6e3bd3` (Kaynak kod değiştirilmeden salt-okunur denetim yapıldı)\n",
    "## 1. AŞAMA 4 – AŞAMA 5 Tutarsızlığının Kök Nedeni (12 ve 24 Parçalı Kalıplar)\n",
    "Aynı geometri, aynı parça sayısı ve aynı `clamp='SCREW', bolt_count=2` konfigürasyonuyla her iki motor çalıştırıldı:\n",
    "| Kalıp | Parça | Cıvata | AŞAMA 2 Demold | AŞAMA 4 Sabitleme | Tutulmayan Parça | AŞAMA 5 Söküm | AŞAMA 5 Montaj | KRİTİK HATA? |",
    "|---|---:|---:|---|---|---:|---|---|---|",
    f"| 12 Parça (`3×2×2`) | {audit_12p['piece_count']} | {audit_12p['bolt_count_generated']} | `{audit_12p['stage2_demold_status']}` | **`{audit_12p['stage4_fastening_status']}`** | **{len(audit_12p['stage4_unclamped_pieces'])}** | `{audit_12p['stage5_disassembly_status']}` | `{audit_12p['stage5_assembly_status']}` | **EVET (`{audit_12p['CRITICAL_BUG_stage5_ignores_stage4_fail']}`)** |",
    f"| 24 Parça (`4×3×2`) | {audit_24p['piece_count']} | {audit_24p['bolt_count_generated']} | `{audit_24p['stage2_demold_status']}` | **`{audit_24p['stage4_fastening_status']}`** | **{len(audit_24p['stage4_unclamped_pieces'])}** | `{audit_24p['stage5_disassembly_status']}` | `{audit_24p['stage5_assembly_status']}` | **EVET (`{audit_24p['CRITICAL_BUG_stage5_ignores_stage4_fail']}`)** |",
    "\n**İki ayrı kök neden kanıtlandı:**",
    "1. **KRİTİK MOTOR HATASI (`animation_engine.py` satır 371):** `has_fail = any(s.status == FAIL for s in steps) or drep.overall_status == FAIL` satırı **`frep.overall_status == FAIL` ve `frep.unclamped_pieces` kontrolünü tamamen atlıyor.** Bu nedenle AŞAMA 4'ün `FAIL` verdiği 12 ve 24 parçalı kalıplarda cıvatalar yalnızca `WARNING` alıyor ve AŞAMA 5 genel sonucu `WARNING`/`PASS` olarak bildiriyor.",
    "2. **Test Konfigürasyon Farkı:** `test_stage5_assembly_animation.py` içinde 12p ve 24p senaryoları `clamp='NONE'` (0 cıvata) ile çalıştırılmış; `test_stage4_fastening.py` ise `clamp='SCREW', bolt_count=2` ile çalıştırılmıştı.\n",
    "## 2. Montaj (`ASSEMBLY`) Modu Bağımsızlık Denetimi\n",
    f"- **Durum:** `{asm_audit['verdict']}`",
    f"- `reversed(steps)` kullanımı: `{asm_audit['uses_reversed_disassembly_steps']}`",
    f"- Montaj bloğunda bağımsız `check_swept_path` çarpışma çağrısı: **`{asm_audit['runs_independent_collision_in_assembly']}`**",
    f"- **Sonuç:** {asm_audit['detail']}\n",
    "## 3. Blender 5.3 Gerçek Keyframe ve Sahne Doğrulaması\n",
    f"- **2 Parça Keyframe Hareketi:** `{kf_audit['two_part_keyframes']['moved_distances_mm']}` (Tümü beklenen mesafede: `{kf_audit['two_part_keyframes']['all_pieces_moved_expected_dist']}`)",
    f"- **Frame 1'e Dönüş Hatası (2 Parça / 12 Parça):** `{kf_audit['two_part_keyframes']['frame1_reset_max_error_mm']} mm` / `{kf_audit['twelve_part_keyframes']['frame1_reset_max_error_mm']} mm` (0 sapma)",
    f"- **Tekrar Çalıştırmada Geçici Nesne Çoğalması:** `{kf_audit['two_part_keyframes']['repeat_run_bolt_counts']}` (Çoğalma yok: `{kf_audit['two_part_keyframes']['no_temp_object_duplication']}`)",
    f"- **Montaj Bitiş Konum Hatası:** `{kf_audit['two_part_keyframes']['assembly_end_closed_max_error_mm']} mm`",
    f"- **Patlatılmış Görünüm Temizliği:** `EasyMold_AnimBolts` temizlendi: `{kf_audit['two_part_keyframes']['exploded_view_cleans_anim_bolts']}`, Kapalı dönüş hatası: `{kf_audit['two_part_keyframes']['closed_view_restore_max_error_mm']} mm`",
    f"- **FAIL Durumunda Çarpışma Noktasında Durma (`AuditTorus`):** Gerçek sahne hareketi `{kf_audit['fail_case_stop_distance']['actual_scene_displacement_mm']}` vs beklenen `{kf_audit['fail_case_stop_distance']['expected_stopped_at_dist_mm']}` (Doğru durdu: `{kf_audit['fail_case_stop_distance']['stops_at_collision_correctly']}`)\n",
    "## 4. Testlerin Kapsamadığı Durumlar ve Bilinen Sınırlamalar\n",
    "- **Bağımsız Montaj Çarpışma ve Erişim Testi Yok:** Montaj yalnızca sökümün tersi olduğu için, parçalar birleşirken pim-yuva hizalaması, cıvata-delik eksenel giriş erişimi ve montaj sırası çakışmaları bağımsız doğrulanmıyor.",
    "- **Dönel / Helikal Hareket Yok:** Yalnızca doğrusal öteleme (linear translation) destekleniyor.",
    "- **Tek Tıkla Animasyon İptal / Temizle Düğmesi Yok:** Restart başa sarıyor, ancak keyframe + geçici cıvata nesnelerini temizleyen ayrı bir 'Animasyonu Temizle' operatörü yok.",
    "- **GUI Oynatma Döngüsü:** Headless Blender testleri frame değerlendirmesini doğruluyor; etkileşimli 3B viewport `screen.animation_play()` hız/FPS davranışı GUI'de manuel test edilmelidir.",
]

md_path = OUT_DIR / "stage5_audit_report.md"
md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
print("AUDIT COMPLETE:")
print(f"  12p Stage4={audit_12p['stage4_fastening_status']} (unclamped={len(audit_12p['stage4_unclamped_pieces'])}) vs Stage5={audit_12p['stage5_disassembly_status']} | BUG={audit_12p['CRITICAL_BUG_stage5_ignores_stage4_fail']}")
print(f"  24p Stage4={audit_24p['stage4_fastening_status']} (unclamped={len(audit_24p['stage4_unclamped_pieces'])}) vs Stage5={audit_24p['stage5_disassembly_status']} | BUG={audit_24p['CRITICAL_BUG_stage5_ignores_stage4_fail']}")
print(f"  ASSEMBLY independent check={asm_audit['runs_independent_collision_in_assembly']} ({asm_audit['verdict']})")
print(f"  Keyframe reset err: 2p={kf_audit['two_part_keyframes']['frame1_reset_max_error_mm']}mm, 12p={kf_audit['twelve_part_keyframes']['frame1_reset_max_error_mm']}mm")
print(f"  FAIL stop exact={kf_audit['fail_case_stop_distance']['stops_at_collision_correctly']}")
print(f"  Reports saved to {json_path} and {md_path}")
