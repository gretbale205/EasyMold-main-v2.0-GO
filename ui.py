# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

import json
import textwrap
import bpy
from . import (animation_engine, auto_mold_orchestrator, cut_optimizer, demolding_engine, export, export_gate,
               fastening_engine, i18n, material_profiles, mechanical_safety_engine, operators,
               pouring_engine, preview, utils, variant_report, vent_engine, wall_thickness_engine)
from .i18n import tr, trf


def _wrap_label(layout, text, icon='NONE', width=38):
    """Draw multi-line wrapped text in the narrow Blender sidebar so Turkish/English messages never truncate."""
    lines = textwrap.wrap(text, width=width) or [text]
    col = layout.column(align=True)
    for idx, line in enumerate(lines):
        col.label(text=line, icon=icon if idx == 0 else 'NONE')


class EASYMOLD_MT_presets(bpy.types.Menu):
    bl_label = "Presets"
    preset_subdir = operators.PRESET_SUBDIR
    preset_operator = "script.execute_preset"
    draw = bpy.types.Menu.draw_preset


def _flags(props):
    is_box = props.mold_type == 'SILICONE_BOX'
    two = props.mold_type == 'SILICONE_TWO_PART'
    return {
        'direct': props.mold_type == 'DIRECT',
        'shell': props.mold_type == 'SILICONE_SHELL',
        'box': is_box,
        'two': two,
        'silicone': props.mold_type != 'DIRECT',
        'split': not (is_box or two) and props.mold_parts != '1',
    }


class VIEW3D_PT_easymold_wizard(bpy.types.Panel):
    """Stage 12 One-Click Mold Wizard (Simple Mode)."""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'EasyMold'
    bl_label = 'Kolay Mod — Kalıp Sihirbazı'

    @classmethod
    def poll(cls, context):
        props = getattr(getattr(context, "scene", None), "easymold_props", None)
        return bool(getattr(props, "simple_mode", True))

    def draw_header(self, context):
        row = self.layout.row(align=True)
        row.scale_x = 0.75
        is_tr = i18n.is_tr()
        op_tr = row.operator("easymold.set_language", text="TR", depress=is_tr)
        op_tr.lang = 'TR'
        op_en = row.operator("easymold.set_language", text="EN", depress=not is_tr)
        op_en.lang = 'EN'

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        props = scene.easymold_props
        vset = getattr(scene, "easymold_variant_settings", None)
        wm = context.window_manager

        if wm.easymold_running:
            layout.progress(factor=wm.easymold_progress, type='BAR', text=wm.easymold_status)
            layout.label(text=tr("Press Esc to cancel"), icon='CANCEL')
            return

        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None:
            layout.label(text="Başlamak için bir 3D mesh seçin", icon='INFO')
        else:
            layout.label(text=f"Seçili Model: {source.name}", icon='MESH_DATA')

        # Quick Material, Printer, Part Count & Pin Shape (Clean & Compact Easy Mode — FAZ 7 + Stage 16/17)
        pbox = layout.box()
        pbox.prop(props, "wizard_cast_preset", text="Döküm")
        pbox.prop(props, "wizard_printer_profile", text="Yazıcı")
        pbox.prop(props, "wizard_part_count", text="Parça")
        if props.wizard_part_count == 'CUSTOM_XYZ':
            r_grid = pbox.row(align=True)
            r_grid.prop(props, "draft_parts_x", text="X")
            r_grid.prop(props, "draft_parts_y", text="Y")
            r_grid.prop(props, "draft_parts_z", text="Z")
            tot_xyz = int(props.draft_parts_x) * int(props.draft_parts_y) * int(props.draft_parts_z)
            pbox.label(text=f"Izgara: {props.draft_parts_x}×{props.draft_parts_y}×{props.draft_parts_z} = {tot_xyz} parça", icon='MESH_GRID')
        pbox.prop(props, "pin_shape", text="Pim Şekli")
        pbox.prop(props, "margin", text="Duvar Kalınlığı (mm)")
        # Stage 21: Fastener/Vent Diameters + Sealing + Exterior Assembly Marks in Easy Mode!
        r_dia = pbox.row(align=True)
        r_dia.prop(props, "bolt_diameter", text="Cıvata Ø")
        r_dia.prop(props, "pin_diameter_mm", text="Pim Ø")
        r_dia.prop(props, "vent_diameter_mm", text="Hava Ø")
        pbox.prop(props, "use_nut_pockets", text="Altıgen Somun Yuvası")
        r_opt = pbox.row(align=True)
        r_opt.prop(props, "merge_sliver_pct", text="Kırıntı %")
        r_opt.prop(props, "max_mold_parts", text="Maks Parça")
        pbox.prop(props, "sealing_type", text="Sızdırmazlık")
        if props.sealing_type != 'NONE':
            r_sl = pbox.row(align=True)
            r_sl.prop(props, "sealing_width", text="Genişlik")
            r_sl.prop(props, "sealing_depth", text="Derinlik")
        pbox.prop(props, "outer_mark_style", text="Dış İşaret")
        if props.outer_mark_style != 'NONE':
            r_mk = pbox.row(align=True)
            r_mk.prop(props, "outer_mark_depth_mm", text="Derinlik")
            r_mk.prop(props, "outer_mark_size_mm", text="Boyut")
        if props.wizard_part_count == '9':
            tbox = pbox.box()
            for lbl, w_p, t_p, h_p in (
                ("Üst", "tier_top_width_mm", "tier_top_thickness_mm", "tier_top_height_pct"),
                ("Orta", "tier_middle_width_mm", "tier_middle_thickness_mm", "tier_middle_height_pct"),
                ("Alt", "tier_bottom_width_mm", "tier_bottom_thickness_mm", "tier_bottom_height_pct"),
            ):
                r = tbox.row(align=True)
                r.label(text=lbl)
                r.prop(props, w_p, text="G")
                r.prop(props, t_p, text="K")
                r.prop(props, h_p, text="%")

        # Main Action Buttons (Zero Long Explanations!)
        col = layout.column(align=True)
        col.scale_y = 1.25
        col.operator("object.easymold_wizard_analyze", text="1. Modeli Analiz Et", icon='VIEWZOOM')
        col.operator("object.easymold_create_draft", text="2. Kalıp Taslağı Oluştur", icon='SHADING_WIRE')

        # Instant Live X / Y / Z Cut Row inside Draft/Mold workflow
        r_xyz = layout.row(align=True)
        r_xyz.operator("object.easymold_draft_add_axis_cut", text="+X Kes", icon='AXIS_SIDE').axis = 'X'
        r_xyz.operator("object.easymold_draft_add_axis_cut", text="+Y Kes", icon='AXIS_FRONT').axis = 'Y'
        r_xyz.operator("object.easymold_draft_add_axis_cut", text="+Z Kes", icon='AXIS_TOP').axis = 'Z'

        r_smart = layout.row()
        r_smart.scale_y = 1.35
        r_smart.operator("object.easymold_generate_adaptive_regional", text="Anatomik / Serbest Açılı Akıllı Kalıp", icon='MOD_EXPLODE')

        r_build = layout.row()
        r_build.scale_y = 1.2
        r_build.operator("object.easymold_confirm_build_mold", text="3. Kalıbı Oluştur (Basit / Hızlı)", icon='MOD_BUILD')

        r_rev = layout.row(align=True)
        r_rev.scale_y = 1.15
        r_rev.operator("object.easymold_auto_revise_mold", text="Otomatik Revize Et", icon='FILE_REFRESH')
        r_rev.operator("object.easymold_auto_repair_mold", text="Kalıbı Onar", icon='TOOL_SETTINGS')

        r_cut = layout.row(align=True)
        r_cut.operator("object.easymold_add_symmetric_cut", text="Simetrik Kesim", icon='MOD_MIRROR')
        r_cut.operator("object.easymold_apply_symmetric_cuts", text="Kesimleri Uygula", icon='CHECKMARK')

        r_sim = layout.row(align=True)
        r_sim.operator("object.easymold_simulate_top3_candidates", text="Kalıbı Simüle Et (25->3)", icon='PLAY')
        r_sim.operator("object.easymold_usability_test", text="Test Et", icon='CHECKBOX_HLT')

        r_exp = layout.row(align=True)
        r_exp.operator("object.easymold_wizard_explode_toggle", text="Patlat", icon='MOD_EXPLODE').explode = True
        r_exp.operator("object.easymold_wizard_explode_toggle", text="Birleştir", icon='SNAP_ON').explode = False
        r_exp.operator("object.easymold_draft_heatmap", text="Isı", icon='COLOR')
        r_exp.operator("object.easymold_paint_anatomical_regions", text="Bölge", icon='GROUP_VCOL')

        r_bed = layout.row(align=True)
        r_bed.operator("object.easymold_wizard_print_layout", text="Yatay Diz (Baskı)", icon='MESH_GRID').arrange = True
        r_bed.operator("object.easymold_wizard_print_layout", text="Montaja Dön", icon='LOOP_BACK').arrange = False

        # v2.8.0: X-Ray / Mesh / Wireframe View Controls + HTML Assembly Guide right in Easy Mode!
        r_view = layout.row(align=True)
        r_view.operator("object.easymold_set_view_mode", text="Normal", icon='SHADING_SOLID').mode = 'NORMAL'
        r_view.operator("object.easymold_set_view_mode", text="X-Ray", icon='XRAY').mode = 'XRAY'
        r_view.operator("object.easymold_set_view_mode", text="Mesh", icon='SHADING_WIRE').mode = 'MESH'
        r_view.operator("object.easymold_set_view_mode", text="Tel", icon='MESH_DATA').mode = 'WIREFRAME'

        r_guide = layout.row(align=True)
        r_guide.operator("object.easymold_export_assembly_guide", text="Montaj Kılavuzu (HTML + BOM)", icon='HELP')

        r_anim = layout.row(align=True)
        r_anim.scale_y = 1.15
        r_anim.operator("object.easymold_wizard_animation", text="Kurulum / Ayırma Animasyonu", icon='ACTION').mode = 'CYCLE'

        # v3.2.0 & v3.4.0: Minimum-Piece Auto-Optimizer + Selected Pieces True Geometric Join / Interlocks
        b_opt = layout.box()
        b_opt.operator("object.easymold_optimize_min_demoldable", text="En Az Parçayla Optimize Et (2→4→Lokal)", icon='AUTO')
        b_opt.operator("object.easymold_generate_regional_freeform_mold", text="Bölgesel & Serbest Kalıp (QA Onaylı)", icon='MOD_EXPLODE')
        b_opt.operator("object.easymold_freeform_cut_selected_piece", text="Seçili Parçaları Çizgilerle Kes (X/Y/Z/Simetrik)", icon='SCULPTMODE_HLT')
        r_v6 = b_opt.row(align=True)
        r_v6.operator("object.easymold_draft_prototype_test", text="Taslak Test (G1–G7)", icon='VIEWZOOM')
        r_v6.operator("object.easymold_hybrid_compare_workflows", text="Hibrit 3-Yöntem", icon='PRESET')
        r_v71 = b_opt.row(align=True)
        r_v71.operator("object.easymold_plan_parting_candidates", text="Kesim Planla (v7.1)", icon='MOD_DECIM')
        r_v71.operator("object.easymold_export_failure_diagnostics", text="Hata Tanı JSON", icon='FILE_TEXT')
        b_opt.operator("object.easymold_build_silicone_mother_mold", text="Silikon + Mother Mold Kabuğu Oluştur", icon='MOD_SOLIDIFY')
        r_jn = b_opt.row(align=True)
        r_jn.prop(props, "merge_joint_mode", text="")
        r_jn.prop(props, "merge_glue_clearance_mm", text="mm")
        b_opt.operator("object.easymold_merge_selected_pieces", text="Seçili Parçaları Birleştir / Kilit Ekle", icon='MOD_BOOLEAN')

        # Export Row
        b3 = layout.box()
        b3.row().prop(props, "export_format", expand=True)
        r3 = b3.row()
        r3.scale_y = 1.25
        r3.operator("object.easymold_wizard_export", text="Dışa Aktar", icon='EXPORT')

        # Compact Status, Copyable Detailed Test Report & Targeted Auto-Fix (v7.2.0)
        short_st = getattr(scene, "easymold_wizard_short_status", "")
        short_adv = getattr(scene, "easymold_wizard_short_advice", "")
        qa_detail_txt = getattr(scene, "easymold_qa_detailed_report_text", "")
        if short_st:
            sbox = layout.box()
            sbox.alert = ("FAIL" in short_st or "Hata" in short_st or "ENGELLENDİ" in short_st)
            _wrap_label(sbox, short_st[:240], icon='ERROR' if sbox.alert else 'INFO', width=36)
            # 1-Click Copy & Save TXT for Test Et / QA error text!
            r_cpy = sbox.row(align=True)
            r_cpy.operator("object.easymold_copy_qa_report", text="Raporu Kopyala", icon='COPYDOWN')
            r_cpy.operator("object.easymold_save_qa_report_txt", text="TXT Kaydet", icon='FILE_TEXT')
            if sbox.alert:
                r_af = sbox.row(align=True)
                r_af.scale_y = 1.15
                r_af.operator("object.easymold_autofix_locked_parts", text="Sorunlu Parçayı Otomatik Düzelt", icon='MODIFIER')
                r_af.operator("object.easymold_restore_mold_version", text="Geri Al", icon='LOOP_BACK')
        # v7.0.0 / v7.2.0: Display compared adaptive candidates & alternatives when available
        cand_raw = scene.get("easymold_adaptive_candidates_json", "")
        if cand_raw:
            try:
                cdata = json.loads(cand_raw)
                alts = cdata.get("alternatives") or []
                if alts:
                    cbox = layout.box()
                    cbox.label(text=f"Kıyaslanan Adaylar ({len(cdata.get('candidates', []))}):", icon='PRESET')
                    for a in alts[:2]:
                        st_lbl = "PASS" if a.get("production_ready") else ("ALT" if a.get("recommended_operator") else "FAIL")
                        pcs_lbl = f"{a.get('piece_count')}p" if a.get("piece_count") else "Otomatik"
                        _wrap_label(cbox, f"[{st_lbl}] {a.get('title_tr', a.get('strategy_id', ''))[:42]} ({pcs_lbl})", width=36)
            except Exception:
                pass
        if short_adv:
            abox = layout.box()
            _wrap_label(abox, f"Öneri: {short_adv[:200]}", icon='LIGHT', width=36)
            rec_act = getattr(scene, "easymold_wizard_rec_action", "")
            if rec_act:
                r_rec = abox.row(align=True)
                r_rec.operator("object.easymold_apply_recommendation", text="Öneriyi Uygula", icon='CHECKMARK').action_type = rec_act
                r_rec.operator("object.easymold_restore_mold_version", text="Geri Al", icon='LOOP_BACK')

        # Inline Error Reporter actions if wizard encountered an error
        if vset is not None and vset.last_error_report_text:
            ebox = layout.box()
            ebox.alert = True
            ebox.label(text="Hata Tespit Edildi", icon='ERROR')
            erow = ebox.row(align=True)
            erow.operator("object.easymold_copy_error_report", text="Kopyala", icon='COPYDOWN')
            erow.operator("object.easymold_download_error_txt", text="TXT İndir", icon='FILE_TEXT')
            ebox.operator("object.easymold_auto_fix_error", text="Otomatik Düzelt (Auto-Fix)", icon='MODIFIER')

        layout.separator()
        adv = layout.row()
        adv.operator("object.easymold_toggle_simple_mode", text="Gelişmiş Moda Geç", icon='PREFERENCES').enable = False


class VIEW3D_PT_easymold(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'EasyMold'
    bl_label = 'Mold Generator'

    @classmethod
    def poll(cls, context):
        props = getattr(getattr(context, "scene", None), "easymold_props", None)
        return not bool(getattr(props, "simple_mode", False))

    def draw_header(self, context):
        row = self.layout.row(align=True)
        row.scale_x = 0.75
        is_tr = i18n.is_tr()
        op_tr = row.operator("easymold.set_language", text="TR", depress=is_tr)
        op_tr.lang = 'TR'
        op_en = row.operator("easymold.set_language", text="EN", depress=not is_tr)
        op_en.lang = 'EN'

    def draw(self, context):
        layout = self.layout
        props = context.scene.easymold_props
        wm = context.window_manager

        if wm.easymold_running:
            layout.progress(factor=wm.easymold_progress, type='BAR', text=wm.easymold_status)
            layout.label(text=tr("Press Esc to cancel"), icon='CANCEL')
            return

        wrow = layout.row()
        wrow.operator("object.easymold_toggle_simple_mode", text="Kolay Moda Dön (Sihirbaz)", icon='AUTO').enable = True

        source = utils.resolve_source(context.active_object)
        if source is None:
            layout.label(text=tr("Select a mesh object"), icon='INFO')
        else:
            extras = utils.tray_members(source, context.selected_objects, props)
            if extras:
                box = layout.box()
                box.label(
                    text=trf("{name} + {n} more in one mold", "{name} + {n} nesne tek kalıpta",
                             name=source.name, n=len(extras)),
                    icon='MESH_DATA',
                )
                box.row(align=True).prop(props, "tray_arrange", expand=True)
                box.prop(props, "tray_gap", text=tr("Spacing"))
                limit = -props.silicone_thickness if props.mold_type == 'SILICONE_SHELL' else 1.0
                if props.tray_gap < limit:
                    box.label(
                        text=trf("Spacing is limited to {limit:g}", "Aralık en az {limit:g} olabilir", limit=limit),
                        icon='ERROR',
                    )
            else:
                layout.label(text=source.name, icon='MESH_DATA')
        row = layout.row(align=True)
        preset_label = bpy.types.EASYMOLD_MT_presets.bl_label
        row.menu("EASYMOLD_MT_presets", text=tr(preset_label) if preset_label == "Presets" else preset_label,
                 icon='PRESET')
        row.operator("easymold.add_preset", text="", icon='ADD')
        row.operator("easymold.add_preset", text="", icon='REMOVE').remove_active = True
        layout.prop(props, "mold_type", text="")

        has_layout = source is not None and utils.find_layout(source) is not None
        box = layout.box()
        if has_layout:
            box.label(text=tr("Layout: click an element to edit it"), icon='EDITMODE_HLT')
            self.draw_elements(box, context, props, utils.find_layout(source))
            self.draw_selected(box, context, props)
            row = box.row(align=True)
            row.operator("object.easymold_edit_layout", text=tr("Show"), icon='HIDE_OFF').reset = False
            row.operator("object.easymold_edit_layout", text=tr("Reset"), icon='FILE_REFRESH').reset = True
            row.operator("object.easymold_remove_layout", text="", icon='TRASH')
        else:
            box.operator("object.easymold_edit_layout", text=tr("Edit Layout (optional)"),
                         icon='EDITMODE_HLT').reset = True

        self.draw_preview(layout, wm)
        row = layout.row()
        row.scale_y = 1.5
        row.operator("object.easymold_generate", text=tr("Generate Mold"), icon='MOD_BOOLEAN')

    @staticmethod
    def draw_elements(box, context, props, lay):
        """One row per kind of element the mold uses: how many, a + to add one, and a button per element."""
        f = _flags(props)
        kinds = []
        if not f['box'] and props.use_keys:
            kinds.append(('KEY', tr("Keys")))
        if props.clamp_method == 'SCREW' and (f['direct'] or f['shell']) and f['split']:
            kinds.append(('BOLT', tr("Bolts")))
        if not f['box'] and props.use_sprues:
            kinds += [('POUR', tr("Pour Holes")), ('VENT', tr("Vents"))]
        if f['silicone']:
            kinds.append(('BLOCKER', tr("Blockers")))
        active = context.active_object
        col = box.column(align=True)
        for role, title in kinds:
            items = sorted((o for o in lay.objects if o.get(utils.ROLE) == role), key=lambda o: o.name)
            row = col.row(align=True)
            row.label(text=f"{title} ({len(items)})")
            row.operator("object.easymold_add_marker", text=tr("Add"), icon='ADD').role = role
            if items:
                grid = col.grid_flow(columns=6, align=True)
                for n, obj in enumerate(items, 1):
                    op = grid.operator("object.easymold_select_element", text=str(n), depress=obj == active)
                    op.name = obj.name
            col.separator()
        others = [o for o in lay.objects if o.get(utils.ROLE) in ('CORE', 'PARTING_SURFACE', 'PARTING', 'SPLIT_PLANE')]
        if others:
            row = col.row(align=True)
            for obj in others:
                role = obj.get(utils.ROLE)
                if role == 'SPLIT_PLANE':
                    ax = obj.get(utils.SPLIT_AXIS_PROP, "")
                    label = trf("Split {ax}", "Kesim {ax}", ax=ax)
                else:
                    label = tr(utils.ROLE_NAMES[role])
                op = row.operator("object.easymold_select_element", text=label, depress=obj == active)
                op.name = obj.name

    @staticmethod
    def draw_selected(box, context, props):
        """The selected element: what it is, its size in mm, and buttons to move / resize / delete it."""
        obj = context.active_object
        if obj is None or utils.layout_of(obj) is None or obj.get(utils.ROLE) not in utils.ROLE_NAMES:
            box.label(text=tr("Nothing selected"), icon='RESTRICT_SELECT_ON')
            return
        role = obj.get(utils.ROLE)
        sub = box.box()
        role_label = tr(utils.ROLE_NAMES[role])
        if role == 'SPLIT_PLANE':
            role_label = f"{role_label} ({obj.get(utils.SPLIT_AXIS_PROP, '')})"
        sub.label(text=trf("Selected: {name}", "Seçili: {name}", name=role_label), icon='RESTRICT_SELECT_OFF')
        if role in ('KEY', 'POUR', 'VENT'):
            sub.prop(obj, "easymold_radius", text=tr("Radius"))
        elif role == 'BOLT':
            sub.label(text=trf("Size: Bolt Diameter ({d:g})", "Boyut: Cıvata Çapı ({d:g} mm)", d=props.bolt_diameter))
        if role == 'PARTING_SURFACE':
            sub.label(text=tr("Tab, then move its vertices"), icon='INFO')
            sub.label(text=tr("(O = proportional editing)"))
        row = sub.row(align=True)
        row.operator("object.easymold_transform_element", text=tr("Move"), icon='VIEW_PAN').mode = 'MOVE'
        if role in ('KEY', 'POUR', 'VENT', 'BLOCKER'):
            row.operator("object.easymold_transform_element", text=tr("Size"), icon='FULLSCREEN_ENTER').mode = 'SIZE'
        if role == 'BLOCKER':
            row.operator("object.easymold_transform_element", text=tr("Rotate"), icon='DRIVER_ROTATIONAL_DIFFERENCE'
                         ).mode = 'ROTATE'
        if role in utils.MARKERS + ('BLOCKER', 'CORE'):
            row.operator("object.easymold_delete_element", text="", icon='TRASH')
        hint = {'KEY': "Stays on the split plane", 'BOLT': "Stays on the split plane",
                'VENT': "Stays on the top of the object", 'BLOCKER': "Cover the hole with it",
                'CORE': "Move it only (it keeps its prints)", 'PARTING': "Move it up or down",
                'SPLIT_PLANE': "Move along the split axis"}.get(role)
        if role == 'POUR':
            below = props.mold_type == 'DIRECT' and props.pour_entry == 'BOTTOM'
            hint = "Where it enters the part, on the split plane" if below else "Stays on the top of the object"
        if hint:
            sub.label(text=tr(hint), icon='INFO')

    @staticmethod
    def draw_preview(layout, wm):
        row = layout.row(align=True)
        row.prop(wm, "easymold_preview", text=tr("Preview"), toggle=True,
                 icon='HIDE_OFF' if wm.easymold_preview else 'HIDE_ON')
        row.prop(wm, "easymold_auto_preview", text=tr("Auto Preview"), toggle=True, icon='FILE_REFRESH')
        summary, misfit, error, building, progress, step = preview.status()
        col = layout.column(align=True)
        if error:
            col.label(text=error, icon='ERROR')
        if wm.easymold_preview and summary:
            col.label(text=summary, icon='INFO')
        if wm.easymold_preview and misfit:
            col.alert = True
            col.label(
                text=trf("Too big for the bed: {items}", "Tablaya sığmıyor: {items}",
                         items=", ".join(misfit[:2]) + (" ..." if len(misfit) > 2 else "")),
                icon='ERROR',
            )
        if building:
            row = layout.row(align=True)
            row.progress(factor=progress, type='BAR',
                         text=trf("Preview: {step}...", "Önizleme: {step}...", step=step))
            row.operator("object.easymold_stop_preview", text="", icon='CANCEL')


class _SubPanel:
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'EasyMold'
    bl_parent_id = 'VIEW3D_PT_easymold'

    @classmethod
    def poll(cls, context):
        props = getattr(getattr(context, "scene", None), "easymold_props", None)
        if bool(getattr(props, "simple_mode", False)):
            return False
        return not context.window_manager.easymold_running


class VIEW3D_PT_easymold_usability(_SubPanel, bpy.types.Panel):
    bl_label = "Usability & Check"

    def draw_header(self, context):
        if i18n.is_tr():
            self.layout.label(text="", icon='CHECKMARK')

    def draw(self, context):
        layout = self.layout
        props = context.scene.easymold_props
        source = utils.resolve_source(context.active_object)

        # Manufacturing Profile selector
        pbox = layout.box()
        pbox.prop(props, "manufacturing_profile", text=tr("Manufacturing Profile"))
        if props.manufacturing_profile in ('FLEXIBLE_SILICONE', 'CUT_SILICONE', 'REINFORCED_MOLD'):
            row = pbox.row(align=True)
            row.prop(props, "silicone_max_stretch", text=tr("Max Stretch (mm)"))
            row.prop(props, "silicone_shore_hardness", text=tr("Shore A Hardness"))

        # Quick check + Auto-Optimize + Real 3D Demold Simulation
        row = layout.row(align=True)
        row.operator("object.easymold_check_usability", text=tr("Check Usability"), icon='VIEWZOOM')
        row.operator("object.easymold_auto_optimize", text=tr("Auto-Optimize Split"), icon='SHADERFX')

        sim_row = layout.row(align=True)
        sim_row.scale_y = 1.2
        sim_row.operator("object.easymold_demold_sim", text=tr("Simulate Demolding"), icon='PHYSICS')
        sim_row.prop(props, "show_demold_overlay", text="", icon='HIDE_OFF' if props.show_demold_overlay else 'HIDE_ON')

        # --- Stage 2 Real Rigid-Body Demolding Simulation Report ---
        sim = demolding_engine.get_demold_report(source)
        if sim is not None:
            sbox = layout.box()
            s_icon = {'PASS': 'CHECKMARK', 'WARNING': 'ERROR', 'FAIL': 'CANCEL'}[sim.overall_status]
            hdr = sbox.row()
            if sim.overall_status != 'PASS':
                hdr.alert = (sim.overall_status == 'FAIL')
            hdr.label(text=f"{tr('Rigid-Body Demold Simulation')}: {sim.overall_status}", icon=s_icon)
            if sim.is_approximate:
                _wrap_label(sbox, tr("Approx. flexible estimate (not FEA)"), icon='INFO')

            # Per-piece results
            pcol = sbox.column(align=True)
            for pr in sim.pieces:
                r = pcol.row()
                if pr.status == 'FAIL':
                    r.alert = True
                ico = {'PASS': 'CHECKMARK', 'WARNING': 'ERROR', 'FAIL': 'CANCEL'}[pr.status]
                txt = f"[{pr.status}] {pr.piece_name}: {pr.detail_tr if i18n.is_tr() else pr.detail_en}"
                _wrap_label(r, txt, icon=ico, width=36)

            # Separate Product Extraction result
            if sim.product_extraction is not None:
                pe = sim.product_extraction
                pe_box = sbox.box()
                pe_hdr = pe_box.row()
                if pe.status == 'FAIL':
                    pe_hdr.alert = True
                pe_ico = {'PASS': 'CHECKMARK', 'WARNING': 'ERROR', 'FAIL': 'CANCEL'}[pe.status]
                pe_hdr.label(text=f"{tr('Product Extraction')}: {pe.status}", icon=pe_ico)
                _wrap_label(pe_box, pe.detail_tr if i18n.is_tr() else pe.detail_en, width=36)

            # Hardware / Channel collision issues
            if sim.hardware_issues:
                hbox = sbox.box()
                hbox.label(text=f"{tr('Hardware & Channels')} ({len(sim.hardware_issues)})", icon='TOOL_SETTINGS')
                for hi in sim.hardware_issues[:6]:
                    hr = hbox.row()
                    hr.alert = (hi.severity == 'FAIL')
                    _wrap_label(hr, hi.detail_tr if i18n.is_tr() else hi.detail_en,
                                icon='CANCEL' if hi.severity == 'FAIL' else 'ERROR', width=36)

            # Auto-fix suggestions (non-destructive)
            if sim.suggestions:
                fbox = sbox.box()
                fbox.label(text=tr("Auto-Fix Suggestions"), icon='LIGHT')
                for sug in sim.suggestions[:4]:
                    _wrap_label(fbox, sug.detail_tr if i18n.is_tr() else sug.detail_en, width=36)
        elif source is not None and utils.find_result(source) is None:
            _wrap_label(layout, tr("Generate the mold first to run 3D simulation"), icon='INFO')

        # --- Quick pre-generation surface usability check ---
        report = utils.get_usability_report(source)
        if report is None:
            if sim is None:
                _wrap_label(layout, tr("Run a check to analyze demoldability"), icon='INFO')
            return

        grade_info = {
            'EXCELLENT': ("Status: Excellent", 'CHECKMARK', False),
            'GOOD': ("Status: Good", 'INFO', False),
            'CAUTION': ("Status: Caution", 'ERROR', True),
            'LOCKED': ("Status: Locked / Difficult", 'CANCEL', True),
        }[report['grade']]

        box = layout.box()
        head = box.row()
        if grade_info[2]:
            head.alert = True
        head.label(text=f"{tr(grade_info[0])}  ({report['score']}/100)", icon=grade_info[1])
        box.progress(factor=report['score'] / 100.0, type='BAR', text=f"{tr('Demoldability')}: {report['score']}%")

        col = box.column(align=True)
        col.label(text=f"{tr('Releases cleanly')}: {report['ok_pct'] * 100:.0f}%")
        col.label(text=f"{tr('Zero draft (tight)')}: {report['no_draft_pct'] * 100:.0f}%")
        row_uc = col.row()
        if report['undercut_pct'] > 0.02:
            row_uc.alert = True
        row_uc.label(text=f"{tr('Undercut (locked)')}: {report['undercut_pct'] * 100:.0f}%")
        col.label(text=f"{tr('Air traps detected')}: {report['air_traps']} ({tr('Vents')}: {report['vent_count']})")
        if report['open_edges']:
            col.label(text=f"{tr('Open mesh edges')}: {report['open_edges']}", icon='ERROR')
        col.label(
            text=f"{tr('Print bed')}: {tr('Fits bed') if report['fits_bed'] else tr('Too big for bed')}",
            icon='CHECKMARK' if report['fits_bed'] else 'ERROR',
        )

        if report['recommendations']:
            rec_box = layout.box()
            rec_box.label(text=tr("Recommendations"), icon='LIGHT')
            for en_txt, tr_txt in report['recommendations']:
                _wrap_label(rec_box, tr_txt if i18n.is_tr() else en_txt, width=36)


class VIEW3D_PT_easymold_master(_SubPanel, bpy.types.Panel):
    bl_label = "Master"

    def draw(self, context):
        layout = self.layout
        props = context.scene.easymold_props
        f = _flags(props)
        layout.prop(props, "repair_mode", text=tr("Repair"))
        layout.prop(props, "shrinkage", text=tr("Shrinkage"))
        if not f['two']:  # a 2-part mold keeps the master as it is
            layout.prop(props, "auto_orient", text=tr("Auto Orient"))
        if f['silicone']:
            if not f['two']:
                layout.prop(props, "flat_base", text=tr("Flat Pour Opening"))
            if props.flat_base and not f['two']:
                col = layout.column(align=True)
                col.prop(props, "plug_height", text=tr("Plug Height"))
                col.prop(props, "plug_min_width", text=tr("Min Opening Width"))
            row = layout.row(align=True)
            row.prop(props, "fill_holes", text=tr("Block Through-Holes"))
            if props.fill_holes:
                row.prop(props, "blocker_thickness", text="")
        layout.prop(props, "analyze_undercuts", text=tr("Analyze Undercuts"))


class VIEW3D_PT_easymold_mold(_SubPanel, bpy.types.Panel):
    bl_label = "Mold"

    def draw(self, context):
        layout = self.layout
        props = context.scene.easymold_props
        f = _flags(props)
        col = layout.column(align=True)
        if f['direct']:
            col.prop(props, "margin", text=tr("Block Margin"))
            layout.prop(props, "core_object", text=tr("Core"))
            if props.core_object is None:
                layout.prop(props, "auto_core", text=tr("Auto Core"))
                if props.auto_core and props.mold_parts == '1':
                    layout.label(text=tr("Auto Core needs 2 or 4 parts"), icon='ERROR')
        else:
            col.prop(props, "silicone_thickness", text=tr("Silicone Thickness"))
            col.prop(props, "wall_thickness", text=tr("Wall Thickness"))
            col.prop(props, "base_thickness", text=tr("Base Thickness"))
            col.prop(props, "lip_height", text=tr("Lip Height"))
            if f['two']:
                layout.prop(props, "include_master", text=tr("Print Master with Sprue"))
                box = layout.box()
                box.prop(props, "parting_auto", text=tr("Auto Parting Line"))
                if not props.parting_auto:
                    box.prop(props, "parting_height", text=tr("Parting Height"))
                box.prop(props, "curved_parting", text=tr("Curved Parting"))
                box.prop(props, "use_keys", text=tr("Registration Keys"))
                if props.use_keys:
                    box.row().prop(props, "key_shape", expand=True)
                    box.prop(props, "key_radius", text=tr("Key Radius"))
            else:
                layout.prop(props, "include_master", text=tr("Print Master on Base"))
            if f['shell']:
                layout.prop(props, "silicone_anchors", text=tr("Silicone Anchors"))
                row = layout.row(align=True)
                row.prop(props, "voxel_size", text=tr("Resolution"))
                row.prop(props, "fast_surfaces", text=tr("Fast"))
        self.draw_clamping(layout, props, f)

    @staticmethod
    def draw_clamping(layout, props, f):
        box = layout.box()
        box.prop(props, "clamp_method", text=tr("Clamping"))
        method = props.clamp_method
        if method == 'SCREW':
            col = box.column(align=True)
            col.prop(props, "bolt_diameter", text=tr("Bolt Diameter"))
            col.prop(props, "bolt_clearance", text=tr("Bolt Clearance"))
            col.prop(props, "use_nut_pockets", text="Altıgen Somun Yuvası")
            if f['direct']:
                col.prop(props, "bolt_count", text=tr("Bolts per Edge"))
        elif method == 'CLIP':
            box.prop(props, "clip_size", text=tr("Clip Size"))
            if not (f['shell'] and f['split']):  # otherwise it is in the Parts panel
                box.prop(props, "flange_width", text=tr("Flange Width"))
        elif method == 'BAND':
            if f['shell']:
                box.label(text=tr("Bands can't hold a shell's base"), icon='ERROR')
            else:
                box.prop(props, "band_width", text=tr("Band Width"))
        if f['direct'] and not f['split'] and method != 'NONE':
            box.label(text=tr("A 1-part mold has nothing to clamp"), icon='INFO')


class VIEW3D_PT_easymold_parts(_SubPanel, bpy.types.Panel):
    bl_label = "Parts"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.scene.easymold_props.mold_type not in ('SILICONE_BOX',
                                                                                         'SILICONE_TWO_PART')

    def draw(self, context):
        layout = self.layout
        props = context.scene.easymold_props
        f = _flags(props)
        layout.row().prop(props, "mold_parts", expand=True)
        if not f['split']:
            return
        if f['direct'] and props.mold_parts == 'CUSTOM':
            box = layout.box()
            total = (props.cuts_x + 1) * (props.cuts_y + 1) * (props.cuts_z + 1)
            box.label(
                text=trf("Grid: {x}x{y}x{z} = {n} pieces", "Izgara: {x}x{y}x{z} = {n} parça",
                         x=props.cuts_x + 1, y=props.cuts_y + 1, z=props.cuts_z + 1, n=total),
                icon='MESH_GRID',
            )
            row = box.row(align=True)
            row.prop(props, "cuts_x", text=tr("Cuts X"))
            row.prop(props, "cuts_y", text=tr("Cuts Y"))
            row.prop(props, "cuts_z", text=tr("Cuts Z"))
        else:
            if not (f['shell'] and props.mold_parts == '4'):
                layout.prop(props, "split_axis", text=tr("Split Axis"))
            if f['direct'] and props.mold_parts == '2':
                layout.prop(props, "curved_parting", text=tr("Curved Parting"))
            if not (f['direct'] and props.mold_parts == '2' and props.curved_parting):
                col = layout.column(align=True)
                col.prop(props, "split_offset", text=tr("Split Position (%)"))
                if props.mold_parts == '4':
                    col.prop(props, "split_offset_2", text=tr("2nd Split Position (%)"))
        if f['shell']:
            if props.mold_parts == '4':
                layout.label(text=tr("Splits along X and Y"))
            elif props.split_axis == 'Z':
                layout.label(text=tr("Use X or Y for a shell mold"), icon='ERROR')
            col = layout.column(align=True)
            col.prop(props, "flange_width", text=tr("Flange Width"))
            col.prop(props, "flange_thickness", text=tr("Flange Thickness"))

        box = layout.box()
        box.prop(props, "use_keys", text=tr("Registration Keys"))
        if props.use_keys:
            box.row().prop(props, "key_shape", expand=True)
            col = box.column(align=True)
            col.prop(props, "pin_diameter_mm", text="Hizalama Pimi Çapı (mm)")
            col.prop(props, "vent_diameter_mm", text="Hava Deliği Çapı (mm)")
            col.prop(props, "key_radius", text=tr("Key Radius"))
            col.prop(props, "key_tolerance", text=tr("Key Tolerance"))

        if f['direct']:
            dbox = layout.box()
            dbox.label(text=tr("Free / Diagonal Cut"), icon='MOD_DECIM')
            row = dbox.row(align=True)
            row.operator("object.easymold_add_cut_plane", text=tr("Add Cut Plane"), icon='MESH_PLANE')
            row.operator("object.easymold_slice_piece", text=tr("Slice Piece + Bolts"), icon='SCULPTMODE_HLT')


class VIEW3D_PT_easymold_sealing(_SubPanel, bpy.types.Panel):
    bl_label = "Sealing & Demolding"

    @classmethod
    def poll(cls, context):
        f = _flags(context.scene.easymold_props)
        return super().poll(context) and f['direct'] and f['split']

    def draw(self, context):
        layout = self.layout
        props = context.scene.easymold_props
        box = layout.box()
        box.prop(props, "sealing_type", text=tr("Sealing Layer"))
        if props.sealing_type != 'NONE':
            col = box.column(align=True)
            col.prop(props, "sealing_width", text=tr("Sealing Width"))
            col.prop(props, "sealing_depth", text=tr("Sealing Depth"))

        box = layout.box()
        box.prop(props, "use_pry_slots", text=tr("Pry Slots (Easy Open)"))
        if props.use_pry_slots:
            col = box.column(align=True)
            col.prop(props, "pry_slot_width", text=tr("Pry Slot Width"))
            col.prop(props, "pry_slot_depth", text=tr("Pry Slot Depth"))

        mbox = layout.box()
        mbox.prop(props, "outer_mark_style", text="Dış Yüzey İşareti")
        if props.outer_mark_style != 'NONE':
            mcol = mbox.column(align=True)
            mcol.prop(props, "outer_mark_depth_mm", text="İşaret Derinliği (mm)")
            mcol.prop(props, "outer_mark_size_mm", text="İşaret Boyutu (mm)")


class VIEW3D_PT_easymold_pouring(_SubPanel, bpy.types.Panel):
    bl_label = "Pouring"

    @classmethod
    def poll(cls, context):
        f = _flags(context.scene.easymold_props)
        return super().poll(context) and (f['shell'] or f['split'] or f['two'])

    def draw_header(self, context):
        self.layout.prop(context.scene.easymold_props, "use_sprues", text="")

    def draw(self, context):
        layout = self.layout
        props = context.scene.easymold_props
        layout.active = props.use_sprues
        if _flags(props)['direct']:
            layout.prop(props, "pour_entry", text=tr("Pour Entry"))
        layout.row().prop(props, "pour_style", expand=True)
        col = layout.column(align=True)
        col.prop(props, "sprue_radius", text=tr("Pour Hole Radius"))
        if props.pour_style == 'FUNNEL':
            if _flags(props)['two']:
                col.prop(props, "sprue_height", text=tr("Funnel Depth"))
            else:
                col.prop(props, "sprue_height", text=tr("Sprue Height"))
                col.prop(props, "funnel_width", text=tr("Funnel Top Radius"))
        cast = _flags(props)['direct'] or _flags(props)['two']  # the holes touch the cast part
        if cast:
            col.prop(props, "pour_tip", text=tr("Entry Tip"))
        col.prop(props, "vent_count", text=tr("Vents"))
        if props.vent_count:
            col.prop(props, "vent_radius", text=tr("Vent Radius"))
            if cast:
                col.prop(props, "vent_tip", text=tr("Vent Tip"))
            if _flags(props)['direct']:
                layout.prop(props, "vent_route", text=tr("Vent Path"))


class VIEW3D_PT_easymold_output(_SubPanel, bpy.types.Panel):
    bl_label = "Output"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        props = context.scene.easymold_props
        col = self.layout.column(align=True)
        col.prop(props, "boolean_solver", text=tr("Boolean Solver"))
        col.prop(props, "explode", text=tr("Separate Parts"))
        box = self.layout.box()
        box.label(text=tr("Print Bed"), icon='MESH_GRID')
        col = box.column(align=True)
        col.prop(props, "bed_x", text=tr("Bed X"))
        col.prop(props, "bed_y", text=tr("Bed Y"))
        col.prop(props, "bed_z", text=tr("Height"))
        box.prop(props, "split_to_fit", text=tr("Split to Fit"))
        # Session cache: what Generate keeps to regenerate faster.
        objects, surfaces, size = utils.cache_info()
        box = self.layout.box()
        row = box.row()
        row.label(text=tr("Cache"), icon='FILE_CACHE')
        row.operator("object.easymold_clear_cache", text=tr("Clear Cache"), icon='TRASH')
        if objects or surfaces or size:
            box.label(text=trf(
                "{o} object(s), {s} surface(s), about {mb:.0f} MB",
                "{o} nesne, {s} yüzey, yaklaşık {mb:.0f} MB",
                o=objects, s=surfaces, mb=size / 2 ** 20,
            ))
        else:
            box.label(text=tr("Empty"))


class VIEW3D_PT_easymold_material(_SubPanel, bpy.types.Panel):
    bl_label = "Material"

    def draw(self, context):
        props = context.scene.easymold_props
        layout = self.layout
        direct = props.mold_type == 'DIRECT'

        col = layout.column(align=True)
        col.prop(props, "silicone_density", text=tr("Density"))
        row = col.row(align=True)
        row.prop(props, "mix_a", text=tr("A"))
        row.prop(props, "mix_b", text=tr("B"))
        col.row(align=True).prop(props, "mix_by", expand=True)
        col.prop(props, "waste", text=tr("Extra"))
        col.prop(props, "silicone_price", text=tr("Price / kg"))
        if not direct:
            col = layout.column(align=True)
            col.prop(props, "cast_density", text=tr("Cast Density"))
            col.prop(props, "cast_price", text=tr("Cast Price / kg"))

        source = utils.resolve_source(context.active_object)
        result = utils.find_result(source) if source is not None else None
        if result is None:
            layout.label(text=tr("Generate the mold to see the amounts"), icon='INFO')
            return
        box = layout.box()
        volume = result.get("easymold_volume", 0.0)
        if volume:
            need = utils.silicone_needs(props, volume)
            box.label(text=f"{tr('Silicone')}: {need['ml']:.0f} ml = {need['g']:.0f} g", icon='MOD_FLUID')
            box.label(text=f"A: {need['a']:.0f} {need['unit']}    B: {need['b']:.0f} {need['unit']}")
            if need['cost']:
                box.label(text=f"{tr('Cost')}: {need['cost']:.2f}")
        cast = result.get("easymold_cast_volume", 0.0)
        if cast and not direct:
            need = utils.cast_needs(props, cast)
            text = f"{tr('Each cast')}: {need['ml']:.0f} ml = {need['g']:.0f} g"
            if need['cost']:
                text += f" ({need['cost']:.2f})"
            box.label(text=text, icon='DUPLICATE')


class VIEW3D_PT_easymold_materials_cast(_SubPanel, bpy.types.Panel):
    bl_label = "Materials & Casting"

    def draw(self, context):
        layout = self.layout
        props = context.scene.easymold_props
        mprof = material_profiles.get_active_mold_profile(props)
        cprof = material_profiles.get_active_cast_profile(props)
        compat = material_profiles.check_material_compatibility(mprof, cprof)

        box_m = layout.box()
        box_m.prop(props, "mold_material", text=tr("Mold Material"))
        box_m.label(text=f"HDT: {mprof.heat_resistance_c:.0f}°C | Min wall: {mprof.recommended_min_wall_mm:.1f} mm ({mprof.data_source})")
        col = box_m.column(align=True)
        col.prop(props, "mold_heat_limit_c", text=tr("Mold Heat Limit (°C)"))
        col.prop(props, "mold_min_wall_mm", text=tr("Min Wall Override (mm)"))

        box_c = layout.box()
        box_c.prop(props, "cast_material", text=tr("Cast Material"))
        box_c.label(text=f"{cprof.viscosity_cp:.0f} cP | {cprof.pour_temp_c:.0f}°C | Shrink: {cprof.shrinkage_pct:g}% ({cprof.data_source})")
        col = box_c.column(align=True)
        col.prop(props, "cast_viscosity_cp", text=tr("Cast Viscosity (cP)"))
        col.prop(props, "cast_pour_temp_c", text=tr("Pour Temp (°C)"))

        if compat['status'] != 'PASS':
            cbox = layout.box()
            cbox.alert = (compat['status'] == 'FAIL')
            for w in (compat['warnings_tr'] if i18n.is_tr() else compat['warnings_en']):
                _wrap_label(cbox, w, icon='CANCEL' if compat['status'] == 'FAIL' else 'ERROR', width=36)

        layout.operator("object.easymold_reset_material_defaults", text=tr("Restore Defaults"), icon='FILE_REFRESH')


class VIEW3D_PT_easymold_smart_casting(_SubPanel, bpy.types.Panel):
    bl_label = "Smart Casting Design"

    def draw(self, context):
        layout = self.layout
        source = utils.resolve_source(context.active_object)

        row = layout.row()
        row.scale_y = 1.3
        row.operator("object.easymold_smart_mold", text=tr("Create Smart Mold"), icon='AUTO')

        arow = layout.row(align=True)
        arow.operator("object.easymold_analyze_casting", text=tr("Analyze Pour & Vents"), icon='MOD_FLUID').apply_recommended = False
        arow.operator("object.easymold_analyze_casting", text="", icon='CHECKMARK').apply_recommended = True

        layout.operator("object.easymold_analyze_wall_thickness", text=tr("Wall Thickness Map"), icon='COLOR').paint = True

        prep = pouring_engine.get_pouring_report(source)
        if prep is not None:
            pbox = layout.box()
            pbox.alert = (prep.status == 'FAIL')
            pbox.label(text=f"Pour [{prep.status}] ({prep.method_tag})", icon='MOD_FLUID')
            pbox.label(text=f"Sprue: {prep.current_sprue_r_mm:.1f} mm (rec {prep.recommended_sprue_r_mm:.1f}) | Bottleneck: {prep.bottleneck_min_mm:.1f} mm")
            for w in (prep.warnings_tr if i18n.is_tr() else prep.warnings_en):
                _wrap_label(pbox, w, icon='ERROR', width=36)

        vrep = vent_engine.get_venting_report(source)
        if vrep is not None:
            vbox = layout.box()
            vbox.alert = (vrep.status == 'FAIL')
            vbox.label(text=f"Vents [{vrep.status}]: {len(vrep.vents)} vent(s), {vrep.traps_detected} trap(s), {vrep.blind_vents} blind", icon='FORCE_WIND')
            for w in (vrep.warnings_tr if i18n.is_tr() else vrep.warnings_en):
                _wrap_label(vbox, w, icon='ERROR', width=36)

        wrep = wall_thickness_engine.get_wall_report(source)
        if wrep is not None:
            wbox = layout.box()
            wbox.alert = (wrep.status == 'FAIL')
            wbox.label(text=f"Walls [{wrep.status}]: min {wrep.global_min_mm:.1f} mm / max {wrep.global_max_mm:.1f} mm", icon='MOD_SOLIDIFY')
            for w in (wrep.warnings_tr if i18n.is_tr() else wrep.warnings_en):
                _wrap_label(wbox, w, icon='ERROR', width=36)


class VIEW3D_PT_easymold_comparator(_SubPanel, bpy.types.Panel):
    bl_label = "Smart Design Comparator"

    def draw(self, context):
        layout = self.layout
        source = utils.resolve_source(context.active_object)

        row = layout.row(align=True)
        row.scale_y = 1.2
        row.operator("object.easymold_compare_designs", text=tr("Compare Mold Designs"), icon='MOD_EXPLODE')

        cmp_row = layout.row(align=True)
        has_cmp = bpy.data.collections.get(cut_optimizer.COMPARE_COLL_NAME) is not None
        cmp_row.operator("object.easymold_comparative_preview",
                         text=tr("Comparative Preview (4/8/12/24)"), icon='MESH_GRID').clear_only = False
        if has_cmp:
            cmp_row.operator("object.easymold_comparative_preview", text="", icon='TRASH').clear_only = True

        rep = cut_optimizer.get_comparison_report(source)
        if rep is None:
            return

        box = layout.box()
        hdr = box.row()
        hdr.alert = not rep.has_safe_plan
        _wrap_label(hdr, rep.summary_tr if i18n.is_tr() else rep.summary_en,
                    icon='CHECKMARK' if rep.has_safe_plan else 'ERROR', width=36)

        for ev in rep.evaluations:
            eb = box.box()
            r = eb.row(align=True)
            is_best = (ev.plan.plan_id == rep.best_plan_id and rep.has_safe_plan)
            ico = {'PASS': 'CHECKMARK', 'WARNING': 'ERROR', 'FAIL': 'CANCEL'}[ev.status]
            if ev.status == 'FAIL':
                r.alert = True
            name = ev.plan.name_tr if i18n.is_tr() else ev.plan.name_en
            badge = f"[{ev.status}] {name} ({ev.actual_pieces}p)"
            if is_best:
                badge = f"* {badge}"
            r.label(text=badge, icon=ico)
            op = r.operator("object.easymold_apply_plan", text=tr("Apply"))
            op.plan_id = ev.plan.plan_id
            reason = ev.fail_reason_tr if i18n.is_tr() else ev.fail_reason_en
            if reason:
                _wrap_label(eb, reason, width=36)


class VIEW3D_PT_easymold_fastening(_SubPanel, bpy.types.Panel):
    bl_label = "Fastening & Clamping Safety"

    def draw(self, context):
        layout = self.layout
        props = context.scene.easymold_props
        source = utils.resolve_source(context.active_object)

        # Material & load assumptions (transparent defaults, non-FEA)
        mbox = layout.box()
        mbox.prop(props, "mold_material", text=tr("Mold Material"))
        col = mbox.column(align=True)
        col.prop(props, "casting_pressure_bar", text=tr("Casting Pressure (bar)"))
        col.prop(props, "bolt_preload_n", text=tr("Bolt Preload (N)"))
        col.prop(props, "bolt_hole_type", text=tr("Hole Type"))
        col.prop(props, "bolt_threaded", text=tr("Threaded / Insert"))
        col.prop(props, "key_asymmetric", text=tr("Asymmetric Keys (Poka-Yoke)"))

        row = layout.row(align=True)
        row.scale_y = 1.2
        row.operator("object.easymold_verify_fastening", text=tr("Verify Fastening"), icon='LOCKED')
        row.operator("object.easymold_optimize_bolts", text=tr("Optimize Bolts"), icon='SHADERFX')

        rep = fastening_engine.get_fastening_report(source)
        if rep is None:
            return

        rbox = layout.box()
        ico = {'PASS': 'CHECKMARK', 'WARNING': 'ERROR', 'FAIL': 'CANCEL'}[rep.overall_status]
        hdr = rbox.row()
        hdr.alert = (rep.overall_status == 'FAIL')
        _wrap_label(hdr, rep.summary_tr if i18n.is_tr() else rep.summary_en, icon=ico, width=36)

        if rep.unclamped_pieces:
            ubox = rbox.box()
            ubox.alert = True
            _wrap_label(ubox, f"{tr('Unclamped Pieces')} {', '.join(rep.unclamped_pieces)}", icon='CANCEL', width=36)

        if rep.clamping is not None:
            c = rep.clamping
            cbox = rbox.box()
            cbox.label(text=tr("Clamping Analysis (Non-FEA)"), icon='PHYSICS')
            cbox.label(text=f"F_clamp={c.total_clamping_force_n:.0f} N / F_sep={c.separating_force_n:.0f} N (SF={c.safety_factor:.1f})")
            cbox.label(text=f"Max span: {c.max_bolt_span_mm:.0f} / {c.recommended_max_span_mm:.0f} mm | Seal: {c.sealing_status}")
            for w_txt in (c.warnings_tr if i18n.is_tr() else c.warnings_en):
                _wrap_label(cbox, w_txt, icon='ERROR', width=36)

        if rep.bolts:
            bbox = rbox.box()
            bbox.label(text=f"{tr('Bolts')} ({len(rep.bolts)})", icon='MOD_SCREW')
            for b in rep.bolts[:8]:
                br = bbox.row()
                br.alert = (b.status == 'FAIL')
                chain = " -> ".join(b.pieces_traversed) if b.pieces_traversed else "NONE"
                _wrap_label(br, f"[{b.status}] {b.bolt_id}: {chain}", width=36)


class VIEW3D_PT_easymold_animation(_SubPanel, bpy.types.Panel):
    bl_label = "Assembly & Disassembly"

    def draw(self, context):
        layout = self.layout
        props = context.scene.easymold_props
        source = utils.resolve_source(context.active_object)

        row = layout.row(align=True)
        row.scale_y = 1.2
        row.operator("object.easymold_simulate_animation", text=tr("Simulate Assembly"),
                     icon='TRIA_LEFT').mode = 'ASSEMBLY'
        row.operator("object.easymold_simulate_animation", text=tr("Simulate Disassembly"),
                     icon='TRIA_RIGHT').mode = 'DISASSEMBLY'

        ctrl = layout.row(align=True)
        playing = context.screen.is_animation_playing if context.screen else False
        ctrl.operator("object.easymold_anim_control", text=tr("Play / Pause"),
                      icon='PAUSE' if playing else 'PLAY').action = 'PLAY_PAUSE'
        ctrl.operator("object.easymold_anim_control", text="", icon='REW').action = 'RESTART'
        ctrl.operator("object.easymold_anim_control", text="", icon='FRAME_PREV').action = 'STEP_PREV'
        ctrl.operator("object.easymold_anim_control", text="", icon='FRAME_NEXT').action = 'STEP_NEXT'

        vrow = layout.row(align=True)
        vrow.operator("object.easymold_anim_control", text=tr("Exploded View"),
                      icon='MOD_EXPLODE').action = 'EXPLODE'
        vrow.operator("object.easymold_anim_control", text=tr("Closed View"),
                      icon='SNAP_ON').action = 'CLOSE'
        vrow.operator("object.easymold_anim_control", text="", icon='TRASH').action = 'CLEAR'

        layout.prop(props, "show_demold_overlay", text=tr("Show Collisions"), toggle=True, icon='ERROR')

        plan = animation_engine.get_animation_plan(source)
        if plan is None:
            return

        pbox = layout.box()
        ico = {'PASS': 'CHECKMARK', 'WARNING': 'ERROR', 'FAIL': 'CANCEL'}[plan.overall_status]
        hdr = pbox.row()
        hdr.alert = (plan.overall_status == 'FAIL')
        _wrap_label(hdr, plan.summary_tr if i18n.is_tr() else plan.summary_en, icon=ico, width=36)

        scene = context.scene
        pbox.prop(scene, "frame_current", text="Frame")
        for step in plan.steps[:12]:
            sr = pbox.row()
            sr.alert = (step.status == 'FAIL')
            s_ico = {'PASS': 'CHECKMARK', 'WARNING': 'ERROR', 'FAIL': 'CANCEL'}[step.status]
            txt = f"{step.step_index}. [{step.status}] {step.detail_tr if i18n.is_tr() else step.detail_en}"
            _wrap_label(sr, txt, icon=s_ico, width=36)


class VIEW3D_PT_easymold_inspect(_SubPanel, bpy.types.Panel):
    bl_label = "Inspect & Layer Slicer"

    def draw(self, context):
        layout = self.layout
        props = context.scene.easymold_props
        source = utils.resolve_source(context.active_object)
        result = utils.find_result(source) if source is not None else None
        has_result = result is not None

        if has_result:
            row = layout.row(align=True)
            row.operator("object.easymold_arrange_inspect", text=tr("Side-by-Side"), icon='GRID').mode = 'INSPECT'
            row.operator("object.easymold_arrange_inspect", text=tr("Assemble"), icon='SNAP_ON').mode = 'ASSEMBLE'

            pieces = export.printable(result, include_master=False)
            if pieces:
                pbox = layout.box()
                pbox.label(text=f"{tr('Mold Pieces')} ({len(pieces)})", icon='OUTLINER_OB_MESH')
                for obj in pieces:
                    prow = pbox.row(align=True)
                    op = prow.operator("object.easymold_select_element", text=obj.name,
                                       depress=(obj == context.active_object))
                    op.name = obj.name
                    prow.prop(obj, "hide_viewport", text="", emboss=False)
                    iso = prow.operator("object.easymold_isolate_piece", text="", icon='RESTRICT_VIEW_OFF')
                    iso.piece_name = obj.name

        box = layout.box()
        box.prop(props, "layer_preview_active", text=tr("Layer Inspector"), toggle=True, icon='MOD_BUILD')
        if props.layer_preview_active:
            lo, hi, total, cut_coord = utils.get_layer_info(context)
            cur = max(1, min(props.layer_index, total))
            box.prop(props, "layer_slice_axis", text=tr("Slice Axis"))
            col = box.column(align=True)
            col.prop(props, "layer_height", text=tr("Layer Height (mm)"))
            col.prop(props, "layer_index", text=tr("Layer / Step"))
            box.progress(
                factor=cur / max(total, 1),
                type='BAR',
                text=trf("Layer {cur} / {tot} ({h:.1f} mm)", "Katman {cur} / {tot} ({h:.1f} mm)",
                         cur=cur, tot=total, h=cut_coord - lo),
            )


class VIEW3D_PT_easymold_mechanical_safety(_SubPanel, bpy.types.Panel):
    bl_label = "Sealing & Mechanical Safety"

    @staticmethod
    def is_panel_active_for_parts(parts) -> bool:
        """Panel controls are active only when a mold with >= 2 printable pieces exists."""
        valid = [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"]
        return len(valid) >= 2

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        mech = getattr(scene, "easymold_mech_settings", None)
        source = utils.resolve_source(context.active_object)
        result = utils.find_result(source) if source is not None else None
        pieces = export.printable(result, include_master=False) if result is not None else []
        active = self.is_panel_active_for_parts(pieces)

        if not active:
            wbox = layout.box()
            wbox.alert = True
            _wrap_label(wbox, tr("Need at least 2 mold pieces to run sealing & mechanical safety checks."), icon='ERROR', width=36)

        # Unified Run-All button
        run_row = layout.row()
        run_row.scale_y = 1.3
        run_row.enabled = active
        run_row.operator("object.easymold_run_mechanical_safety_suite", text=tr("Run All Mechanical Safety Checks"), icon='PLAY')

        # Individual engine triggers
        g = layout.column(align=True)
        g.enabled = active
        r1 = g.row(align=True)
        r1.operator("object.easymold_analyze_sealing", text=tr("Analyze Mating Surfaces"), icon='SNAP_FACE').paint = False
        r1.operator("object.easymold_analyze_sealing", text=tr("Paint Seam"), icon='BRUSH_DATA').paint = True
        r2 = g.row(align=True)
        r2.operator("object.easymold_analyze_clamp_distribution", text=tr("Analyze Clamp Distribution"), icon='MOD_SCREW')
        r2.operator("object.easymold_analyze_bending", text=tr("Analyze Bending"), icon='MOD_SIMPLEDEFORM')
        g.operator("object.easymold_analyze_channel_collision", text=tr("Check Channel Collisions"), icon='OUTLINER_DATA_CURVES')

        # Editable thresholds & material overrides (ESTIMATED_DEFAULT)
        if mech is not None:
            tbox = layout.box()
            tbox.label(text=tr("Thresholds & Overrides (ESTIMATED_DEFAULT)"), icon='PREFERENCES')
            col = tbox.column(align=True)
            col.prop(mech, "sealing_gap_warn_mm")
            col.prop(mech, "sealing_gap_fail_mm")
            col.prop(mech, "clamp_grid_step_mm")
            col.prop(mech, "clamp_low_pressure_warn_ratio")
            col.prop(mech, "deflection_limit_ratio")
            col.prop(mech, "young_modulus_override_mpa")

        # Display latest suite results if available
        key = source.name if source is not None else "__default__"
        suite = mechanical_safety_engine.get_suite_report(key)
        if suite is None:
            return

        ico_map = {'PASS': 'CHECKMARK', 'WARNING': 'ERROR', 'FAIL': 'CANCEL', 'SKIP': 'INFO'}
        sbox = layout.box()
        hdr = sbox.row()
        hdr.alert = (suite.overall_status == 'FAIL')
        hdr.label(text=f"[{suite.overall_status}] {suite.label}", icon=ico_map.get(suite.overall_status, 'INFO'))

        if suite.sealing is not None:
            sb = sbox.box()
            sb.label(text=f"{tr('sealing_section')}: {suite.sealing.overall_status}", icon=ico_map.get(suite.sealing.overall_status, 'INFO'))
            max_g = max((p.mismatch_gap_max_mm for p in suite.sealing.pairs), default=0.0)
            sb.label(text=f"Pairs: {len(suite.sealing.pairs)} | Max Gap: {max_g:.3f} mm")

        if suite.clamp is not None:
            cb = sbox.box()
            cb.label(text=f"{tr('clamp_section')}: {suite.clamp.status}", icon=ico_map.get(suite.clamp.status, 'INFO'))
            cb.label(text=f"MPa min/mean/max: {suite.clamp.pressure_min_mpa:.2f}/{suite.clamp.pressure_mean_mpa:.2f}/{suite.clamp.pressure_max_mpa:.2f}")
            cb.label(text=f"Low Area: {suite.clamp.low_pressure_area_ratio * 100.0:.1f}% | Valleys: {len(suite.clamp.pressure_valleys)}")

        if suite.bending:
            bb = sbox.box()
            worst_b = max(suite.bending, key=lambda b: b.mid_span_opening_risk)
            bb.label(text=f"{tr('bending_section')}: {worst_b.status}", icon=ico_map.get(worst_b.status, 'INFO'))
            bb.label(text=f"L={worst_b.span_mm:.1f} mm | d={worst_b.deflection_mm:.3f} / {worst_b.deflection_limit_mm:.3f} mm")

        if suite.channel_collision is not None:
            kb = sbox.box()
            kb.label(text=f"{tr('channel_collision_section')}: {suite.channel_collision.status}", icon=ico_map.get(suite.channel_collision.status, 'INFO'))
            kb.label(text=f"Collisions: {len(suite.channel_collision.collisions)}")

        if suite.leak is not None:
            lb = sbox.box()
            lb.alert = (suite.leak.status == 'FAIL')
            lb.label(text=f"{tr('leak_section')}: {suite.leak.score}/100 ({suite.leak.status})", icon=ico_map.get(suite.leak.status, 'INFO'))
            for r_txt in suite.leak.reasons[:5]:
                _wrap_label(lb, r_txt, width=36)


class VIEW3D_PT_easymold_production_validation(_SubPanel, bpy.types.Panel):
    bl_label = "Production Validation"

    @staticmethod
    def is_panel_active_for_parts(parts) -> bool:
        valid = [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"]
        return len(valid) >= 2

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        pset = getattr(scene, "easymold_print_settings", None)
        source = utils.resolve_source(context.active_object)
        result = utils.find_result(source) if source is not None else None
        pieces = export.printable(result, include_master=False) if result is not None else []
        active = self.is_panel_active_for_parts(pieces)

        if pset is not None:
            pbox = layout.box()
            pbox.label(text=tr("Printer Profile (ESTIMATED_DEFAULT)"), icon='PREFERENCES')
            pbox.prop(pset, "build_volume_mm")
            col = pbox.column(align=True)
            col.prop(pset, "nozzle_diameter_mm")
            col.prop(pset, "layer_height_mm")
            col.prop(pset, "min_wall_thickness_mm")
            col.prop(pset, "min_feature_size_mm")
            col.prop(pset, "check_self_intersection")
            _wrap_label(pbox, tr("WARNING: Incorrect nozzle diameter causes misleading validation!"), icon='ERROR', width=36)

        if not active:
            wbox = layout.box()
            wbox.alert = True
            _wrap_label(wbox, tr("Need at least 2 mold pieces to run sealing & mechanical safety checks."), icon='ERROR', width=36)

        brow = layout.column(align=True)
        brow.enabled = active
        r1 = brow.row()
        r1.scale_y = 1.25
        r1.operator("object.easymold_run_export_gate", text=tr("Run Production Gate"), icon='CHECKMARK')
        r2 = brow.row(align=True)
        op_exp = r2.operator("object.easymold_export_with_gate", text=tr("Export with Validation Gate"), icon='EXPORT')
        op_exp.force_export = False
        r2.operator("object.easymold_generate_manufacturing_bundle", text=tr("Generate Manifest"), icon='FILE_TEXT')

        key = source.name if source is not None else "__default__"
        gate = export_gate.get_last_gate_report(key)
        if gate is None:
            return

        ico_map = {'PASS': 'CHECKMARK', 'WARNING': 'ERROR', 'FAIL': 'CANCEL', 'SKIP': 'INFO'}
        gbox = layout.box()
        hdr = gbox.row()
        hdr.alert = (gate.overall_status == 'FAIL')
        hdr.label(text=f"Gate: [{gate.overall_status}]", icon=ico_map.get(gate.overall_status, 'INFO'))
        for st in gate.stages:
            sr = gbox.row()
            sr.alert = (st.status == 'FAIL')
            sr.label(text=f"{st.stage}: {st.status}", icon=ico_map.get(st.status, 'INFO'))

        # Red override export button ONLY visible when gate is FAIL
        if gate.overall_status == 'FAIL':
            fbox = gbox.box()
            fbox.alert = True
            if pset is not None:
                fbox.prop(pset, "force_export_reason")
            op_force = fbox.operator("object.easymold_export_with_gate", text=tr("Export Despite FAILs"), icon='ERROR')
            op_force.force_export = True


class VIEW3D_PT_easymold_engineering_report(_SubPanel, bpy.types.Panel):
    bl_label = "Engineering Report & History"

    @staticmethod
    def is_panel_active_for_parts(parts) -> bool:
        valid = [p for p in (parts or []) if p is not None and getattr(p, "type", None) == "MESH"]
        return len(valid) >= 2

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        rset = getattr(scene, "easymold_report_settings", None)
        source = utils.resolve_source(context.active_object)
        result = utils.find_result(source) if source is not None else None
        pieces = export.printable(result, include_master=False) if result is not None else []
        active = self.is_panel_active_for_parts(pieces)

        if rset is not None:
            rbox = layout.box()
            rbox.prop(rset, "output_dir")
            row = rbox.row(align=True)
            row.prop(rset, "language", expand=True)
            rbox.prop(rset, "pdf_backend")
            rbox.prop(rset, "include_images")
            rbox.prop(rset, "embed_images")
            _wrap_label(rbox, tr("PDF requires external tool (wkhtmltopdf / browser); HTML is always generated."), icon='INFO', width=36)

        brow = layout.column(align=True)
        brow.enabled = active
        r1 = brow.row()
        r1.scale_y = 1.25
        r1.operator("object.easymold_generate_report", text=tr("Generate Engineering Report"), icon='DOCUMENTS')
        r2 = brow.row(align=True)
        r2.operator("object.easymold_export_report_pdf", text=tr("Export Report PDF"), icon='FILE_TEXT')
        r2.operator("object.easymold_save_snapshot", text=tr("Save Snapshot"), icon='BOOKMARKS')

        srow = layout.row(align=True)
        srow.enabled = active
        srow.operator("object.easymold_capture_screenshots", text=tr("Capture Viewport"), icon='RENDER_STILL').cross_section = False
        srow.operator("object.easymold_capture_screenshots", text=tr("Render Cross-Section"), icon='MOD_BOOLEAN').cross_section = True

        if rset is not None:
            hbox = layout.box()
            hbox.label(text=tr("history_section"), icon='TIME')
            drow = hbox.row(align=True)
            drow.prop(rset, "diff_rev_a")
            drow.prop(rset, "diff_rev_b")
            drow.operator("object.easymold_diff_revisions", text=tr("Compare Revisions"), icon='ARROW_LEFTRIGHT')
            rb_row = hbox.row(align=True)
            op_dry = rb_row.operator("object.easymold_apply_revision_parameters", text=tr("Preview Rollback Diff (Dry-Run)"), icon='VIEWZOOM')
            op_dry.rev_n = rset.diff_rev_a
            op_dry.confirm = False
            op_app = rb_row.operator("object.easymold_apply_revision_parameters", text=tr("Apply Revision Parameters"), icon='LOOP_BACK')
            op_app.rev_n = rset.diff_rev_a
            op_app.confirm = True
            _wrap_label(hbox, tr("Rollback restores parameters only; re-run mold generation afterward."), icon='INFO', width=36)
            if rset.last_diff_summary:
                _wrap_label(hbox, rset.last_diff_summary, width=36)
            if rset.last_html_path:
                _wrap_label(hbox, f"HTML: {rset.last_html_path}", width=36)
            if rset.last_pdf_status:
                hbox.label(text=f"PDF: {rset.last_pdf_status}")


class VIEW3D_PT_easymold_variant_optimizer(_SubPanel, bpy.types.Panel):
    bl_label = "Multi-Variant Mold Optimizer"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        vset = getattr(scene, "easymold_variant_settings", None)
        source = utils.resolve_source(context.active_object)

        r1 = layout.row(align=True)
        r1.scale_y = 1.25
        r1.operator("object.easymold_run_full_pipeline", text=tr("Run 3-Variant Pipeline"), icon='PLAY')
        r1.operator("object.easymold_cancel_variant_pipeline", text=tr("Cancel Pipeline"), icon='CANCEL')

        if vset is not None:
            wbox = layout.box()
            wbox.label(text=tr("Scoring Weights (8 Criteria)"), icon='PREFERENCES')
            col = wbox.column(align=True)
            col.prop(vset, "w_demold_safety")
            col.prop(vset, "w_fastening_integrity")
            col.prop(vset, "w_sealing_leak_safety")
            col.prop(vset, "w_material_efficiency")
            col.prop(vset, "w_part_count_simplicity")
            col.prop(vset, "w_wall_printability")
            col.prop(vset, "w_bending_clamping_stability")
            col.prop(vset, "w_mesh_gate_readiness")
            wbox.prop(vset, "fast_mode")
            wbox.prop(vset, "timeout_sec")

        last = variant_report.get_last_pipeline_result(source.name) if source is not None else None
        has_winner = bool(last and last.get("winner_id"))

        if last and last.get("scoring") is not None:
            sc = last["scoring"]
            sbox = layout.box()
            sbox.label(text=f"Winner: {sc.winner_id or 'NONE'} ({sc.status}) | Margin: {sc.margin:.1f}")
            for vs in sc.scores:
                _wrap_label(sbox, vs.rationale, width=38)

        # Simulate & Apply buttons strictly disabled when winner_id is None
        abox = layout.box()
        sim_row = abox.row()
        sim_row.enabled = has_winner
        sim_row.operator("object.easymold_simulate_winner", text=tr("Simulate Winner"), icon='PHYSICS')
        if vset is not None:
            c_row = abox.row()
            c_row.enabled = has_winner
            c_row.prop(vset, "winner_apply_confirmed", text=tr("Confirm Apply Winner"))
        app_row = abox.row()
        app_row.enabled = has_winner and bool(vset and vset.winner_apply_confirmed)
        app_row.operator("object.easymold_apply_winner", text=tr("Apply Winner to Scene"), icon='CHECKMARK')


class VIEW3D_PT_easymold_system_verification(_SubPanel, bpy.types.Panel):
    bl_label = "System Verification & Backup"

    def draw(self, context):
        layout = self.layout
        row = layout.row()
        row.scale_y = 1.2
        row.operator("object.easymold_system_verification", text=tr("Run System Verification"), icon='CHECKMARK')
        brow = layout.row(align=True)
        brow.operator("object.easymold_create_backup", text=tr("Create Settings Backup"), icon='FILE_TICK')
        brow.operator("object.easymold_restore_backup", text=tr("Restore Latest Backup"), icon='RECOVER_LAST')


class VIEW3D_PT_easymold_release(_SubPanel, bpy.types.Panel):
    bl_label = "Release & Packaging"

    def draw(self, context):
        layout = self.layout
        row = layout.row(align=True)
        row.scale_y = 1.2
        row.operator("object.easymold_verify_release", text=tr("Run Release Check"), icon='CHECKMARK')
        row.operator("object.easymold_build_package", text=tr("Build Clean ZIP Package"), icon='PACKAGE')


class VIEW3D_PT_easymold_semantic(_SubPanel, bpy.types.Panel):
    bl_label = "Anlamsal Model Analizi & Otomatik Kalıp"

    def draw(self, context):
        layout = self.layout
        vset = getattr(context.scene, "easymold_variant_settings", None)

        row = layout.row()
        row.scale_y = 1.2
        row.operator("object.easymold_semantic_analyze", text="Modeli Anlamsal Analiz Et", icon='VIEWZOOM')

        arow = layout.row(align=True)
        arow.operator("object.easymold_draft_heatmap", text="Draft / Undercut Haritası", icon='COLOR')
        arow.operator("object.easymold_create_fit_test_plate", text="Tolerans Test Plakası", icon='MOD_BUILD')

        brow_bench = layout.row()
        brow_bench.scale_y = 1.2
        brow_bench.operator("object.easymold_generate_benchmark_molds", text="25 Farklı Test Kalıbı Üret & Kaydet", icon='COLLECTION_NEW')

        if vset is not None and vset.semantic_analysis_summary:
            sbox = layout.box()
            _wrap_label(sbox, vset.semantic_analysis_summary, icon='INFO', width=36)

        brow = layout.row()
        brow.scale_y = 1.6
        brow.operator("object.easymold_auto_generate_mold", text="Bu Analize Göre Kalıbı Otomatik Üret", icon='MOD_BUILD')

        if vset is not None and vset.auto_mold_last_report:
            rbox = layout.box()
            _wrap_label(rbox, vset.auto_mold_last_report, icon='CHECKMARK', width=36)

        # Stage 11C: Quick Cleanup / Delete Added Holes with red warning + confirmation checkbox
        hbox = layout.box()
        hbox.label(text="Hızlı İşlemler / Temizlik (Delik Yöneticisi)", icon='TRASH')
        wbox = hbox.box()
        wbox.alert = True
        _wrap_label(
            wbox,
            "Bu işlem eklenen tüm cıvata, pim ve kanal objelerini silecek. Emin misiniz?",
            icon='ERROR',
            width=36,
        )
        if vset is not None:
            hbox.prop(vset, "confirm_delete_holes", text="Silme İşlemini Onayla")
        drow = hbox.row()
        drow.scale_y = 1.2
        drow.alert = True
        drow.operator("object.easymold_delete_added_holes", text="Eklenen Delikleri Sil", icon='TRASH')
        if vset is not None and vset.hole_manager_last_report:
            _wrap_label(hbox, vset.hole_manager_last_report, icon='INFO', width=36)


class VIEW3D_PT_easymold_error_reporter(_SubPanel, bpy.types.Panel):
    bl_label = "Hata Raporlama & Otomatik Düzeltme"

    @staticmethod
    def is_action_active(context) -> bool:
        """Auto-Fix and diagnostics are active only when a valid MESH object is selected."""
        src = utils.resolve_source(getattr(context, "active_object", None))
        return src is not None and getattr(src, "type", None) == "MESH"

    def draw(self, context):
        layout = self.layout
        vset = getattr(context.scene, "easymold_variant_settings", None)
        active = self.is_action_active(context)

        if not active:
            wbox = layout.box()
            wbox.alert = True
            _wrap_label(wbox, "Hata teşhisi ve otomatik düzeltme için bir 3D mesh seçin.", icon='INFO', width=36)

        row = layout.row(align=True)
        row.operator("object.easymold_copy_error_report", text="Kopyala", icon='COPYDOWN')
        row.operator("object.easymold_download_error_txt", text="TXT İndir", icon='FILE_TEXT')

        frow = layout.row()
        frow.scale_y = 1.3
        frow.enabled = active
        frow.operator("object.easymold_auto_fix_error", text="Otomatik Düzelt (Auto-Fix)", icon='MODIFIER')

        if vset is not None and vset.last_error_report_status:
            sbox = layout.box()
            _wrap_label(sbox, vset.last_error_report_status, icon='INFO', width=36)


class VIEW3D_PT_easymold_export(_SubPanel, bpy.types.Panel):
    bl_label = "Export"

    @classmethod
    def poll(cls, context):
        source = utils.resolve_source(context.active_object)
        return super().poll(context) and source is not None and utils.find_result(source) is not None

    def draw(self, context):
        props = context.scene.easymold_props
        layout = self.layout
        layout.row().prop(props, "export_format", expand=True)
        layout.prop(props, "export_folder", text="")
        layout.prop(props, "export_master", text=tr("Include Master"))
        row = layout.row()
        row.scale_y = 1.3
        row.operator("object.easymold_export", text=tr("Export for Printing"), icon='EXPORT')


classes = (
    EASYMOLD_MT_presets,
    VIEW3D_PT_easymold_wizard,
    VIEW3D_PT_easymold,
    VIEW3D_PT_easymold_usability,
    VIEW3D_PT_easymold_materials_cast,
    VIEW3D_PT_easymold_smart_casting,
    VIEW3D_PT_easymold_comparator,
    VIEW3D_PT_easymold_master,
    VIEW3D_PT_easymold_mold,
    VIEW3D_PT_easymold_parts,
    VIEW3D_PT_easymold_sealing,
    VIEW3D_PT_easymold_fastening,
    VIEW3D_PT_easymold_mechanical_safety,
    VIEW3D_PT_easymold_pouring,
    VIEW3D_PT_easymold_output,
    VIEW3D_PT_easymold_material,
    VIEW3D_PT_easymold_animation,
    VIEW3D_PT_easymold_inspect,
    VIEW3D_PT_easymold_production_validation,
    VIEW3D_PT_easymold_engineering_report,
    VIEW3D_PT_easymold_variant_optimizer,
    VIEW3D_PT_easymold_system_verification,
    VIEW3D_PT_easymold_release,
    VIEW3D_PT_easymold_semantic,
    VIEW3D_PT_easymold_error_reporter,
    VIEW3D_PT_easymold_export,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
