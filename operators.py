# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

import json
import os
import traceback

import bpy
from bl_operators.presets import AddPresetBase
from bpy.app.handlers import persistent
from mathutils import Vector

from . import (advanced_topology_analyzer, animation_engine, assembly_guide_engine, auto_mold_orchestrator, backup_manager, best_design_simulator, channel_collision,
               clamping_analysis, collision_engine, cross_section_renderer, cut_optimizer,
               cutting_engine, demolding_engine, docs_generator, draft_heatmap_engine, error_reporter, export, export_gate,
               fastening_engine, feature_validation, hole_manager, i18n, leak_engine, manufacturing_bundle,
               material_profiles, mechanical_safety_engine, model_analyzer, mold_benchmark_suite,
               mold_qa_validator, mold_revision_engine, pouring_engine,
               preview, printability_engine, printer_profiles, project_history_engine, release_manager,
               report_data_collector, report_html_renderer, report_pdf_exporter, scoring_engine, screenshot_capture,
               sealing_engine, stl_validation_engine, symmetric_cut_engine, system_verification, utils,
               variant_generator, variant_report, variant_runner, vent_engine, view_mode_controller,
               wall_thickness_engine, wireframe_draft_engine)
from .properties import EasyMoldProperties

# Events that still reach the viewport while a mold is being built, so the user can look around.
NAVIGATION_EVENTS = {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE',
                     'TRACKPADPAN', 'TRACKPADZOOM', 'NDOF_MOTION'}


def _source_poll(context):
    return utils.resolve_source(context.active_object) is not None and not context.window_manager.easymold_running


class _StepRunner:
    """Runs a MoldBuilder generator step by step with a progress bar (Esc cancels).

    From scripts (execute) the steps run synchronously.
    """
    kind = 'RESULT'

    def _make(self, context):
        source = utils.resolve_source(context.active_object)
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        preview.stop_for_generate()
        props = context.scene.easymold_props
        extras = utils.tray_members(source, context.selected_objects, props)
        builder = utils.MoldBuilder(source, props, self.kind, extras)
        run = builder.run_layout if self.kind == 'LAYOUT' else builder.run_generate
        return builder, utils.steps(builder, run)

    def execute(self, context):
        try:
            builder, steps = self._make(context)
            for _ in steps:
                pass
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        self._report_done(builder)
        return {'FINISHED'}

    def invoke(self, context, event):
        try:
            self._builder, self._steps = self._make(context)
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        wm = context.window_manager
        wm.easymold_running = True
        wm.easymold_progress = 0.0
        wm.easymold_status = "Starting..."
        wm.progress_begin(0, 100)
        self._timer = wm.event_timer_add(0.02, window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'ESC':
            self._steps.close()
            self._builder.abort()  # removes everything created so far (also if no step ran yet)
            self._end(context)
            self.report({'WARNING'}, "Cancelled")
            return {'CANCELLED'}
        if event.type != 'TIMER':
            return {'PASS_THROUGH'} if event.type in NAVIGATION_EVENTS else {'RUNNING_MODAL'}

        try:
            progress, text = next(self._steps)
        except StopIteration:
            self._end(context)
            self._report_done(self._builder)
            return {'FINISHED'}
        except utils.MoldError as e:
            self._end(context)
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        except Exception as e:
            traceback.print_exc()
            self._end(context)
            self.report({'ERROR'}, f"EasyMold failed: {e}")
            return {'CANCELLED'}

        wm = context.window_manager
        wm.easymold_progress = progress
        wm.easymold_status = f"{text}..."
        wm.progress_update(int(progress * 100))
        context.workspace.status_text_set(f"EasyMold: {text}... {progress:.0%}   (Esc to cancel)")
        for area in context.screen.areas:
            area.tag_redraw()
        return {'RUNNING_MODAL'}

    def _end(self, context):
        wm = context.window_manager
        wm.event_timer_remove(self._timer)
        wm.progress_end()
        wm.easymold_running = False
        wm.easymold_status = ""
        context.workspace.status_text_set(None)
        for area in context.screen.areas:
            area.tag_redraw()

    def _report_done(self, builder):
        for warning in builder.warnings:
            self.report({'WARNING'}, warning)
        msg = self._done_message(builder)
        if builder.notes:
            msg += " (" + ", ".join(dict.fromkeys(builder.notes)) + ")"  # the same note once (tray objects)
        self.report({'INFO'}, msg)


class EASYMOLD_OT_generate(_StepRunner, bpy.types.Operator):
    bl_idname = "object.easymold_generate"
    bl_label = "Generate Mold"
    bl_description = "Generate the mold for the active object (uses the edited layout if there is one)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _source_poll(context)

    def _done_message(self, builder):
        msg = f"Mold created in collection '{builder.collection.name}'"
        if builder.silicone_volume:
            need = utils.silicone_needs(builder.props, builder.silicone_volume)
            msg += (f". Silicone: {need['ml']:.0f} ml = {need['g']:.0f} g (A {need['a']:.0f} {need['unit']} + "
                    f"B {need['b']:.0f} {need['unit']}, with {builder.props.waste:g}% extra)")
        return msg


class EASYMOLD_OT_edit_layout(_StepRunner, bpy.types.Operator):
    bl_idname = "object.easymold_edit_layout"
    bl_label = "Edit Layout"
    bl_description = ("Show the master, the mold outline, the split planes and editable markers for the keys, "
                      "pour hole and vents before generating")
    bl_options = {'REGISTER', 'UNDO'}
    kind = 'LAYOUT'

    reset: bpy.props.BoolProperty(name="Reset", description="Recreate the layout from the current settings",
                                  default=False)

    @classmethod
    def poll(cls, context):
        return _source_poll(context)

    def _show_existing(self, context):
        """Without Reset, an existing layout is only shown (never rebuilt: that would drop the user's edits).
        Returns whether there was one."""
        layout = utils.find_layout(utils.resolve_source(context.active_object))
        if layout is None or self.reset:
            return False
        utils.set_collection_visible(layout, True)
        for obj in layout.objects:
            if obj.get(utils.ROLE) in utils.MARKERS and obj.type == 'EMPTY':
                utils.restyle_marker(obj)  # layouts made before: cones and cubes
                if obj.get(utils.ROLE) == 'BOLT':
                    utils.snap_marker(obj, context.scene.easymold_props)  # turns it across its axis
        return True

    def execute(self, context):
        # Also from scripts and the Adjust Last Operation panel.
        return {'FINISHED'} if self._show_existing(context) else super().execute(context)

    def invoke(self, context, event):
        return {'FINISHED'} if self._show_existing(context) else super().invoke(context, event)

    def _done_message(self, builder):
        return "Layout ready: move, scale (= size), duplicate or delete the markers, then Generate Mold"


class EASYMOLD_OT_add_marker(bpy.types.Operator):
    bl_idname = "object.easymold_add_marker"
    bl_label = "Add Element"
    bl_description = "Add an element to the layout in a free spot where it works; then move it if you want"
    bl_options = {'REGISTER', 'UNDO'}

    role: bpy.props.EnumProperty(items=[
        ('KEY', "Key", "Registration key (stays on the split plane)"),
        ('BOLT', "Bolt", "Bolt that clamps the parts together (stays on the split plane)"),
        ('POUR', "Pour Hole", "Pour hole (stays on the object)"),
        ('VENT', "Vent", "Air vent (stays on the object)"),
        ('BLOCKER', "Blocker", "Thin wall joined to the master, to close a hole the silicone would lock "
                               "around (goes over a hole that is still open)"),
    ])

    @classmethod
    def poll(cls, context):
        source = utils.resolve_source(context.active_object)
        return source is not None and utils.find_layout(source) is not None

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        try:
            marker, note = utils.add_layout_item(source, self.role, context.scene.easymold_props)
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        _select_only(context, marker)
        if note:
            self.report({'WARNING'}, note)
        return {'FINISHED'}


def _select_only(context, obj):
    for other in context.view_layer.objects.selected:
        if other is not None:
            other.select_set(False)
    obj.hide_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj


def _layout_element(context):
    obj = context.active_object
    if obj is None or utils.layout_of(obj) is None or obj.get(utils.ROLE) not in utils.ROLE_NAMES:
        return None
    return obj


def _view3d(context):
    """(area, region) of the 3D view to run a viewport operator in (the panel's own, or the biggest one)."""
    areas = [context.area] if context.area is not None and context.area.type == 'VIEW_3D' else []
    areas += sorted((a for a in context.screen.areas if a.type == 'VIEW_3D'), key=lambda a: -a.width * a.height)
    for area in areas:
        region = next((r for r in area.regions if r.type == 'WINDOW'), None)
        if region is not None:
            return area, region
    return None, None


class EASYMOLD_OT_select_element(bpy.types.Operator):
    bl_idname = "object.easymold_select_element"
    bl_label = "Select Element"
    bl_description = "Select this layout element and show it in the view"
    bl_options = {'REGISTER', 'UNDO'}

    name: bpy.props.StringProperty()

    def execute(self, context):
        obj = bpy.data.objects.get(self.name)
        if obj is None:
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        _select_only(context, obj)
        area, _region = _view3d(context)
        if area is not None:
            # Centered in the view, without zooming in on it (the rest of the mold stays in sight).
            if obj.type == 'MESH' and obj.data.vertices:
                center = obj.matrix_world @ (sum((Vector(c) for c in obj.bound_box), Vector()) / 8)
            else:
                center = obj.matrix_world.translation
            area.spaces.active.region_3d.view_location = center
        return {'FINISHED'}


class EASYMOLD_OT_transform_element(bpy.types.Operator):
    bl_idname = "object.easymold_transform_element"
    bl_label = "Transform Element"
    bl_description = "Move, resize or turn the selected layout element with the mouse (click to finish, " \
                     "right click or Esc to cancel)"
    bl_options = {'REGISTER', 'UNDO'}

    mode: bpy.props.EnumProperty(items=[('MOVE', "Move", "Move it (G)"), ('SIZE', "Size", "Make it bigger or "
                                        "smaller (S)"), ('ROTATE', "Rotate", "Turn it (R)")])

    @classmethod
    def poll(cls, context):
        return _layout_element(context) is not None

    def invoke(self, context, event):
        obj = _layout_element(context)
        _select_only(context, obj)
        area, region = _view3d(context)
        if area is None:
            return {'CANCELLED'}
        op = {'MOVE': bpy.ops.transform.translate, 'SIZE': bpy.ops.transform.resize,
              'ROTATE': bpy.ops.transform.rotate}[self.mode]
        with context.temp_override(area=area, region=region):
            op('INVOKE_DEFAULT')
        return {'FINISHED'}


class EASYMOLD_OT_delete_element(bpy.types.Operator):
    bl_idname = "object.easymold_delete_element"
    bl_label = "Delete Element"
    bl_description = "Remove the selected layout element (Generate uses what is left)"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = _layout_element(context)
        return obj is not None and obj.get(utils.ROLE) in utils.MARKERS + ('BLOCKER', 'CORE')

    def execute(self, context):
        obj = _layout_element(context)
        layout = utils.layout_of(obj)
        mesh = obj.data if obj.type == 'MESH' else None
        bpy.data.objects.remove(obj, do_unlink=True)
        if mesh is not None and mesh.users == 0:
            bpy.data.meshes.remove(mesh)
        master = next((o for o in layout.objects if o.get(utils.ROLE) == 'MASTER'), None)
        if master is not None:
            _select_only(context, master)
        return {'FINISHED'}


class EASYMOLD_OT_clear_cache(bpy.types.Operator):
    bl_idname = "object.easymold_clear_cache"
    bl_label = "Clear Cache"
    bl_description = ("Free the memory of what Generate kept to regenerate faster (the prepared object and its "
                      "offset surfaces). Only kept while Blender is open, never saved in the file")

    def execute(self, context):
        _objects, _surfaces, size = utils.cache_info()
        utils.clear_cache()
        self.report({'INFO'}, f"Cache cleared ({size / 2 ** 20:.0f} MB)")
        return {'FINISHED'}


_snapping = False


@persistent
def snap_moved_markers(scene, depsgraph):
    """Keep layout markers where they will be used while they are moved (keys on the split plane, pour holes and
    vents on the object). Also re-snaps keys/bolts when a Split Plane is moved."""
    global _snapping
    if _snapping:
        return
    moved = [u.id.original for u in depsgraph.updates
             if isinstance(u.id, bpy.types.Object) and u.is_updated_transform
             and u.id.original.get(utils.ROLE) in utils.MARKERS + ('SPLIT_PLANE',)]
    if not moved:
        return
    _snapping = True
    try:
        for obj in moved:
            if obj.get(utils.ROLE) == 'SPLIT_PLANE':
                layout = utils.layout_of(obj)
                if layout is not None:
                    for m in layout.objects:
                        if m.get(utils.ROLE) in ('KEY', 'BOLT', 'POUR'):
                            utils.snap_marker(m, scene.easymold_props)
            else:
                utils.snap_marker(obj, scene.easymold_props)
    except ReferenceError:
        pass
    finally:
        _snapping = False


class EASYMOLD_OT_remove_layout(bpy.types.Operator):
    bl_idname = "object.easymold_remove_layout"
    bl_label = "Remove Layout"
    bl_description = "Delete the edited layout and go back to automatic placement"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        source = utils.resolve_source(context.active_object)
        return source is not None and utils.find_layout(source) is not None

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        layout = utils.find_layout(source)
        for obj in utils.tray_extras(layout):
            obj.hide_set(False)
        utils.delete_collection(layout)
        source.hide_set(False)
        context.view_layer.objects.active = source
        return {'FINISHED'}


class EASYMOLD_OT_export(bpy.types.Operator):
    bl_idname = "object.easymold_export"
    bl_label = "Export for Printing"
    bl_description = ("Write every printable piece of the generated mold to STL/3MF, each one turned so its "
                      "best flat face is on the bed")
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        source = utils.resolve_source(context.active_object)
        return (source is not None and utils.find_result(source) is not None
                and not context.window_manager.easymold_running)

    def execute(self, context):
        props = context.scene.easymold_props
        source = utils.resolve_source(context.active_object)
        folder = props.export_folder
        if folder.startswith("//") and not bpy.data.filepath:
            self.report({'ERROR'}, "Save the .blend file first, or choose an absolute export folder")
            return {'CANCELLED'}
        folder = bpy.path.abspath(folder)
        pieces = export.printable(utils.find_result(source), props.export_master)
        if not pieces:
            self.report({'ERROR'}, "Nothing to export: generate the mold again")
            return {'CANCELLED'}
        try:
            paths, _info = export.export_pieces(pieces, folder, props.export_format, source.name)
        except OSError as e:
            self.report({'ERROR'}, f"Could not write the files: {e}")
            return {'CANCELLED'}
        where = paths[0] if len(paths) == 1 else folder
        self.report({'INFO'}, f"Exported {len(pieces)} piece(s) to {where}")
        return {'FINISHED'}


PRESET_SUBDIR = "easymold"  # presets/easymold/ in the add-on (built-in) and in the user's scripts folder
PRESET_SKIP = {"core_object", "export_folder"}  # what belongs to one scene / file


class EASYMOLD_OT_add_preset(AddPresetBase, bpy.types.Operator):
    """Save the current settings as a preset (or remove the selected one of yours)"""
    bl_idname = "easymold.add_preset"
    bl_label = "Add EasyMold Preset"
    preset_menu = "EASYMOLD_MT_presets"
    preset_subdir = PRESET_SUBDIR
    preset_defines = ["props = bpy.context.scene.easymold_props"]
    preset_values = [f"props.{name}" for name in EasyMoldProperties.__annotations__ if name not in PRESET_SKIP]

    def remove(self, _context, filepath):
        # Blender only protects the presets in its own folders: the ones shipped with the add-on are kept too.
        builtin = os.path.join(os.path.dirname(os.path.abspath(__file__)), "presets", PRESET_SUBDIR)
        if os.path.normcase(os.path.dirname(os.path.abspath(filepath))) == os.path.normcase(builtin):
            self.report({'WARNING'}, "Built-in presets can't be removed (only the ones you saved)")
            return
        os.remove(filepath)


class EASYMOLD_OT_check_usability(bpy.types.Operator):
    bl_idname = "object.easymold_check_usability"
    bl_label = "Check Usability"
    bl_description = "Analyze demoldability, undercuts, air traps, mesh health and print bed fit for the active object"
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return _source_poll(context)

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        props = context.scene.easymold_props
        extras = utils.tray_members(source, context.selected_objects, props)
        try:
            report = utils.check_usability(source, props, extras)
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        msg = i18n.trf(
            "Usability score: {score}/100 (Releases: {ok:.0%}, Undercut: {uc:.0%}, Air traps: {traps})",
            "Kullanılabilirlik skoru: {score}/100 (Rahat çıkar: %{ok:.0f}, Ters açı: %{uc:.0f}, Hava cebi: {traps})",
            score=report['score'],
            ok=report['ok_pct'] * (100 if i18n.is_tr() else 1),
            uc=report['undercut_pct'] * (100 if i18n.is_tr() else 1),
            traps=report['air_traps'],
        )
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_auto_optimize(bpy.types.Operator):
    bl_idname = "object.easymold_auto_optimize"
    bl_label = "Auto-Optimize Split"
    bl_description = ("Find the best split axis, split position, part count and vent count to minimize undercuts "
                      "and make demolding easy")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _source_poll(context)

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        props = context.scene.easymold_props
        extras = utils.tray_members(source, context.selected_objects, props)
        try:
            before, after, best = utils.optimize_mold(source, props, extras)
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        if 'split_axis' in best:
            detail = f"{best['split_axis']} ({best['split_offset']:+.0f}%), {best['mold_parts']}p"
        elif 'parting_height' in best:
            detail = f"Z {best['parting_height']:.0f}%"
        else:
            detail = props.mold_type
        msg = i18n.trf(
            "Optimized ({detail}): score {s0} -> {s1}/100, undercut {u0:.0%} -> {u1:.0%}",
            "İyileştirildi ({detail}): skor {s0} -> {s1}/100, ters açı %{u0:.0f} -> %{u1:.0f}",
            detail=detail,
            s0=before['score'], s1=after['score'],
            u0=before['undercut_pct'] * (100 if i18n.is_tr() else 1),
            u1=after['undercut_pct'] * (100 if i18n.is_tr() else 1),
        )
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_add_cut_plane(bpy.types.Operator):
    bl_idname = "object.easymold_add_cut_plane"
    bl_label = "Add Free / Diagonal Cut Plane"
    bl_description = ("Add a freely movable and rotatable cut plane (vertical, horizontal, or diagonal) to slice "
                      "any mold piece")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        plane = utils.add_custom_cut_plane(context)
        _select_only(context, plane)
        self.report({'INFO'}, i18n.trf(
            "Cut plane added: move (G) and rotate (R) it, then select a mold piece and click Slice Piece",
            "Kesim düzlemi eklendi: taşıyıp (G) döndürün (R), sonra keseceğiniz kalıp parçasını seçip 'Parçayı Kes'e basın",
        ))
        return {'FINISHED'}


class EASYMOLD_OT_slice_piece(bpy.types.Operator):
    bl_idname = "object.easymold_slice_piece"
    bl_label = "Slice Piece + Add Bolts"
    bl_description = ("Slice the active mold piece along EasyMold_CutPlane and automatically add alignment keys "
                      "and through-bolt holes perpendicular to the cut")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return (obj is not None and obj.type == 'MESH'
                and obj.get(utils.ROLE) != 'CUT_PLANE'
                and bpy.data.objects.get(utils.CUT_PLANE_NAME) is not None)

    def execute(self, context):
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        piece = context.active_object
        plane = bpy.data.objects.get(utils.CUT_PLANE_NAME)
        try:
            a, b, keys, bolts = utils.slice_mold_piece(piece, plane, context.scene.easymold_props)
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        _select_only(context, a)
        # Re-run Stage 2 demolding simulation automatically after manual slicing!
        source = utils.resolve_source(a)
        if source is not None and utils.find_result(source) is not None:
            try:
                demolding_engine.run_demold_simulation(source, context.scene.easymold_props)
                preview.refresh_demold_overlay(context)
            except utils.MoldError:
                pass
        self.report({'INFO'}, i18n.trf(
            "Sliced into {a} & {b} ({k} key(s), {bt} bolt hole(s) added)",
            "{a} ve {b} olarak kesildi ({k} pim, {bt} sabitleme deliği eklendi)",
            a=a.name, b=b.name, k=keys, bt=bolts,
        ))
        return {'FINISHED'}


class EASYMOLD_OT_arrange_inspect(bpy.types.Operator):
    bl_idname = "object.easymold_arrange_inspect"
    bl_label = "Arrange Mold Pieces"
    bl_description = "Lay out all mold pieces side-by-side (cavity facing up) to inspect, or assemble them back"
    bl_options = {'REGISTER', 'UNDO'}

    mode: bpy.props.EnumProperty(
        items=[('INSPECT', "Side-by-Side", ""), ('ASSEMBLE', "Assemble", "")],
        default='INSPECT',
    )

    @classmethod
    def poll(cls, context):
        source = utils.resolve_source(context.active_object)
        return source is not None and utils.find_result(source) is not None

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        try:
            n = utils.arrange_mold_pieces(source, self.mode)
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        if self.mode == 'INSPECT':
            self.report({'INFO'}, i18n.trf(
                "Arranged {n} mold piece(s) side-by-side with cavities facing up",
                "{n} kalıp parçası iç boşlukları yukarı bakacak şekilde yan yana dizildi",
                n=n,
            ))
        else:
            self.report({'INFO'}, i18n.trf(
                "Restored {n} mold piece(s) to assembled position",
                "{n} kalıp parçası birleşik konumuna geri alındı",
                n=n,
            ))
        return {'FINISHED'}


class EASYMOLD_OT_demold_sim(bpy.types.Operator):
    bl_idname = "object.easymold_demold_sim"
    bl_label = "Simulate Demolding"
    bl_description = ("Run full Stage 2 rigid-body movement, piece-piece collision, hardware clearance, and "
                      "separate product extraction simulation on the generated mold")
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        source = utils.resolve_source(context.active_object)
        return (source is not None and utils.find_result(source) is not None
                and not context.window_manager.easymold_running)

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        props = context.scene.easymold_props
        extras = utils.tray_members(source, context.selected_objects, props)

        # Also run hardware collision checks (bolts, keys, pours, vents) on the planned spec
        hw_issues = []
        try:
            b = utils.MoldBuilder(source, props, 'PLAN', extras)
            try:
                b.prepare(use_layout=True)
                axes = b.split_axes()
                b._place_spec(axes)
                if props.mold_type == 'DIRECT':
                    lo, hi = b._block_bounds()
                    master_col = collision_engine.MeshCollider(b.target, name=source.name)
                    hole_r = b._bolt()['hole_r']
                    hw_issues = collision_engine.check_hardware_collisions(
                        b.bolts, b.keys, b.pours, b.gates, b.vents, lo, hi, master_col, hole_r
                    )
            finally:
                b.discard()
        except utils.MoldError:
            pass

        try:
            report = demolding_engine.run_demold_simulation(source, props, hardware_issues=hw_issues)
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}

        preview.refresh_demold_overlay(context)
        for area in context.screen.areas:
            area.tag_redraw()
        # Use WARNING (not ERROR) for completed simulations that found FAIL issues, so bpy.ops callers don't raise.
        level = 'INFO' if report.overall_status == 'PASS' else 'WARNING'
        self.report({level}, report.summary_tr if i18n.is_tr() else report.summary_en)
        return {'FINISHED'}


class EASYMOLD_OT_compare_designs(bpy.types.Operator):
    bl_idname = "object.easymold_compare_designs"
    bl_label = "Compare Mold Designs"
    bl_description = ("Generate geometry-driven cut plans (2, 4, 6, 8+ parts & diagonal), verify each with Stage 2 "
                      "rigid-body demolding simulation, and rank the safest design with fewest pieces")
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        return _source_poll(context)

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        props = context.scene.easymold_props
        try:
            rep = cut_optimizer.compare_designs(source, props)
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        level = 'INFO' if rep.has_safe_plan else 'WARNING'
        self.report({level}, rep.summary_tr if i18n.is_tr() else rep.summary_en)
        return {'FINISHED'}


class EASYMOLD_OT_apply_plan(bpy.types.Operator):
    bl_idname = "object.easymold_apply_plan"
    bl_label = "Apply Cut Plan"
    bl_description = "Build the selected mold design from the comparator and verify it with Stage 2 demolding"
    bl_options = {'REGISTER', 'UNDO'}

    plan_id: bpy.props.StringProperty()

    @classmethod
    def poll(cls, context):
        source = utils.resolve_source(context.active_object)
        return source is not None and cut_optimizer.get_comparison_report(source) is not None

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        rep = cut_optimizer.get_comparison_report(source)
        ev = rep.get_eval(self.plan_id) if rep else None
        if ev is None:
            self.report({'ERROR'}, "Selected plan not found")
            return {'CANCELLED'}
        try:
            _coll, pieces, _vals, demold_rep = cut_optimizer.apply_plan(source, context.scene.easymold_props, ev.plan)
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        preview.refresh_demold_overlay(context)
        self.report({'INFO'}, i18n.trf(
            "Applied '{name}' ({n} pieces) -> {st}",
            "'{name}' uygulandı ({n} parça) -> {st}",
            name=ev.plan.name_tr if i18n.is_tr() else ev.plan.name_en,
            n=len(pieces), st=demold_rep.overall_status,
        ))
        return {'FINISHED'}


class EASYMOLD_OT_comparative_preview(bpy.types.Operator):
    bl_idname = "object.easymold_comparative_preview"
    bl_label = "Comparative 3D Preview"
    bl_description = ("Build real 3D geometry for 4, 8, 12, and 24-part molds side-by-side in EasyMold_Compare "
                      "(click again to clear)")
    bl_options = {'REGISTER', 'UNDO'}

    clear_only: bpy.props.BoolProperty(default=False)

    @classmethod
    def poll(cls, context):
        return _source_poll(context) or bpy.data.collections.get(cut_optimizer.COMPARE_COLL_NAME) is not None

    def execute(self, context):
        if self.clear_only or bpy.data.collections.get(cut_optimizer.COMPARE_COLL_NAME) is not None:
            cut_optimizer.clear_comparative_preview()
            if self.clear_only:
                return {'FINISHED'}
        source = utils.resolve_source(context.active_object)
        if source is None:
            return {'CANCELLED'}
        try:
            _coll, res = cut_optimizer.build_comparative_preview(source, context.scene.easymold_props,
                                                                 presets=(4, 8, 12, 24))
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        counts = ", ".join(f"{r['actual_pieces']}p" for r in res)
        self.report({'INFO'}, i18n.trf(
            "Comparative 3D preview built ({c}) in EasyMold_Compare",
            "Karşılaştırmalı 3B önizleme oluşturuldu ({c}) -> EasyMold_Compare",
            c=counts,
        ))
        return {'FINISHED'}


class EASYMOLD_OT_isolate_piece(bpy.types.Operator):
    bl_idname = "object.easymold_isolate_piece"
    bl_label = "Isolate Piece"
    bl_description = "Isolate this mold piece (hide all other mold pieces) or unhide all"
    bl_options = {'REGISTER', 'UNDO'}

    piece_name: bpy.props.StringProperty()

    def execute(self, context):
        obj = bpy.data.objects.get(self.piece_name)
        if obj is None:
            return {'CANCELLED'}
        source = utils.resolve_source(obj)
        result = utils.find_result(source) if source is not None else None
        if result is not None:
            cutting_engine.isolate_piece(obj, result)
        _select_only(context, obj)
        return {'FINISHED'}


class EASYMOLD_OT_verify_fastening(bpy.types.Operator):
    bl_idname = "object.easymold_verify_fastening"
    bl_label = "Verify Fastening & Clamping"
    bl_description = ("Trace every clamping bolt through all mold pieces, verify topological connectivity "
                      "(no unclamped pieces), check 3D collisions, and run simplified clamping analysis")
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        source = utils.resolve_source(context.active_object)
        return (source is not None and utils.find_result(source) is not None
                and not context.window_manager.easymold_running)

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        try:
            rep = fastening_engine.analyze_fastening(source, context.scene.easymold_props)
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        level = 'INFO' if rep.overall_status == 'PASS' else 'WARNING'
        self.report({level}, rep.summary_tr if i18n.is_tr() else rep.summary_en)
        return {'FINISHED'}


class EASYMOLD_OT_optimize_bolts(bpy.types.Operator):
    bl_idname = "object.easymold_optimize_bolts"
    bl_label = "Optimize Bolt Plan"
    bl_description = "Compare Minimum, Balanced, and High-Safety bolt plans and apply the safest non-colliding count"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        source = utils.resolve_source(context.active_object)
        return (source is not None and utils.find_result(source) is not None
                and not context.window_manager.easymold_running)

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        props = context.scene.easymold_props
        try:
            plans = fastening_engine.optimize_bolt_plans(source, props)
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        best = next((p for p in plans if p['status'] == 'PASS'), None)
        if best is None:
            best = min(plans, key=lambda p: (p['unclamped'], p['midspan_risk'], -p['safety_factor']))
        props.bolt_count = best['bolt_count_per_edge']
        fastening_engine.analyze_fastening(source, props)
        self.report({'INFO'}, i18n.trf(
            "Bolt plan '{lbl}': {n} bolts/edge ({tot} total, {st}, SF={sf:.1f})",
            "Cıvata planı '{lbl}': kenar başı {n} ({tot} toplam, {st}, GK={sf:.1f})",
            lbl=best['label_tr'] if i18n.is_tr() else best['label_en'],
            n=best['bolt_count_per_edge'], tot=best['total_bolts'],
            st=best['status'], sf=best['safety_factor'],
        ))
        return {'FINISHED'}


class EASYMOLD_OT_simulate_animation(bpy.types.Operator):
    bl_idname = "object.easymold_simulate_animation"
    bl_label = "Simulate Assembly / Disassembly"
    bl_description = ("Verify physical step-by-step unbolting, rigid-body mold opening, and product extraction, "
                      "and bake real Blender timeline keyframes")
    bl_options = {'REGISTER', 'UNDO'}

    mode: bpy.props.EnumProperty(
        items=[('DISASSEMBLY', "Disassembly", ""), ('ASSEMBLY', "Assembly", "")],
        default='DISASSEMBLY',
    )

    @classmethod
    def poll(cls, context):
        source = utils.resolve_source(context.active_object)
        return (source is not None and utils.find_result(source) is not None
                and not context.window_manager.easymold_running)

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        props = context.scene.easymold_props
        try:
            plan = animation_engine.verify_and_build_sequence(source, props, mode=self.mode)
            animation_engine.bake_blender_keyframes(source, props, plan)
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        preview.refresh_demold_overlay(context)
        level = 'INFO' if plan.overall_status == 'PASS' else 'WARNING'
        self.report({level}, plan.summary_tr if i18n.is_tr() else plan.summary_en)
        return {'FINISHED'}


class EASYMOLD_OT_anim_control(bpy.types.Operator):
    bl_idname = "object.easymold_anim_control"
    bl_label = "Animation Control"
    bl_description = "Play/Pause, Restart, or Step Forward/Backward through the verified assembly/disassembly timeline"

    action: bpy.props.EnumProperty(
        items=[
            ('PLAY_PAUSE', "Play / Pause", ""),
            ('RESTART', "Restart", ""),
            ('STEP_NEXT', "Step Forward", ""),
            ('STEP_PREV', "Step Backward", ""),
            ('EXPLODE', "Exploded View", ""),
            ('CLOSE', "Closed View", ""),
            ('CLEAR', "Clear Animation", ""),
        ],
        default='PLAY_PAUSE',
    )

    def execute(self, context):
        scene = context.scene
        source = utils.resolve_source(context.active_object)
        if self.action == 'PLAY_PAUSE':
            bpy.ops.screen.animation_play()
        elif self.action == 'RESTART':
            if context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()
            scene.frame_set(scene.frame_start)
        elif self.action in ('STEP_NEXT', 'STEP_PREV'):
            if context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()
            step = animation_engine.FRAMES_PER_STEP
            delta = step if self.action == 'STEP_NEXT' else -step
            nxt = max(scene.frame_start, min(scene.frame_end, scene.frame_current + delta))
            scene.frame_set(nxt)
        elif self.action in ('EXPLODE', 'CLOSE'):
            if context.screen and context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()
            want_explode = (self.action == 'EXPLODE')
            try:
                if source is not None and utils.find_result(source) is not None and not utils.find_result(source).name.startswith("EM_AutoMold_"):
                    animation_engine.set_exploded_view(source, explode=want_explode)
                else:
                    res = auto_mold_orchestrator.toggle_automold_explode(
                        source=source, context=context, explode=want_explode
                    )
                    self.report({'INFO' if res["ok"] else 'WARNING'}, res["summary_tr"])
            except Exception:
                res = auto_mold_orchestrator.toggle_automold_explode(
                    source=source, context=context, explode=want_explode
                )
                self.report({'INFO' if res["ok"] else 'WARNING'}, res["summary_tr"])
        elif self.action == 'CLEAR':
            if context.screen and context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()
            animation_engine.clear_animation(source)
        return {'FINISHED'}


class EASYMOLD_OT_reset_material_defaults(bpy.types.Operator):
    bl_idname = "object.easymold_reset_material_defaults"
    bl_label = "Reset Material Overrides"
    bl_description = "Restore default estimated parameters for the selected mold and cast material profiles"

    def execute(self, context):
        p = context.scene.easymold_props
        p.mold_heat_limit_c = 0.0
        p.mold_min_wall_mm = 0.0
        p.cast_viscosity_cp = 0.0
        p.cast_pour_temp_c = 0.0
        return {'FINISHED'}


class EASYMOLD_OT_analyze_casting(bpy.types.Operator):
    bl_idname = "object.easymold_analyze_casting"
    bl_label = "Analyze Pouring & Venting"
    bl_description = ("Run Stage 6 material-aware pouring channel, geometric fill estimate (non-CFD), "
                      "and multi-directional air vent verification")
    bl_options = {'REGISTER', 'UNDO'}

    apply_recommended: bpy.props.BoolProperty(default=False)

    @classmethod
    def poll(cls, context):
        return _source_poll(context)

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        props = context.scene.easymold_props
        if self.apply_recommended:
            cast_p = material_profiles.get_active_cast_profile(props)
            props.sprue_radius = cast_p.recommended_sprue_r_mm
            props.vent_radius = cast_p.recommended_vent_r_mm
            props.pour_entry = 'BOTTOM' if cast_p.recommended_fill_dir == 'BOTTOM_UP' else 'TOP'
        prep = pouring_engine.analyze_pouring(source, props)
        vrep = vent_engine.analyze_venting(source, props)
        overall = 'FAIL' if ('FAIL' in (prep.status, vrep.status)) else (
            'WARNING' if ('WARNING' in (prep.status, vrep.status)) else 'PASS'
        )
        level = 'INFO' if overall == 'PASS' else 'WARNING'
        self.report({level}, i18n.trf(
            "Casting {st}: Pour={ps}, Vents={vs} ({n} vent(s), {b} blind)",
            "Döküm {st}: Kanal={ps}, Hava={vs} ({n} kanal, {b} tıkalı)",
            st=overall, ps=prep.status, vs=vrep.status, n=len(vrep.vents), b=vrep.blind_vents,
        ))
        return {'FINISHED'}


class EASYMOLD_OT_analyze_wall_thickness(bpy.types.Operator):
    bl_idname = "object.easymold_analyze_wall_thickness"
    bl_label = "Wall Thickness Map"
    bl_description = "Measure wall thickness across all mold pieces and optionally paint Green/Yellow/Red map"
    bl_options = {'REGISTER', 'UNDO'}

    paint: bpy.props.BoolProperty(default=True)

    @classmethod
    def poll(cls, context):
        source = utils.resolve_source(context.active_object)
        return (source is not None and utils.find_result(source) is not None
                and not context.window_manager.easymold_running)

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        try:
            rep = wall_thickness_engine.analyze_wall_thickness(source, context.scene.easymold_props, paint=self.paint)
        except utils.MoldError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        level = 'INFO' if rep.status == 'PASS' else 'WARNING'
        self.report({level}, i18n.trf(
            "Wall Thickness {st}: min={mn:.1f} mm, max={mx:.1f} mm (rec >= {rq:.1f} mm)",
            "Et Kalınlığı {st}: min={mn:.1f} mm, maks={mx:.1f} mm (önerilen >= {rq:.1f} mm)",
            st=rep.status, mn=rep.global_min_mm, mx=rep.global_max_mm, rq=rep.recommended_min_mm,
        ))
        return {'FINISHED'}


class EASYMOLD_OT_smart_mold(bpy.types.Operator):
    bl_idname = "object.easymold_smart_mold"
    bl_label = "Create Smart Mold"
    bl_description = ("Run full Stage 6 integrated pipeline: material compatibility, geometry-driven cut comparison, "
                      "pouring & venting analysis, wall thickness, demolding, and fastening verification")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return _source_poll(context)

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        props = context.scene.easymold_props
        cast_p = material_profiles.get_active_cast_profile(props)
        props.sprue_radius = cast_p.recommended_sprue_r_mm
        props.vent_radius = cast_p.recommended_vent_r_mm

        prep = pouring_engine.analyze_pouring(source, props)
        vrep = vent_engine.analyze_venting(source, props)
        cmp_rep = cut_optimizer.compare_designs(source, props)

        if cmp_rep.has_safe_plan and cmp_rep.best_plan_id:
            ev = cmp_rep.get_eval(cmp_rep.best_plan_id)
            coll, _pcs, _vals, drep = cut_optimizer.apply_plan(source, props, ev.plan)
            wrep = wall_thickness_engine.analyze_wall_thickness(source, props, result_coll=coll, paint=False)
            frep = fastening_engine.analyze_fastening(source, props, result_coll=coll)
            preview.refresh_demold_overlay(context)
            self.report({'INFO'}, i18n.trf(
                "Smart Mold ready ({plan}): Demold={ds}, Wall={ws}, Pour={ps}, Vents={vs}, Fasten={fs}",
                "Akıllı Kalıp hazır ({plan}): Çıkarma={ds}, Duvar={ws}, Döküm={ps}, Hava={vs}, Sabitleme={fs}",
                plan=ev.plan.name_tr if i18n.is_tr() else ev.plan.name_en,
                ds=drep.overall_status, ws=wrep.status, ps=prep.status, vs=vrep.status, fs=frep.overall_status,
            ))
            return {'FINISHED'}

        self.report({'WARNING'}, cmp_rep.summary_tr if i18n.is_tr() else cmp_rep.summary_en)
        return {'FINISHED'}


def _collect_stage7_inputs(context):
    """Gather printable mold pieces, Stage 4 bolts/pins, Stage 6 channels/walls, and profiles."""
    scene = context.scene
    props = scene.easymold_props
    mech = getattr(scene, "easymold_mech_settings", None)
    source = utils.resolve_source(context.active_object)
    result_coll = utils.find_result(source) if source is not None else None
    pieces = export.printable(result_coll, include_master=False) if result_coll is not None else []

    frep = fastening_engine.get_fastening_report(source) if source is not None else None
    bolts = list(frep.bolts) if frep is not None else []
    pins = list(frep.keys) if frep is not None else []

    channels = []
    prep = pouring_engine.get_pouring_report(source) if source is not None else None
    vrep = vent_engine.get_venting_report(source) if source is not None else None
    if prep is not None:
        channels.append(prep)
    if vrep is not None:
        channels.append(vrep)

    wrep = wall_thickness_engine.get_wall_report(source) if source is not None else None
    mold_prof = material_profiles.get_active_mold_profile(props, mech_settings=mech)
    cast_prof = material_profiles.get_active_cast_profile(props)
    key = source.name if source is not None else "__default__"
    return scene, props, mech, source, pieces, bolts, pins, channels, wrep, mold_prof, cast_prof, key


class EASYMOLD_OT_analyze_sealing(bpy.types.Operator):
    bl_idname = "object.easymold_analyze_sealing"
    bl_label = "Analyze Mating Surfaces"
    bl_description = "Detect mating surfaces and evaluate geometric sealing gap, groove, and roughness (GEOMETRIC_SEAL_ESTIMATE, Non-FEA)"
    bl_options = {'REGISTER', 'UNDO'}

    paint: bpy.props.BoolProperty(default=False)

    def execute(self, context):
        scene, _props, mech, _src, pieces, *_rest = _collect_stage7_inputs(context)
        rep = sealing_engine.analyze_sealing(pieces, settings=mech)
        if self.paint and rep.pairs:
            sealing_engine.apply_sealing_visualization(rep, pieces)
        if hasattr(scene, "easymold_last_sealing_report"):
            scene.easymold_last_sealing_report = json.dumps(rep.to_dict(), ensure_ascii=False)
        level = 'INFO' if rep.overall_status == 'PASS' else 'WARNING'
        self.report({level}, f"Sealing [{rep.overall_status}]: {rep.summary}")
        return {'FINISHED'}


class EASYMOLD_OT_analyze_clamp_distribution(bpy.types.Operator):
    bl_idname = "object.easymold_analyze_clamp_distribution"
    bl_label = "Analyze Clamp Distribution"
    bl_description = "Map Gaussian bolt clamping pressure across mating surfaces and locate low-pressure valleys (CLAMP_PRESSURE_ESTIMATE, Non-FEA)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene, _props, mech, _src, pieces, bolts, *_rest = _collect_stage7_inputs(context)
        rep = clamping_analysis.compute_clamp_distribution(pieces, bolts, settings=mech)
        if hasattr(scene, "easymold_last_clamp_report"):
            scene.easymold_last_clamp_report = json.dumps(rep.to_dict(), ensure_ascii=False)
        level = 'INFO' if rep.status == 'PASS' else 'WARNING'
        self.report(
            {level},
            f"Clamp [{rep.status}]: mean={rep.pressure_mean_mpa:.3f} MPa, low={rep.low_pressure_area_ratio * 100.0:.1f}%, valleys={len(rep.pressure_valleys)}",
        )
        return {'FINISHED'}


class EASYMOLD_OT_analyze_bending(bpy.types.Operator):
    bl_idname = "object.easymold_analyze_bending"
    bl_label = "Analyze Bending"
    bl_description = "Compute analytical simply-supported beam deflection and mid-span opening risk (ANALYTICAL_ESTIMATE, Non-FEA)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene, _props, mech, _src, pieces, _bolts, _pins, _ch, wrep, mold_prof, cast_prof, _key = _collect_stage7_inputs(context)
        reps = mechanical_safety_engine.analyze_bending(
            pieces, casting_profile=cast_prof, settings=mech, mold_profile=mold_prof, wall_report=wrep
        )
        if hasattr(scene, "easymold_last_bending_report"):
            scene.easymold_last_bending_report = json.dumps([r.to_dict() for r in reps], ensure_ascii=False)
        worst = max((r.mid_span_opening_risk for r in reps), default=0.0)
        st = 'FAIL' if any(r.status == 'FAIL' for r in reps) else (
            'WARNING' if any(r.status == 'WARNING' for r in reps) else (
                'SKIP' if all(r.status == 'SKIP' for r in reps) else 'PASS'
            )
        )
        level = 'INFO' if st == 'PASS' else 'WARNING'
        self.report({level}, f"Bending [{st}]: {len(reps)} piece(s), max risk={worst:.2f}")
        return {'FINISHED'}


class EASYMOLD_OT_analyze_channel_collision(bpy.types.Operator):
    bl_idname = "object.easymold_analyze_channel_collision"
    bl_label = "Check Channel Collisions"
    bl_description = "Check BVH clearance between pouring/vent channels and mating joints, bolts, and alignment pins"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene, _props, mech, _src, pieces, bolts, pins, channels, *_rest = _collect_stage7_inputs(context)
        rep = channel_collision.detect_channel_collisions(pieces, channels, bolts=bolts, pins=pins, settings=mech)
        if hasattr(scene, "easymold_last_channel_collision_report"):
            scene.easymold_last_channel_collision_report = json.dumps(rep.to_dict(), ensure_ascii=False)
        level = 'INFO' if rep.status == 'PASS' else 'WARNING'
        self.report({level}, f"Channel Collision [{rep.status}]: {len(rep.collisions)} issue(s)")
        return {'FINISHED'}


class EASYMOLD_OT_run_mechanical_safety_suite(bpy.types.Operator):
    bl_idname = "object.easymold_run_mechanical_safety_suite"
    bl_label = "Run All Mechanical Safety Checks"
    bl_description = "Run all Stage 7 checks: sealing, clamp pressure distribution, beam bending, channel collision, and heuristic leak risk (Non-FEA, Non-CFD)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene, _props, mech, _src, pieces, bolts, pins, channels, wrep, mold_prof, cast_prof, key = _collect_stage7_inputs(context)
        suite = mechanical_safety_engine.run_mechanical_safety_suite(
            parts=pieces,
            bolts=bolts,
            pins=pins,
            channels=channels,
            mold_profile=mold_prof,
            casting_profile=cast_prof,
            settings=mech,
            wall_report=wrep,
            scene=scene,
            cache_key=key,
        )
        level = 'INFO' if suite.overall_status == 'PASS' else 'WARNING'
        leak_sc = suite.leak.score if suite.leak is not None else 0
        self.report(
            {level},
            f"Mechanical Safety [{suite.overall_status}] | Leak Risk={leak_sc}/100 (LEAK_RISK_HEURISTIC, Non-FEA)",
        )
        return {'FINISHED'}


class EASYMOLD_OT_run_export_gate(bpy.types.Operator):
    bl_idname = "object.easymold_run_export_gate"
    bl_label = "Run Production Gate"
    bl_description = "Run Stage 2-8 pre-export production validation gate (mesh integrity, printability, features, safety)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene, _props, _mech, source, pieces, bolts, pins, channels, _wrep, mold_prof, cast_prof, key = _collect_stage7_inputs(context)
        print_settings = getattr(scene, "easymold_print_settings", None)
        prep = pouring_engine.get_pouring_report(source) if source is not None else None
        vrep = vent_engine.get_venting_report(source) if source is not None else None

        gate = export_gate.run_export_gate(
            context=context,
            parts=pieces,
            settings=print_settings,
            bolts=bolts,
            pins=pins,
            pour_channels=[prep] if prep is not None else [],
            vent_channels=[vrep] if vrep is not None else [],
            mold_profile=mold_prof,
            casting_profile=cast_prof,
            cache_key=key,
        )
        level = 'INFO' if gate.overall_status == 'PASS' else 'WARNING'
        self.report({level}, f"Production Gate [{gate.overall_status}]: {len(gate.stages)} stage(s) checked")
        return {'FINISHED'}


class EASYMOLD_OT_export_with_gate(bpy.types.Operator):
    bl_idname = "object.easymold_export_with_gate"
    bl_label = "Export with Validation Gate"
    bl_description = "Validate mold via Stage 8 production gate before exporting STL/3MF and manifest. Blocks FAIL unless force_export=True."
    bl_options = {'REGISTER'}

    force_export: bpy.props.BoolProperty(
        name="Force Export Despite FAIL",
        description="Override FAIL gate and export anyway (logged in mold_manifest.json)",
        default=False,
    )
    override_reason: bpy.props.StringProperty(
        name="Override Reason",
        description="Reason recorded in mold_manifest.json when overriding FAIL",
        default="",
    )

    def execute(self, context):
        scene, props, _mech, source, pieces, bolts, pins, _channels, _wrep, mold_prof, cast_prof, key = _collect_stage7_inputs(context)
        print_settings = getattr(scene, "easymold_print_settings", None)
        if not pieces:
            self.report({'WARNING'}, "Nothing to export: generate the mold first")
            return {'FINISHED'}

        folder = props.export_folder
        if folder.startswith("//") and not bpy.data.filepath:
            self.report({'WARNING'}, "Save the .blend file first, or choose an absolute export folder")
            return {'FINISHED'}
        folder = bpy.path.abspath(folder)

        reason_txt = self.override_reason or (getattr(print_settings, "force_export_reason", "") if print_settings else "")
        prep = pouring_engine.get_pouring_report(source) if source is not None else None
        vrep = vent_engine.get_venting_report(source) if source is not None else None

        gate = export_gate.run_export_gate(
            context=context,
            parts=pieces,
            settings=print_settings,
            force_export=self.force_export,
            force_reason=reason_txt,
            bolts=bolts,
            pins=pins,
            pour_channels=[prep] if prep is not None else [],
            vent_channels=[vrep] if vrep is not None else [],
            mold_profile=mold_prof,
            casting_profile=cast_prof,
            cache_key=key,
        )

        # CRITICAL GATE RULE: Never write any file when FAIL and force_export=False!
        if gate.overall_status == 'FAIL' and not self.force_export:
            self.report(
                {'WARNING'},
                f"Export BLOCKED by Production Gate [FAIL]: {gate.reasons[0] if gate.reasons else 'validation failed'}",
            )
            return {'FINISHED'}

        export_list = export.printable(utils.find_result(source), props.export_master) if source is not None else pieces
        if not export_list:
            export_list = pieces
        base_name = source.name if source is not None else "EasyMold"
        try:
            paths, _info = export.export_pieces(export_list, folder, props.export_format, base_name)
            anim_plan = animation_engine.get_animation_plan(source) if source is not None else None
            asm_seq = [s.piece_name for s in getattr(anim_plan, "steps", [])] if anim_plan is not None else []
            manifest = manufacturing_bundle.generate_manifest(
                parts=export_list,
                settings=print_settings,
                gate_report=gate,
                profiles={"mold_profile": mold_prof, "casting_profile": cast_prof},
                bolts=bolts,
                pins=pins,
                assembly_sequence=asm_seq,
            )
            manifest_path = os.path.join(folder, "mold_manifest.json")
            manufacturing_bundle.write_manifest(manifest_path, manifest)
            summary_path = os.path.join(folder, "printable_summary.md")
            with open(summary_path, "w", encoding="utf-8") as sf:
                sf.write(manufacturing_bundle.generate_printable_summary(manifest))
        except OSError as e:
            self.report({'WARNING'}, f"Could not write export bundle: {e}")
            return {'FINISHED'}

        level = 'WARNING' if gate.override else 'INFO'
        self.report(
            {level},
            f"Exported {len(paths)} file(s) + mold_manifest.json to {folder} (Gate={gate.overall_status}, override={gate.override})",
        )
        return {'FINISHED'}


class EASYMOLD_OT_generate_manufacturing_bundle(bpy.types.Operator):
    bl_idname = "object.easymold_generate_manufacturing_bundle"
    bl_label = "Generate Manifest"
    bl_description = "Write mold_manifest.json and printable_summary.md to the export folder"
    bl_options = {'REGISTER'}

    def execute(self, context):
        scene, props, _mech, source, pieces, bolts, pins, _channels, _wrep, mold_prof, cast_prof, key = _collect_stage7_inputs(context)
        print_settings = getattr(scene, "easymold_print_settings", None)
        folder = props.export_folder
        if folder.startswith("//") and not bpy.data.filepath:
            self.report({'WARNING'}, "Save the .blend file first, or choose an absolute export folder")
            return {'FINISHED'}
        folder = bpy.path.abspath(folder)
        gate = export_gate.get_last_gate_report(key)
        if gate is None:
            gate = export_gate.run_export_gate(
                context=context, parts=pieces, settings=print_settings,
                bolts=bolts, pins=pins, mold_profile=mold_prof, casting_profile=cast_prof, cache_key=key,
            )
        anim_plan = animation_engine.get_animation_plan(source) if source is not None else None
        asm_seq = [s.piece_name for s in getattr(anim_plan, "steps", [])] if anim_plan is not None else []
        manifest = manufacturing_bundle.generate_manifest(
            parts=pieces,
            settings=print_settings,
            gate_report=gate,
            profiles={"mold_profile": mold_prof, "casting_profile": cast_prof},
            bolts=bolts,
            pins=pins,
            assembly_sequence=asm_seq,
        )
        manifest_path = os.path.join(folder, "mold_manifest.json")
        manufacturing_bundle.write_manifest(manifest_path, manifest)
        summary_path = os.path.join(folder, "printable_summary.md")
        with open(summary_path, "w", encoding="utf-8") as sf:
            sf.write(manufacturing_bundle.generate_printable_summary(manifest))
        self.report({'INFO'}, f"Manifest written to {manifest_path}")
        return {'FINISHED'}


def _resolve_report_dir(scene):
    rset = getattr(scene, "easymold_report_settings", None)
    raw = getattr(rset, "output_dir", "") if rset is not None else ""
    if not raw or (raw.startswith("//") and not bpy.data.filepath):
        import tempfile
        return os.path.join(tempfile.gettempdir(), "easymold_reports")
    return bpy.path.abspath(raw)


class EASYMOLD_OT_generate_report(bpy.types.Operator):
    bl_idname = "object.easymold_generate_report"
    bl_label = "Generate Engineering Report"
    bl_description = "Collect existing Stage 2-8 results into HTML (+ optional PDF) and save a history snapshot. Never re-runs analyses."
    bl_options = {'REGISTER'}

    def execute(self, context):
        scene = context.scene
        rset = getattr(scene, "easymold_report_settings", None)
        out_dir = _resolve_report_dir(scene)
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as exc:
            self.report({'WARNING'}, f"OUTPUT_PATH_INVALID: {exc}")
            return {'FINISHED'}

        hist_dir = os.path.join(out_dir, "easymold_history")
        lang = (getattr(rset, "language", "TR") if rset else "TR").lower()
        inc_img = bool(getattr(rset, "include_images", True)) if rset else True
        emb_img = bool(getattr(rset, "embed_images", True)) if rset else True
        pdf_backend = str(getattr(rset, "pdf_backend", "auto")) if rset else "auto"

        # Automatically save read-only history snapshot on every report generation
        try:
            project_history_engine.save_snapshot(scene, label="report", source="report", history_dir=hist_dir)
        except Exception:
            pass

        data = report_data_collector.collect_report_data(
            scene, include_images=inc_img, history_dir=hist_dir
        )
        html_path = os.path.join(out_dir, f"easymold_report_{lang}.html")
        try:
            report_html_renderer.render_html(data, html_path, embed_images=emb_img, lang=lang)
        except Exception as exc:
            self.report({'WARNING'}, f"HTML_RENDER_ERROR: {exc}")
            return {'FINISHED'}

        pdf_path = os.path.join(out_dir, f"easymold_report_{lang}.pdf")
        pdf_res = report_pdf_exporter.export_pdf(html_path, pdf_path, backend=pdf_backend, open_browser=False)

        if rset is not None:
            rset.last_html_path = html_path
            rset.last_pdf_status = f"{pdf_res.status} ({pdf_res.backend_used})"

        level = 'INFO' if pdf_res.status in ('PASS', 'SKIP') else 'WARNING'
        self.report({level}, f"HTML: {html_path} | PDF: {pdf_res.status} ({pdf_res.reason or pdf_res.backend_used})")
        return {'FINISHED'}


class EASYMOLD_OT_save_snapshot(bpy.types.Operator):
    bl_idname = "object.easymold_save_snapshot"
    bl_label = "Save Snapshot"
    bl_description = "Save a read-only Stage 2-8 revision snapshot to easymold_history/"
    bl_options = {'REGISTER'}

    label: bpy.props.StringProperty(default="manual")

    def execute(self, context):
        scene = context.scene
        hist_dir = os.path.join(_resolve_report_dir(scene), "easymold_history")
        meta = project_history_engine.save_snapshot(scene, label=self.label, source="manual", history_dir=hist_dir)
        self.report({'INFO'}, f"Snapshot rev_{meta.rev:03d} ({meta.summary_status}, sha256={meta.sha256[:10]})")
        return {'FINISHED'}


class EASYMOLD_OT_diff_revisions(bpy.types.Operator):
    bl_idname = "object.easymold_diff_revisions"
    bl_label = "Compare Revisions"
    bl_description = "Compare two saved revision snapshots (status transitions, parameters, BOM)"
    bl_options = {'REGISTER'}

    def execute(self, context):
        scene = context.scene
        rset = getattr(scene, "easymold_report_settings", None)
        rev_a = int(getattr(rset, "diff_rev_a", 1)) if rset else 1
        rev_b = int(getattr(rset, "diff_rev_b", 2)) if rset else 2
        hist_dir = os.path.join(_resolve_report_dir(scene), "easymold_history")
        diff = project_history_engine.diff_revisions(rev_a, rev_b, history_dir=hist_dir)
        if rset is not None:
            rset.last_diff_summary = diff.summary
        self.report({'INFO'}, diff.summary)
        return {'FINISHED'}


class EASYMOLD_OT_capture_screenshots(bpy.types.Operator):
    bl_idname = "object.easymold_capture_screenshots"
    bl_label = "Capture Screenshots"
    bl_description = "Capture headless-safe camera screenshot or display-only cross-section PNG"
    bl_options = {'REGISTER'}

    cross_section: bpy.props.BoolProperty(default=False)

    def execute(self, context):
        scene = context.scene
        rset = getattr(scene, "easymold_report_settings", None)
        out_dir = _resolve_report_dir(scene)
        max_w = int(getattr(rset, "max_shot_width", 1280)) if rset else 1280
        max_h = int(getattr(rset, "max_shot_height", 720)) if rset else 720

        if self.cross_section:
            obj = context.active_object
            out_p = os.path.join(out_dir, "cross_sections", "cross_section_001.png")
            pt = tuple(obj.location) if obj is not None else (0.0, 0.0, 0.0)
            res = cross_section_renderer.render_cross_section(scene, obj, (0.0, 0.0, 1.0), pt, out_p, max_w, max_h)
        else:
            out_p = os.path.join(out_dir, "screenshots", "shot_001.png")
            res = screenshot_capture.capture_viewport(scene, out_p, mode="camera", max_width=max_w, max_height=max_h)

        level = 'INFO' if res.status == 'PASS' else 'WARNING'
        self.report({level}, f"Capture [{res.status}]: {res.path or res.reason}")
        return {'FINISHED'}


class EASYMOLD_OT_export_report_pdf(bpy.types.Operator):
    bl_idname = "object.easymold_export_report_pdf"
    bl_label = "Export Report PDF"
    bl_description = "Export latest HTML report to PDF via wkhtmltopdf or honest manual browser fallback"
    bl_options = {'REGISTER'}

    def execute(self, context):
        scene = context.scene
        rset = getattr(scene, "easymold_report_settings", None)
        html_p = getattr(rset, "last_html_path", "") if rset else ""
        if not html_p or not os.path.isfile(html_p):
            self.report({'WARNING'}, "Önce HTML raporu oluşturun")
            return {'FINISHED'}
        pdf_p = os.path.splitext(html_p)[0] + ".pdf"
        backend = str(getattr(rset, "pdf_backend", "auto")) if rset else "auto"
        res = report_pdf_exporter.export_pdf(html_p, pdf_p, backend=backend, open_browser=True)
        if rset is not None:
            rset.last_pdf_status = f"{res.status} ({res.backend_used})"
        level = 'INFO' if res.status == 'PASS' else 'WARNING'
        self.report({level}, f"PDF [{res.status}]: {res.reason or res.path}")
        return {'FINISHED'}


def _weights_from_vset(vset):
    if vset is None:
        return None
    return {
        "demold_safety": float(vset.w_demold_safety),
        "fastening_integrity": float(vset.w_fastening_integrity),
        "sealing_leak_safety": float(vset.w_sealing_leak_safety),
        "material_efficiency": float(vset.w_material_efficiency),
        "part_count_simplicity": float(vset.w_part_count_simplicity),
        "wall_printability": float(vset.w_wall_printability),
        "bending_clamping_stability": float(vset.w_bending_clamping_stability),
        "mesh_gate_readiness": float(vset.w_mesh_gate_readiness),
    }


class EASYMOLD_OT_run_full_pipeline(bpy.types.Operator):
    bl_idname = "object.easymold_run_full_pipeline"
    bl_label = "Run 3-Variant Pipeline"
    bl_description = "Analyze model, generate 3 deterministic mold variants, evaluate in isolated sandboxes, score across 8 criteria, and simulate winner (never mutates active scene)"
    bl_options = {'REGISTER'}

    def execute(self, context):
        scene = context.scene
        source = utils.resolve_source(context.active_object)
        if source is None:
            self.report({'WARNING'}, "Aktif bir 3D mesh seçin")
            return {'FINISHED'}
        vset = getattr(scene, "easymold_variant_settings", None)
        if not bool(scene.get("easymold_variant_cancel", False)):
            scene["easymold_variant_cancel"] = False
        out = variant_report.run_full_pipeline(
            source,
            context=context,
            weights=_weights_from_vset(vset),
            fast_mode=bool(vset.fast_mode) if vset else True,
            timeout_sec=float(vset.timeout_sec) if vset else 180.0,
            cache_key=source.name,
        )
        if vset is not None:
            vset.last_winner_id = str(out.get("winner_id") or "")
            vset.last_pipeline_status = str(out.get("status", "SKIP"))
        level = 'INFO' if out.get("status") == 'PASS' else 'WARNING'
        self.report({level}, f"Variant Pipeline [{out.get('status')}]: winner={out.get('winner_id') or 'NONE'}")
        return {'FINISHED'}


class EASYMOLD_OT_cancel_variant_pipeline(bpy.types.Operator):
    bl_idname = "object.easymold_cancel_variant_pipeline"
    bl_label = "Cancel Pipeline"
    bl_description = "Set cancel flag to stop variant pipeline cleanly at the next stage boundary"
    bl_options = {'REGISTER'}

    def execute(self, context):
        context.scene["easymold_variant_cancel"] = True
        self.report({'WARNING'}, "İptal bayrağı ayarlandı")
        return {'FINISHED'}


class EASYMOLD_OT_simulate_winner(bpy.types.Operator):
    bl_idname = "object.easymold_simulate_winner"
    bl_label = "Simulate Winner"
    bl_description = "Simulate the winning mold variant in an isolated sandbox (does not mutate active scene)"
    bl_options = {'REGISTER'}

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        if source is None:
            self.report({'WARNING'}, "Aktif model yok")
            return {'FINISHED'}
        last = variant_report.get_last_pipeline_result(source.name)
        winner_cfg = last.get("winner_config") if last else None
        sim = best_design_simulator.simulate_winner(source, winner_cfg, context=context)
        level = 'INFO' if sim.status == 'PASS' else 'WARNING'
        self.report({level}, f"Winner Simulation [{sim.status}]: {sim.step_count} step(s), {sim.total_frames} frame(s)")
        return {'FINISHED'}


class EASYMOLD_OT_apply_winner(bpy.types.Operator):
    bl_idname = "object.easymold_apply_winner"
    bl_label = "Apply Winner to Scene"
    bl_description = "Build the winning mold variant into the active scene with EM_Winner_ prefix (requires confirmation checkbox)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scene = context.scene
        vset = getattr(scene, "easymold_variant_settings", None)
        if vset is None or not bool(vset.winner_apply_confirmed):
            self.report({'WARNING'}, "Onay kutusunu işaretleyin (Confirm Apply Winner)")
            return {'CANCELLED'}

        source = utils.resolve_source(context.active_object)
        if source is None:
            self.report({'WARNING'}, "Aktif model yok")
            return {'CANCELLED'}
        last = variant_report.get_last_pipeline_result(source.name)
        winner_cfg = last.get("winner_config") if last else None
        if winner_cfg is None:
            self.report({'WARNING'}, "Uygulanacak kazanan varyant yok (önce pipeline çalıştırın)")
            return {'CANCELLED'}

        res = best_design_simulator.apply_winner_to_scene(source, winner_cfg, context=context)
        # Auto-reset confirmation checkbox to prevent accidental second click
        vset.winner_apply_confirmed = False
        self.report({'INFO'}, f"Applied {winner_cfg.variant_id}: {res['piece_count']} piece(s) in {res['collection']}")
        return {'FINISHED'}


class EASYMOLD_OT_system_verification(bpy.types.Operator):
    bl_idname = "object.easymold_system_verification"
    bl_label = "Run System Verification"
    bl_description = "Run Stage 10E system verification (Blender compat, i18n, error recovery, docs checklist)"
    bl_options = {'REGISTER'}

    def execute(self, context):
        bl = system_verification.verify_blender_compat()
        tr_c = system_verification.verify_i18n_complete()
        er = system_verification.verify_error_recovery(context=context)
        dc = docs_generator.verify_docs_complete()
        ok = all(x["status"] == "PASS" for x in (bl, tr_c, er, dc))
        level = 'INFO' if ok else 'WARNING'
        self.report({level}, f"System Verification [{'PASS' if ok else 'FAIL'}]: blender={bl['status']}, i18n={tr_c['status']}, recovery={er['status']}, docs={dc['status']}")
        return {'FINISHED'}


class EASYMOLD_OT_create_backup(bpy.types.Operator):
    bl_idname = "object.easymold_create_backup"
    bl_label = "Create Settings Backup"
    bl_description = "Create a SHA-256 checksum-protected backup of all 4 EasyMold PropertyGroups"
    bl_options = {'REGISTER'}

    label: bpy.props.StringProperty(default="manual")

    def execute(self, context):
        bdir = os.path.join(_resolve_report_dir(context.scene), "easymold_backups")
        meta = backup_manager.create_backup(context.scene, bdir, label=self.label)
        self.report({'INFO'}, f"Backup saved: {meta.backup_id} (sha256={meta.sha256[:10]})")
        return {'FINISHED'}


class EASYMOLD_OT_restore_backup(bpy.types.Operator):
    bl_idname = "object.easymold_restore_backup"
    bl_label = "Restore Latest Backup"
    bl_description = "Verify SHA-256 checksum and restore the latest EasyMold settings backup"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        bdir = os.path.join(_resolve_report_dir(context.scene), "easymold_backups")
        bkps = backup_manager.list_backups(bdir)
        if not bkps:
            self.report({'WARNING'}, "Geri yüklenecek yedek bulunamadı")
            return {'FINISHED'}
        res = backup_manager.restore_backup(context.scene, bkps[-1].path)
        level = 'INFO' if res.get("ok") else 'WARNING'
        self.report({level}, f"Restore [{res.get('status')}]: {res.get('reason', 'ok')}")
        return {'FINISHED'}


class EASYMOLD_OT_apply_revision_parameters(bpy.types.Operator):
    bl_idname = "object.easymold_apply_revision_parameters"
    bl_label = "Apply Revision Parameters"
    bl_description = "Dry-run preview (confirm=False) or atomically apply saved revision parameters (confirm=True). Does not alter geometry."
    bl_options = {'REGISTER', 'UNDO'}

    rev_n: bpy.props.IntProperty(name="Revision", default=1, min=1)
    confirm: bpy.props.BoolProperty(name="Confirm Apply", default=False)

    def execute(self, context):
        scene = context.scene
        rset = getattr(scene, "easymold_report_settings", None)
        target_rev = self.rev_n if self.rev_n > 0 else (int(getattr(rset, "diff_rev_a", 1)) if rset else 1)
        hdir = os.path.join(_resolve_report_dir(scene), "easymold_history")
        rep = backup_manager.apply_revision_parameters(scene, target_rev, confirm=self.confirm, history_dir=hdir)
        if rset is not None:
            rset.last_diff_summary = rep.reason
        level = 'INFO' if rep.status == 'PASS' else 'WARNING'
        self.report({level}, f"Rollback rev_{target_rev:03d} [{rep.status}]: {rep.reason}")
        return {'FINISHED'}


class EASYMOLD_OT_verify_release(bpy.types.Operator):
    bl_idname = "object.easymold_verify_release"
    bl_label = "Run Release Check"
    bl_description = "Verify blender_manifest.toml, SPDX license headers, version consistency, clean ZIP package, and Blender smoke test"
    bl_options = {'REGISTER'}

    def execute(self, context):
        out_dir = os.path.join(_resolve_report_dir(context.scene), "release")
        rep = release_manager.run_release_check(out_dir, run_smoke=True)
        level = 'INFO' if rep.release_ready else 'WARNING'
        self.report({level}, f"Release Check [{rep.overall_status}] ready={rep.release_ready} | blockers={len(rep.blockers)}")
        return {'FINISHED'}


class EASYMOLD_OT_build_package(bpy.types.Operator):
    bl_idname = "object.easymold_build_package"
    bl_label = "Build Clean ZIP Package"
    bl_description = "Build a clean whitelist release ZIP excluding __pycache__, tests, and .blend files"
    bl_options = {'REGISTER'}

    def execute(self, context):
        out_dir = os.path.join(_resolve_report_dir(context.scene), "release")
        pkg = release_manager.build_package(out_dir)
        level = 'INFO' if pkg.ok else 'WARNING'
        self.report({level}, f"Package [{pkg.status}]: {pkg.zip_path} ({pkg.files_count} files, {pkg.size_kb:.1f} KB)")
        return {'FINISHED'}


class EASYMOLD_OT_semantic_analyze(bpy.types.Operator):
    bl_idname = "object.easymold_semantic_analyze"
    bl_label = "Anlamsal Model Analizi"
    bl_description = "Run Stage 11A semantic & topological analysis (islands, thin wings, depth layers)"
    bl_options = {'REGISTER'}

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        if source is None:
            self.report({'WARNING'}, "Aktif bir 3D mesh seçin")
            return {'FINISHED'}
        res = advanced_topology_analyzer.analyze_semantic_topology(source)
        vset = getattr(context.scene, "easymold_variant_settings", None)
        if vset is not None:
            vset.semantic_analysis_json = json.dumps(res.to_dict(), ensure_ascii=False)
            vset.semantic_analysis_summary = res.turkish_summary
        level = 'INFO' if res.status == 'PASS' else 'WARNING'
        self.report({level}, res.turkish_summary)
        return {'FINISHED'}


class EASYMOLD_OT_auto_generate_mold(bpy.types.Operator):
    bl_idname = "object.easymold_auto_generate_mold"
    bl_label = "Bu Analize Göre Kalıbı Otomatik Üret"
    bl_description = "Run Stage 11B automated mold & hardware generation (EM_Bolt_, EM_Pin_, EM_Pour_, EM_Vent_) from Stage 11A analysis"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        if source is None:
            self.report({'WARNING'}, "Aktif bir 3D mesh seçin")
            return {'CANCELLED'}

        wm = context.window_manager
        vset = getattr(context.scene, "easymold_variant_settings", None)

        # Ensure Stage 11A semantic analysis is available
        sem = advanced_topology_analyzer.analyze_semantic_topology(source)
        if vset is not None:
            vset.semantic_analysis_json = json.dumps(sem.to_dict(), ensure_ascii=False)
            vset.semantic_analysis_summary = sem.turkish_summary

        def _on_progress(step_idx: int, total_steps: int, msg: str) -> None:
            try:
                wm.easymold_progress = float(step_idx) / float(max(total_steps, 1))
                wm.easymold_status = msg
                wm.progress_update(step_idx)
            except Exception:
                pass

        wm.easymold_running = True
        try:
            try:
                wm.progress_begin(0, 5)
            except Exception:
                pass
            res = auto_mold_orchestrator.auto_generate_mold(
                source,
                context=context,
                semantic_report=sem,
                bake_hardware=True,
                progress_callback=_on_progress,
            )
        finally:
            try:
                wm.progress_end()
            except Exception:
                pass
            wm.easymold_running = False
            wm.easymold_progress = 0.0
            wm.easymold_status = ""

        if vset is not None:
            vset.auto_mold_last_report = res.summary_tr
        level = 'INFO' if res.status in ('PASS', 'WARNING') else 'ERROR'
        self.report({level}, res.summary_tr)
        return {'FINISHED'}


class EASYMOLD_OT_delete_added_holes(bpy.types.Operator):
    bl_idname = "object.easymold_delete_added_holes"
    bl_label = "Eklenen Delikleri Sil"
    bl_description = "Delete only EM_Bolt_, EM_Pin_, EM_Pour_, EM_Vent_ objects and unapplied modifiers (requires confirmation checkbox)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        vset = getattr(context.scene, "easymold_variant_settings", None)
        if vset is None or not bool(vset.confirm_delete_holes):
            self.report({'WARNING'}, "Silme iptal edildi: onay kutusunu işaretleyin (confirm_delete_holes=False)")
            return {'CANCELLED'}

        rep = hole_manager.delete_added_holes(context=context, confirm=True)
        # Auto-reset confirmation checkbox to prevent accidental second click
        vset.confirm_delete_holes = False
        vset.hole_manager_last_report = rep.summary_tr

        if rep.status == hole_manager.WARNING:
            self.report({'WARNING'}, rep.summary_tr)
        elif rep.status == hole_manager.PASS:
            self.report({'INFO'}, rep.summary_tr)
        else:
            self.report({'INFO'}, rep.summary_tr)
        return {'FINISHED'}


class EASYMOLD_OT_copy_error_report(bpy.types.Operator):
    bl_idname = "object.easymold_copy_error_report"
    bl_label = "Hata Raporunu Kopyala"
    bl_description = "Diagnose active mesh and copy formatted Turkish error report to clipboard (headless-safe)"
    bl_options = {'REGISTER'}

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        diag = error_reporter.diagnose_object_errors(source)
        res = error_reporter.copy_error_to_clipboard(diag.formatted_report, context=context)
        vset = getattr(context.scene, "easymold_variant_settings", None)
        if vset is not None:
            vset.last_error_report_text = diag.formatted_report
            vset.last_error_report_status = res["summary_tr"]
        level = 'INFO' if res["ok"] else 'WARNING'
        self.report({level}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_download_error_txt(bpy.types.Operator):
    bl_idname = "object.easymold_download_error_txt"
    bl_label = "Hata Raporunu TXT İndir"
    bl_description = "Save formatted Turkish error report to ~/Downloads (or temp directory fallback)"
    bl_options = {'REGISTER'}

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        diag = error_reporter.diagnose_object_errors(source)
        res = error_reporter.download_error_txt(diag.formatted_report)
        vset = getattr(context.scene, "easymold_variant_settings", None)
        if vset is not None:
            vset.last_error_report_text = diag.formatted_report
            vset.last_error_report_status = res["summary_tr"]
        level = 'INFO' if not res["used_fallback"] else 'WARNING'
        self.report({level}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_auto_fix_error(bpy.types.Operator):
    bl_idname = "object.easymold_auto_fix_error"
    bl_label = "Otomatik Düzelt (Auto-Fix)"
    bl_description = "Take pre_auto_fix backup and automatically repair non-manifold edges, flipped normals, and degenerate faces"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        source = utils.resolve_source(context.active_object)
        if source is None:
            self.report({'WARNING'}, "Aktif bir 3D mesh seçin")
            return {'CANCELLED'}
        bdir = os.path.join(_resolve_report_dir(context.scene), "easymold_backups")
        rep = error_reporter.auto_fix_object_errors(source, context=context, backup_dir=bdir)
        vset = getattr(context.scene, "easymold_variant_settings", None)
        if vset is not None:
            vset.last_error_report_status = rep.summary_tr
        level = 'INFO' if rep.status == error_reporter.PASS else ('WARNING' if rep.status == error_reporter.WARNING else 'ERROR')
        self.report({level}, rep.summary_tr)
        return {'FINISHED'}


class EASYMOLD_OT_toggle_simple_mode(bpy.types.Operator):
    bl_idname = "object.easymold_toggle_simple_mode"
    bl_label = "Mod Değiştir"
    bl_description = "Kolay Mod (Sihirbaz) ve Gelişmiş Mod arasında geçiş yap"
    bl_options = {'REGISTER'}

    enable: bpy.props.BoolProperty(name="Kolay Mod", default=False)

    def execute(self, context):
        props = getattr(context.scene, "easymold_props", None)
        if props is not None:
            props.simple_mode = bool(self.enable)
            props.ui_mode_v9 = 'EASY' if bool(self.enable) else 'ADVANCED'
        return {'FINISHED'}


class EASYMOLD_OT_wizard_analyze(bpy.types.Operator):
    bl_idname = "object.easymold_wizard_analyze"
    bl_label = "1. Modeli Analiz Et"
    bl_description = "Seçili modeli anlamsal analiz et, yazıcı tabla sığma ve kürlenme uyumu kontrolü yap (Stage 11A + 13B)"
    bl_options = {'REGISTER'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None:
            self.report({'WARNING'}, "Lütfen önce bir 3D mesh modeli seçin.")
            return {'CANCELLED'}
        props = context.scene.easymold_props
        res = advanced_topology_analyzer.analyze_model_semantic(source)
        # v4.5.0 + v6.2.0 + v7.0.0: Zonal Easy/Hard + Domain + Mesh-Topology Candidate Regions + Visual-Only Hints
        from . import (
            anatomical_region_visualizer as arv,
            geometric_accessibility_engine as gae,
            memory_manager as mm,
            topology_anatomy_analyzer as taa,
        )
        zres = gae.analyze_easy_hard_zones(source, n_fibonacci=24, max_samples=500)
        drep = taa.analyze_domain_and_topology(source)
        reg_rep = arv.decompose_geometric_regions(source)
        vhints = taa.inspect_material_color_hints(source)
        full_summary = f"{drep.summary_tr} | {reg_rep.get('note_tr', '')} | {res.turkish_summary} | {zres['summary_tr']}"
        context.scene.easymold_wizard_analysis = full_summary
        context.scene["easymold_hard_zones_json"] = json.dumps(zres, ensure_ascii=False)
        context.scene["easymold_domain_json"] = json.dumps(drep.to_dict(), ensure_ascii=False)
        context.scene["easymold_regions_json"] = json.dumps(reg_rep, ensure_ascii=False)
        context.scene["easymold_visual_hints_json"] = json.dumps(vhints, ensure_ascii=False)
        context.scene.easymold_wizard_short_status = (
            f"{drep.domain_tr} (%{drep.confidence*100:.0f}) | Simetri={drep.bilateral_symmetry_axis} | "
            f"Kilit=%{drep.hard_zone_pct:.1f} | Yöntem={drep.recommended_workflow}"
        )
        if drep.warnings_tr:
            context.scene.easymold_wizard_short_advice = drep.warnings_tr[0][:120]
        else:
            context.scene.easymold_wizard_short_advice = (
                f"Önerilen yöntem: {drep.recommended_workflow} (Ayrım={drep.recommended_parting_axis})"
            )
        mm.enforce_memory_budget()

        fit = printer_profiles.check_printer_and_material(
            res.bbox_mm,
            printer_id=getattr(props, "wizard_printer_profile", "BAMBU_256"),
            cast_preset_id=getattr(props, "wizard_cast_preset", "RESIN_EPOXY"),
            margin_mm=float(getattr(props, "margin", 10.0)),
        )
        context.scene.easymold_wizard_fit_summary = fit.summary_tr

        vset = getattr(context.scene, "easymold_variant_settings", None)
        if vset is not None:
            vset.semantic_analysis_json = json.dumps(res.to_dict(), ensure_ascii=False)
            vset.semantic_analysis_summary = full_summary
            vset.last_error_report_text = ""
        level = 'INFO' if (res.status == 'PASS' and fit.status == 'PASS') else 'WARNING'
        self.report({level}, f"{full_summary} | {fit.summary_tr}")
        return {'FINISHED'}


class EASYMOLD_OT_draft_heatmap(bpy.types.Operator):
    bl_idname = "object.easymold_draft_heatmap"
    bl_label = "Draft / Undercut Isı Haritası"
    bl_description = "3 renkli çıkarılabilirlik ısı haritası boya (Yeşil=Güvenli, Sarı=Dik Duvar, Kırmızı=Ters Açı) ve silüet ayrım çizgisini tespit et"
    bl_options = {'REGISTER', 'UNDO'}

    pull_axis: bpy.props.StringProperty(default="Z")

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None:
            self.report({'WARNING'}, "Lütfen önce bir 3D mesh modeli seçin.")
            return {'CANCELLED'}
        rep = draft_heatmap_engine.analyze_draft_and_silhouette(
            source, pull_axis=self.pull_axis or "Z", min_draft_deg=2.0, paint=True
        )
        context.scene.easymold_draft_heatmap_summary = rep.summary_tr
        level = 'INFO' if rep.status == 'PASS' else 'WARNING'
        self.report({level}, rep.summary_tr)
        return {'FINISHED'}


class EASYMOLD_OT_wizard_explode_toggle(bpy.types.Operator):
    bl_idname = "object.easymold_wizard_explode_toggle"
    bl_label = "Patlat / Kapat"
    bl_description = "Üretilen kalıp parçalarını patlatılmış veya kapalı montaj görünümüne geçir"
    bl_options = {'REGISTER', 'UNDO'}

    explode: bpy.props.BoolProperty(default=True)

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        res = auto_mold_orchestrator.toggle_automold_explode(
            source=source, context=context, explode=bool(self.explode)
        )
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res["summary_tr"][:160]
        level = 'INFO' if res["ok"] else 'WARNING'
        self.report({level}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_create_fit_test_plate(bpy.types.Operator):
    bl_idname = "object.easymold_create_fit_test_plate"
    bl_label = "Tolerans Test Plakası Oluştur"
    bl_description = "3D yazıcınız için 0.15-0.35 mm pim-yuva boşluğu kalibrasyon plakası ve test pimi üret"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        res = printer_profiles.create_fit_test_plate(context=context)
        self.report({'INFO'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_generate_benchmark_molds(bpy.types.Operator):
    bl_idname = "object.easymold_generate_benchmark_molds"
    bl_label = "25 Farklı Test Kalıbı Üret & Kaydet"
    bl_description = "25 farklı geometride test kalıbı üretir, her biri için 14-nokta QA çalıştırır ve ayrı klasörlere (.blend + STL + JSON) kaydeder"
    bl_options = {'REGISTER'}

    count: bpy.props.IntProperty(name="Kalıp Sayısı", default=25, min=1, max=25)
    save_blend: bpy.props.BoolProperty(name=".blend Kaydet", default=True)
    export_stl: bpy.props.BoolProperty(name="STL Dışa Aktar", default=True)

    def execute(self, context):
        out_dir = os.path.join(_resolve_report_dir(context.scene), "easymold_benchmark_molds")
        summary = mold_benchmark_suite.run_benchmark_suite(
            output_dir=out_dir,
            count=int(self.count),
            save_blend=bool(self.save_blend),
            export_stl=bool(self.export_stl),
        )
        msg = (
            f"Test Kalıp Paketi Tamamlandı: {summary['production_ready_count']}/{summary['total_models']} "
            f"üretime hazır ({summary['total_elapsed_sec']} s) -> {summary['output_dir']}"
        )
        level = 'INFO' if summary['fail_count'] == 0 else 'WARNING'
        self.report({level}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_create_draft(bpy.types.Operator):
    bl_idname = "object.easymold_create_draft"
    bl_label = "Kalıp Taslağı Oluştur"
    bl_description = "Hafif tel kafes kalıp taslağı oluştur (Aşama A — ağır Boolean yapmadan önizleme)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        res = wireframe_draft_engine.create_mold_draft_wireframe(source, context=context)
        context.scene.easymold_wizard_short_status = res["summary_tr"]
        self.report({'INFO' if res["ok"] else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_confirm_build_mold(bpy.types.Operator):
    bl_idname = "object.easymold_confirm_build_mold"
    bl_label = "Kalıbı Oluştur"
    bl_description = "Taslağı onayla ve gerçek kalıp geometrisini (baked pim/cıvata/kanallarla) oluştur (Aşama B)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None:
            self.report({'WARNING'}, "Önce bir 3D mesh seçin.")
            return {'CANCELLED'}
        res = wireframe_draft_engine.confirm_draft_and_build_mold(source, context=context)
        context.scene.easymold_wizard_short_status = res.summary_tr
        vset = getattr(context.scene, "easymold_variant_settings", None)
        if vset is not None:
            vset.auto_mold_last_report = res.summary_tr
        self.report({'INFO' if res.status in ('PASS', 'WARNING') else 'ERROR'}, res.summary_tr)
        return {'FINISHED'}


class EASYMOLD_OT_add_symmetric_cut(bpy.types.Operator):
    bl_idname = "object.easymold_add_symmetric_cut"
    bl_label = "Simetrik Kesim Ekle"
    bl_description = "Bağımsız simetrik çapraz kesim düzlemi ekle (3-4 adet eklenebilir)"
    bl_options = {'REGISTER', 'UNDO'}

    axis: bpy.props.EnumProperty(items=[('X', "X", ""), ('Y', "Y", ""), ('Z', "Z", "")], default='X')
    angle_deg: bpy.props.FloatProperty(name="Açı", default=35.0, min=-85.0, max=85.0)
    symmetric: bpy.props.BoolProperty(name="Simetrik", default=True)

    def execute(self, context):
        props = getattr(context.scene, "easymold_props", None)
        source = auto_mold_orchestrator.resolve_real_source(context)
        eff_ang = float(self.angle_deg)
        if props is not None and abs(float(getattr(props, "manual_cut_angle_deg", 0.0))) > 0.1 and abs(eff_ang - 35.0) < 1e-4:
            eff_ang = float(props.manual_cut_angle_deg)
        at_cur = bool(getattr(props, "manual_cut_at_cursor", False)) if props is not None else False
        res = symmetric_cut_engine.add_cut_tool(
            source, axis=self.axis, angle_deg=eff_ang, symmetric=self.symmetric, at_cursor=at_cur, context=context
        )
        tool_obj = bpy.data.objects.get(res.get("tool_name", ""))
        if tool_obj is not None:
            try:
                for o in list(context.selected_objects):
                    o.select_set(False)
                tool_obj.select_set(True)
                context.view_layer.objects.active = tool_obj
            except Exception:
                pass
        context.scene.easymold_wizard_short_status = res["summary_tr"][:160]
        self.report({'INFO'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_apply_symmetric_cuts(bpy.types.Operator):
    bl_idname = "object.easymold_apply_symmetric_cuts"
    bl_label = "Kesimleri Uygula"
    bl_description = "Eklenen tüm kesim düzlemlerini seçili kalıba uygula (V1->V2 yedekli + opsiyonel otomatik pim)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = getattr(context.scene, "easymold_props", None)
        source = auto_mold_orchestrator.resolve_real_source(context)
        res = symmetric_cut_engine.apply_cut_tools_to_mold(context=context, source=source, remove_tools_after=False)
        extra = ""
        if res.get("ok") and bool(getattr(props, "auto_repin_after_cut", True)):
            try:
                from . import regional_freeform_mold_engine as rfme
                gid = str(res.get("group_uuid", "")) or None
                coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source, group_uuid=gid)
                if coll is not None:
                    rr = rfme.repin_mold_collection(coll, props=props, source=source, context=context)
                    if int(rr.get("pins_added", 0)) > 0:
                        extra = f" (+{rr['pins_added']} pim)"
            except Exception:
                pass
        msg = res["summary_tr"] + extra
        context.scene.easymold_wizard_short_status = msg[:160]
        self.report({'INFO' if res["ok"] else 'WARNING'}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_simulate_top3_candidates(bpy.types.Operator):
    bl_idname = "object.easymold_simulate_top3_candidates"
    bl_label = "Kalıbı Simüle Et (25->En İyi 3)"
    bl_description = "25 kalıp adayını hafif analizle değerlendir ve yalnızca en iyi 3 stratejiyi gerçek geometriyle simüle et"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        res = mold_benchmark_suite.build_top_3_candidates(source, context=context)
        context.scene.easymold_wizard_short_status = res["summary_tr"]
        self.report({'INFO' if res["ok"] else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_auto_revise_mold(bpy.types.Operator):
    bl_idname = "object.easymold_auto_revise_mold"
    bl_label = "Otomatik Revize Et"
    bl_description = "Mevcut kalıbı analiz et, V1 yedeğini sakla ve somut revizyonları otomatik uygula"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        res = mold_revision_engine.auto_revise_mold(context=context, source=source, confirm=True)
        context.scene.easymold_wizard_short_status = res["summary_tr"]
        self.report({'INFO' if res["ok"] else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_auto_repair_mold(bpy.types.Operator):
    bl_idname = "object.easymold_auto_repair_mold"
    bl_label = "Kalıbı Onar"
    bl_description = "Yedek alarak açık kenar, ters normal ve bozuk mesh yüzeylerini otomatik onar"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        res = mold_revision_engine.auto_repair_mold(context=context, source=source)
        context.scene.easymold_wizard_short_status = res["summary_tr"]
        self.report({'INFO' if res["ok"] else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_usability_test(bpy.types.Operator):
    bl_idname = "object.easymold_usability_test"
    bl_label = "Kullanılabilirlik Testi"
    bl_description = "Mevcut kalıp üzerinde 19-nokta bağımsız C++ 3B çıkarılabilirlik, pim, sızdırmazlık ve baskı testi çalıştır"
    bl_options = {'REGISTER'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        if coll is not None and source is None:
            sname = str(coll.get("easymold_source_name", ""))
            source = bpy.data.objects.get(sname) if sname else None
        qa = mold_qa_validator.run_independent_mold_qa(source, coll, context.scene.easymold_props)
        recs = mold_revision_engine.generate_actionable_recommendations(source, qa, coll=coll)
        # Also propose REDUCE_PART_COUNT if piece count exceeds user's max_mold_parts target!
        max_p = int(getattr(context.scene.easymold_props, "max_mold_parts", 16))
        pcs_now = auto_mold_orchestrator.get_group_pieces(coll) if coll is not None else []
        if len(pcs_now) > max_p and not any(r.action_type == "REDUCE_PART_COUNT" for r in recs):
            recs.append(mold_revision_engine.ActionableRecommendation(
                rec_id="REC_REDUCE_PARTS",
                region="Parça Sayısı",
                problem_tr=f"Kalıp {len(pcs_now)} parçaya bölünmüş (hedef <= {max_p}).",
                action_tr="Küçük kırıntı parçaları komşularıyla birleştirerek parça sayısını azalt.",
                expected_result_tr="Daha kolay montaj ve daha az birleşim hattı.",
                risk_tr="Düşük; V-yedeği saklanır.",
                action_type="REDUCE_PART_COUNT",
            ))

        # v7.2.0: Build full clipboard-copyable Turkish error & per-part diagnostic report!
        detailed_txt = mold_qa_validator.format_detailed_qa_report_tr(
            qa, coll=coll, source=source, recommendations=recs
        )
        context.scene.easymold_qa_detailed_report_text = detailed_txt
        vset = getattr(context.scene, "easymold_variant_settings", None)
        if vset is not None:
            vset.last_error_report_text = "" if qa.production_ready else detailed_txt

        # Include exact locked/broken piece names right in the short UI status!
        locked_names = [p.name for p in pcs_now if bool(p.get("easymold_is_locked", False))]
        if locked_names and not qa.production_ready:
            l_tag = ", ".join(locked_names[:3]) + (f" (+{len(locked_names)-3})" if len(locked_names) > 3 else "")
            context.scene.easymold_wizard_short_status = f"{qa.summary_tr} | Kilitli: {l_tag}"
        else:
            context.scene.easymold_wizard_short_status = qa.summary_tr

        if qa.production_ready:
            context.scene.easymold_wizard_short_advice = "Sorun yok — üretime hazır."
            context.scene.easymold_wizard_rec_action = ""
        elif recs:
            context.scene.easymold_wizard_short_advice = recs[0].action_tr
            context.scene.easymold_wizard_rec_action = recs[0].action_type
        else:
            context.scene.easymold_wizard_short_advice = "Sorunlu parçaları 'Sorunlu Parçayı Otomatik Düzelt' ile bölebilir veya manuel kesim ekleyebilirsiniz."
            context.scene.easymold_wizard_rec_action = "AUTOFIX_LOCKED_PARTS"
        level = 'INFO' if qa.production_ready else 'WARNING'
        self.report({level}, qa.summary_tr)
        return {'FINISHED'}


class EASYMOLD_OT_copy_qa_report(bpy.types.Operator):
    bl_idname = "object.easymold_copy_qa_report"
    bl_label = "Test Raporunu Kopyala"
    bl_description = "Test Et sonucu oluşan detaylı parça bazlı hata/tanı raporunu panoya kopyala"
    bl_options = {'REGISTER'}

    def execute(self, context):
        txt = str(getattr(context.scene, "easymold_qa_detailed_report_text", "") or "")
        if not txt:
            txt = str(getattr(context.scene, "easymold_wizard_short_status", "") or "")
        if not txt:
            self.report({'WARNING'}, "Kopyalanacak test raporu yok (önce Test Et'e basın).")
            return {'CANCELLED'}
        context.window_manager.clipboard = txt
        self.report({'INFO'}, f"Test raporu panoya kopyalandı ({len(txt)} karakter).")
        return {'FINISHED'}


class EASYMOLD_OT_save_qa_report_txt(bpy.types.Operator):
    bl_idname = "object.easymold_save_qa_report_txt"
    bl_label = "Test Raporunu TXT Kaydet"
    bl_description = "Detaylı parça bazlı test ve hata raporunu TXT dosyası olarak kaydet"
    bl_options = {'REGISTER'}

    def execute(self, context):
        import os as _os, tempfile as _tf, time as _tm
        txt = str(getattr(context.scene, "easymold_qa_detailed_report_text", "") or "")
        if not txt:
            txt = str(getattr(context.scene, "easymold_wizard_short_status", "") or "")
        if not txt:
            self.report({'WARNING'}, "Kaydedilecek test raporu yok (önce Test Et'e basın).")
            return {'CANCELLED'}
        base_dir = _os.path.dirname(bpy.data.filepath) if bpy.data.filepath else _tf.gettempdir()
        if not base_dir or not _os.path.isdir(base_dir):
            base_dir = _tf.gettempdir()
        out_path = _os.path.join(base_dir, f"easymold_test_raporu_{_tm.strftime('%Y%m%d_%H%M%S')}.txt")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(txt)
        context.window_manager.clipboard = out_path
        self.report({'INFO'}, f"Test raporu kaydedildi: {out_path}")
        return {'FINISHED'}


class EASYMOLD_OT_autofix_locked_parts(bpy.types.Operator):
    bl_idname = "object.easymold_autofix_locked_parts"
    bl_label = "Sorunlu Parçayı Otomatik Düzelt"
    bl_description = "Test Et ile tespit edilen kilitli, açık kenarlı veya çok-adacıklı parçaları V-yedeği alarak hedefli olarak otomatik böl ve onar"
    bl_options = {'REGISTER', 'UNDO'}

    max_extra_parts: bpy.props.IntProperty(name="Maks Ek Parça", default=12, min=2, max=48)
    max_rounds: bpy.props.IntProperty(name="Tur", default=3, min=1, max=6)

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        res = mold_revision_engine.autofix_locked_and_broken_parts(
            context=context,
            source=source,
            max_extra_parts=int(self.max_extra_parts),
            max_rounds=int(self.max_rounds),
        )
        if not res.get("ok"):
            self.report({'WARNING'}, res.get("summary_tr", "Otomatik düzeltme yapılamadı."))
            return {'CANCELLED'}
        context.scene.easymold_wizard_short_status = res["summary_tr"]
        if res.get("detailed_report_text"):
            context.scene.easymold_qa_detailed_report_text = res["detailed_report_text"]
        if res.get("production_ready"):
            context.scene.easymold_wizard_short_advice = "Sorunlu parçalar düzeltildi — üretime hazır!"
            context.scene.easymold_wizard_rec_action = ""
        else:
            context.scene.easymold_wizard_short_advice = (
                f"Kilitli parça: {res.get('locked_before')}->{res.get('locked_after')} "
                f"({res.get('blocked_vol_before_mm3', 0):.0f}->{res.get('blocked_vol_after_mm3', 0):.0f} mm³). "
                "Kalan kilitli parçalar için tekrar çalıştırabilir veya manuel kesim ekleyebilirsiniz."
            )
            context.scene.easymold_wizard_rec_action = "AUTOFIX_LOCKED_PARTS"
        self.report({'INFO' if res.get("production_ready") else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_apply_recommendation(bpy.types.Operator):
    bl_idname = "object.easymold_apply_recommendation"
    bl_label = "Öneriyi Uygula"
    bl_description = "Test sonucu üretilen somut öneriyi (V-yedeği alarak) doğrudan kalıba uygula ve tekrar doğrula"
    bl_options = {'REGISTER', 'UNDO'}

    action_type: bpy.props.StringProperty(default="")

    def execute(self, context):
        act = self.action_type or getattr(context.scene, "easymold_wizard_rec_action", "")
        if not act:
            self.report({'WARNING'}, "Uygulanacak aktif bir öneri yok (önce Test Et'e basın).")
            return {'CANCELLED'}
        source = auto_mold_orchestrator.resolve_real_source(context)
        res = mold_revision_engine.apply_recommendation(act, context=context, source=source)
        context.scene.easymold_wizard_short_status = res["summary_tr"]
        # v4.1.0: Immediately refresh next UNTRIED recommendation after applying!
        coll_now = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        if coll_now is not None and source is None:
            sname = str(coll_now.get("easymold_source_name", ""))
            source = bpy.data.objects.get(sname) if sname else None
        if coll_now is not None and source is not None:
            qa_now = mold_qa_validator.run_independent_mold_qa(source, coll_now, context.scene.easymold_props)
            next_recs = mold_revision_engine.generate_actionable_recommendations(source, qa_now, coll=coll_now)
            if qa_now.production_ready:
                context.scene.easymold_wizard_short_advice = "Sorun yok — üretime hazır."
                context.scene.easymold_wizard_rec_action = ""
            elif next_recs:
                context.scene.easymold_wizard_short_advice = next_recs[0].action_tr
                context.scene.easymold_wizard_rec_action = next_recs[0].action_type
            else:
                context.scene.easymold_wizard_short_advice = "Otomatik öneriler tükendi — 'En Az Parçayla Optimize Et' deneyin."
                context.scene.easymold_wizard_rec_action = ""
        elif res.get("ok"):
            context.scene.easymold_wizard_rec_action = ""
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_restore_mold_version(bpy.types.Operator):
    bl_idname = "object.easymold_restore_mold_version"
    bl_label = "Önceki Sürüme Dön"
    bl_description = "Bir önceki kaydedilmiş kalıp sürümüne (V1/V2...) geri dön"
    bl_options = {'REGISTER', 'UNDO'}

    version_num: bpy.props.IntProperty(name="Sürüm", default=1, min=1)

    def execute(self, context):
        coll = auto_mold_orchestrator.resolve_mold_group(context=context)
        res = mold_revision_engine.restore_mold_version(coll, self.version_num)
        context.scene.easymold_wizard_short_status = res["summary_tr"]
        self.report({'INFO' if res["ok"] else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_draft_add_axis_cut(bpy.types.Operator):
    bl_idname = "object.easymold_draft_add_axis_cut"
    bl_label = "Canlı Eksen Kesimi"
    bl_description = "Seçili kalıpta veya taslakta X, Y, Z veya açılı kesim düzlemi ekle"
    bl_options = {'REGISTER', 'UNDO'}

    axis: bpy.props.EnumProperty(items=[('X', "X", ""), ('Y', "Y", ""), ('Z', "Z", "")], default='X')
    angle_deg: bpy.props.FloatProperty(name="Açı", default=-999.0, min=-999.0, max=85.0)

    def execute(self, context):
        props = getattr(context.scene, "easymold_props", None)
        source = auto_mold_orchestrator.resolve_real_source(context)
        eff_ang = (
            float(self.angle_deg)
            if float(self.angle_deg) > -900.0
            else float(getattr(props, "manual_cut_angle_deg", 0.0) if props is not None else 0.0)
        )
        at_cur = bool(getattr(props, "manual_cut_at_cursor", False)) if props is not None else False
        res = wireframe_draft_engine.add_live_draft_cut(
            axis=self.axis, source=source, context=context, angle_deg=eff_ang, at_cursor=at_cur
        )
        context.scene.easymold_wizard_short_status = res["summary_tr"][:160]
        self.report({'INFO' if res["ok"] else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_set_view_mode(bpy.types.Operator):
    bl_idname = "object.easymold_set_view_mode"
    bl_label = "Görünüm Modu"
    bl_description = "3D Viewport görünümünü Normal, X-Ray (saydam), Mesh (katı+tel) veya Tel Kafes moduna geçir"
    bl_options = {'REGISTER'}

    mode: bpy.props.EnumProperty(
        items=[
            ('NORMAL', "Normal", ""),
            ('XRAY', "X-Ray", ""),
            ('MESH', "Mesh", ""),
            ('WIREFRAME', "Tel Kafes", ""),
            ('XRAY_MESH', "X-Ray+Mesh", ""),
        ],
        default='XRAY',
    )

    def execute(self, context):
        res = view_mode_controller.set_view_mode(context, mode=self.mode)
        context.scene.easymold_wizard_short_status = res["summary_tr"]
        self.report({'INFO'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_export_assembly_guide(bpy.types.Operator):
    bl_idname = "object.easymold_export_assembly_guide"
    bl_label = "Montaj Kılavuzu (HTML/BOM)"
    bl_description = "Aktif kalıp için adım adım görsel HTML montaj kılavuzu, parça grafiği ve Excel uyumlu BOM CSV oluştur"
    bl_options = {'REGISTER'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        if coll is None:
            self.report({'WARNING'}, "Önce bir kalıp oluşturun.")
            return {'CANCELLED'}
        out_dir = os.path.join(_resolve_report_dir(context.scene), "easymold_assembly_guide")
        res = assembly_guide_engine.export_assembly_guide(coll, out_dir, source=source, props=context.scene.easymold_props)
        context.scene.easymold_wizard_short_status = res["summary_tr"]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_optimize_min_demoldable(bpy.types.Operator):
    bl_idname = "object.easymold_optimize_min_demoldable"
    bl_label = "En Az Parçayla Optimize Et"
    bl_description = "Önce 2, sonra 4 parça ve gerekirse yalnızca kilitlenen bölgeye lokal kesim uygulayarak en az parçalı üretilebilir kalıbı bul"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None:
            self.report({'WARNING'}, "Önce optimize edilecek 3D modeli seçin.")
            return {'CANCELLED'}
        res = auto_mold_orchestrator.optimize_minimum_demoldable_mold(source, context=context, max_local_cuts=4, bake_hardware=True)
        context.scene.easymold_wizard_short_status = res["summary_tr"]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_merge_selected_pieces(bpy.types.Operator):
    bl_idname = "object.easymold_merge_selected_pieces"
    bl_label = "Seçili Parçaları Birleştir / Kilit Ekle"
    bl_description = "Seçili 2+ kalıp parçasına gerçek Boolean UNION, Erkek-Dişi Kilit, Kırlangıç Geçme veya Yapıştırıcı Kanalı uygula"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = context.scene.easymold_props
        sel = [o for o in context.selected_objects if o.type == 'MESH']
        res = symmetric_cut_engine.join_selected_mold_pieces(
            sel,
            mode=str(getattr(props, "merge_joint_mode", "UNION")),
            glue_clearance_mm=float(getattr(props, "merge_glue_clearance_mm", 0.25)),
            context=context,
        )
        context.scene.easymold_wizard_short_status = res["summary_tr"]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_wizard_print_layout(bpy.types.Operator):
    bl_idname = "object.easymold_wizard_print_layout"
    bl_label = "Yatay Baskı Düzeni"
    bl_description = "Tüm kalıp parçalarını 3D baskı için Z=0 düzleminde yatay sırayla diz veya kapalı montaj konumuna geri al"
    bl_options = {'REGISTER', 'UNDO'}

    arrange: bpy.props.BoolProperty(name="Yatay Diz", default=True)
    gap_mm: bpy.props.FloatProperty(name="Boşluk (mm)", default=8.0, min=2.0, max=50.0)

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        res = auto_mold_orchestrator.arrange_automold_print_bed(
            context=context, source=source, arrange=bool(self.arrange), gap_mm=float(self.gap_mm)
        )
        context.scene.easymold_wizard_short_status = res["summary_tr"]
        self.report({'INFO' if res["ok"] else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_wizard_animation(bpy.types.Operator):
    bl_idname = "object.easymold_wizard_animation"
    bl_label = "Kurulum / Ayırma Animasyonu"
    bl_description = "Aktif kalıp parçaları için patlatma ve birleştirme (Kurulum/Ayırma) animasyon kareleri oluştur"
    bl_options = {'REGISTER', 'UNDO'}

    mode: bpy.props.EnumProperty(
        items=[
            ('CYCLE', "Tam Döngü (Ayır & Kur)", ""),
            ('DISASSEMBLY', "Ayırma (Patlat)", ""),
            ('ASSEMBLY', "Kurulum (Birleştir)", ""),
        ],
        default='CYCLE',
    )

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        res = auto_mold_orchestrator.build_automold_animation(context=context, source=source, mode=self.mode)
        context.scene.easymold_wizard_short_status = res["summary_tr"]
        self.report({'INFO' if res["ok"] else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_wizard_generate(bpy.types.Operator):
    bl_idname = "object.easymold_wizard_generate"
    bl_label = "2. Kalıbı Otomatik Üret"
    bl_description = "Analiz sonucuna göre kalıp gövdesi, maça, cıvata, pim ve kanalları otomatik üret (Stage 11B)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None:
            self.report({'WARNING'}, "Lütfen önce bir 3D mesh modeli seçin.")
            return {'CANCELLED'}

        wm = context.window_manager
        vset = getattr(context.scene, "easymold_variant_settings", None)
        sem = advanced_topology_analyzer.analyze_model_semantic(source)
        context.scene.easymold_wizard_analysis = sem.turkish_summary
        if vset is not None:
            vset.semantic_analysis_json = json.dumps(sem.to_dict(), ensure_ascii=False)
            vset.semantic_analysis_summary = sem.turkish_summary

        def _on_progress(step_idx: int, total_steps: int, msg: str) -> None:
            try:
                wm.easymold_progress = float(step_idx) / float(max(total_steps, 1))
                wm.easymold_status = msg
                wm.progress_update(step_idx)
            except Exception:
                pass

        wm.easymold_running = True
        try:
            try:
                wm.progress_begin(0, 5)
            except Exception:
                pass
            res = auto_mold_orchestrator.auto_generate_mold(
                source,
                context=context,
                semantic_report=sem,
                bake_hardware=True,
                progress_callback=_on_progress,
            )
        finally:
            try:
                wm.progress_end()
            except Exception:
                pass
            wm.easymold_running = False
            wm.easymold_progress = 0.0
            wm.easymold_status = ""

        if vset is not None:
            vset.auto_mold_last_report = res.summary_tr

        if res.status == auto_mold_orchestrator.FAIL:
            err_txt = error_reporter.format_error_report(
                "AUTO_MOLD_GENERATION_FAILED",
                res.summary_tr,
                [
                    "Otomatik Düzelt (Auto-Fix) ile modeli onarıp tekrar deneyin.",
                    "Hata raporunu Kopyala veya TXT İndir ile kaydedin.",
                ],
            )
            if vset is not None:
                vset.last_error_report_text = err_txt
                vset.last_error_report_status = res.summary_tr
            self.report({'ERROR'}, res.summary_tr)
            return {'FINISHED'}

        if vset is not None:
            vset.last_error_report_text = ""
        self.report({'INFO'}, res.summary_tr)
        return {'FINISHED'}


class EASYMOLD_OT_wizard_export(bpy.types.Operator):
    bl_idname = "object.easymold_wizard_export"
    bl_label = "3. Dışa Aktar"
    bl_description = "Üretilen kalıp parçalarını STL veya 3MF olarak dışa aktar"
    bl_options = {'REGISTER'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None:
            self.report({'WARNING'}, "Dışa aktarmak için önce kaynak modeli seçin.")
            return {'CANCELLED'}

        # 1. If a legacy non-AutoMold EasyMold result collection exists, delegate to object.easymold_export
        res_c = utils.find_result(source)
        if res_c is not None and not res_c.name.startswith("EM_AutoMold_"):
            return bpy.ops.object.easymold_export()

        # 2. Otherwise resolve the active EasyMold collection (EM_AutoMold_*, EM_v7_*, EM_Regional_*, etc.)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        if coll is None:
            coll = bpy.data.collections.get(f"EM_AutoMold_{source.name}")
        if coll is None:
            self.report({'WARNING'}, "Önce kalıp oluşturun ('Anatomik Akıllı Kalıp' veya '3. Kalıbı Oluştur').")
            return {'CANCELLED'}

        pieces = auto_mold_orchestrator.get_group_pieces(coll)
        if not pieces:
            self.report({'WARNING'}, "Dışa aktarılacak kalıp parçası bulunamadı.")
            return {'CANCELLED'}

        props = context.scene.easymold_props
        # v6.3.0 / v7.0.0 Strict Pre-Export Gate: NEVER export failed/unverified candidates silently!
        qa = mold_qa_validator.run_independent_mold_qa(source, coll, props)
        is_ready = bool(qa.production_ready) and (coll.get("easymold_production_ready", True) is not False)
        force_exp = bool(getattr(props, "force_export", False))
        if (not is_ready) and (not force_exp):
            failed_ids = [c.check_id for c in qa.checks if c.status in (mold_qa_validator.FAIL, mold_qa_validator.INCONCLUSIVE)]
            msg = (
                f"DIŞA AKTARIM ENGELLENDİ (Export Gate): Kalıp bağımsız QA'dan geçemedi "
                f"(Durum={qa.overall_status}, Üretime Hazır=False, Hatalar={failed_ids}). "
                "Önce kalıbı revize edin veya Silikon + Mother Mold akışını kullanın."
            )
            context.scene.easymold_wizard_short_status = msg[:160]
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}

        folder = bpy.path.abspath(props.export_folder) if getattr(props, "export_folder", "") else ""
        if not folder or not os.path.isabs(folder):
            folder = os.path.join(_resolve_report_dir(context.scene), "easymold_export")
        fmt = getattr(props, "export_format", "STL") or "STL"

        try:
            paths, _info = export.export_pieces(pieces, folder, fmt, source.name)
            # v8.0 Phase 2: Round-trip re-import verification of actual exported STL/3MF files on disk!
            rt_rep = mold_qa_validator.verify_exported_files_roundtrip(paths, expected_pieces=pieces)
            rt_path = os.path.join(folder, "export_roundtrip_report.json")
            with open(rt_path, "w", encoding="utf-8") as rf:
                json.dump(rt_rep, rf, indent=2, ensure_ascii=False)
            qa_path = os.path.join(folder, "mold_qa_report.json")
            qa_d = qa.to_dict()
            qa_d["export_roundtrip"] = rt_rep
            with open(qa_path, "w", encoding="utf-8") as qf:
                json.dump(qa_d, qf, indent=2, ensure_ascii=False)
            if not rt_rep.get("ok", False):
                self.report({'WARNING'}, f"UYARI: {rt_rep['summary_tr']}")

            bambu = qa.bambu_a1_estimate or {}
            bolts = [o for o in coll.objects if o.name.startswith("EM_Bolt_")]
            pins = [o for o in coll.objects if o.name.startswith("EM_Pin_") and "_Male" in o.name]
            nuts = [o for o in coll.objects if o.name.startswith("EM_Nut_")]
            vents = [o for o in coll.objects if o.name.startswith("EM_Vent_")]
            seals = [o for o in coll.objects if o.name.startswith("EM_Seal_")]
            marks = [o for o in coll.objects if o.name.startswith("EM_Mark_")]
            guide_lines = [
                f"# EasyMold v2.5.0 — Üretim, Montaj ve Döküm Talimatı ({source.name})",
                "",
                f"- **Bağımsız 14-Nokta QA Durumu:** `{qa.overall_status}` (Üretime Hazır: `{qa.production_ready}`)",
                f"- **Dışa Aktarılan Parçalar ({len(paths)} {fmt}):** " + ", ".join(os.path.basename(p) for p in paths),
                f"- **Donanım Özeti:** {len(bolts)} cıvata (Ø{getattr(props, 'bolt_diameter', 4.0):.1f} mm), "
                f"{len(pins)} çift hizalama pimi (Ø{getattr(props, 'pin_diameter_mm', 5.6):.1f} mm, {getattr(props, 'pin_shape', 'CONICAL')}), "
                f"{len(nuts)} altıgen somun yuvası, {len(vents)} hava kanalı (Ø{getattr(props, 'vent_diameter_mm', 2.4):.1f} mm), "
                f"{len(seals)} sızdırmazlık kanalı, {len(marks)} dış montaj işareti.",
                "",
                "## 1. 3D Baskı Önerileri (Bambu Lab A1 Combo / OrcaSlicer)",
                f"- **Tabla Uygunluğu (256×256×256 mm):** `{'UYGUN' if bambu.get('fits_bed', True) else 'TAŞIYOR'}`",
                f"- **Tahmini Filament ({bambu.get('filament', 'PETG')}):** ~{bambu.get('estimated_filament_g', 0)} g (yaklaşık tahmin)",
                f"- **Tahmini Baskı Süresi:** ~{bambu.get('estimated_print_minutes', 0)} dk (yaklaşık tahmin)",
                "- **Önerilen Dilimleyici Ayarları:** 0.20 mm katman, 3–4 duvar (wall loops), %20–25 Gyroid dolgu, dış işaretler ve 45° V-oluklar desteksiz basılır.",
                "",
                "## 2. Montaj Sırası",
                "1. Parçaların dış yüzündeki harf/sayı kodlarını ve 45° birleşim çizgilerini eşleştirin.",
                "2. Sızdırmazlık kanalı açıksa ince silikon fitil / O-ring yerleştirin veya dış birleşime kalıp ayırıcı uygulayın.",
                "3. Parçaları hizalama pimlerinden oturtup altıgen somun yuvalarına somunları yerleştirin ve cıvataları çapraz sırayla sıkın.",
                "",
                "## 3. Döküm ve Söküm Talimatı",
                f"- **Döküm Profili:** `{getattr(props, 'wizard_cast_preset', 'SILICONE_TIN')}` / `{getattr(props, 'cast_material', 'EPOXY')}` (Geometrik tahmin, Non-CFD).",
                "- Döküm malzemesini üst huniden yavaşça doldurun; tüm hava kanallarından malzeme göründüğünde dökümü durdurun.",
                "- Kürlenme tamamlandıktan sonra önce boydan boya saplama cıvatalarını sökün, ardından dış parçalardan içe doğru nazikçe ayırın.",
            ]
            guide_path = os.path.join(folder, "montaj_ve_dokum_talimati.md")
            with open(guide_path, "w", encoding="utf-8") as gf:
                gf.write("\n".join(guide_lines) + "\n")
            # v2.8.0: Also export visual HTML Assembly Guide & Excel-ready BOM CSV!
            assembly_guide_engine.export_assembly_guide(coll, folder, source=source, props=props)
        except Exception as exc:
            err_txt = error_reporter.format_error_report("WIZARD_EXPORT_FAILED", str(exc))
            vset = getattr(context.scene, "easymold_variant_settings", None)
            if vset is not None:
                vset.last_error_report_text = err_txt
                vset.last_error_report_status = f"Dışa aktarma hatası: {exc}"
            self.report({'ERROR'}, f"Dışa aktarma hatası: {exc}")
            return {'CANCELLED'}

        self.report({'INFO'}, f"Üretim paketi dışa aktarıldı ({fmt}): {len(paths)} dosya + QA & talimat -> {folder}")
        return {'FINISHED'}


class EASYMOLD_OT_generate_adaptive_regional(bpy.types.Operator):
    """v6.3.0 / v7.0.0: Anatomik ve serbest açılı bölgesel adayları bellek/zaman bütçesiyle kıyasla, en iyi QA onaylı kalıbı seç."""
    bl_idname = "object.easymold_generate_adaptive_regional"
    bl_label = "Anatomik / Serbest Açılı Akıllı Kalıp"
    bl_description = "Organik/çoklu kilitli modellerde birden fazla serbest açılı bölgesel adayı bellek korumasıyla kıyaslar ve yalnız bağımsız QA'dan geçeni üretime hazır işaretler"
    bl_options = {'REGISTER', 'UNDO'}

    max_candidates: bpy.props.IntProperty(name="Aday Sayısı", default=3, min=1, max=5)

    def execute(self, context):
        from . import adaptive_region_selector as ars, auto_mold_orchestrator as amo
        props = getattr(context.scene, "easymold_props", None)
        src = amo.resolve_real_source(context)
        if src is None:
            self.report({'ERROR'}, "Önce bir 3D kaynak model seçin.")
            return {'CANCELLED'}

        res = ars.generate_best_regional_candidate(
            src,
            props,
            context=context,
            max_candidates=int(self.max_candidates),
            keep_failed_best=True,
        )
        cands = res.get("candidates", [])
        alts = res.get("alternatives", [])
        context.scene["easymold_adaptive_candidates_json"] = json.dumps(
            {"candidates": cands, "alternatives": alts, "stopped_reason": res.get("stopped_reason", "")},
            ensure_ascii=False,
        )

        best = res.get("result") or {}
        ready = bool(res.get("production_ready", False))
        n_cands = len(cands)
        n_pcs = int(best.get("piece_count", 0) or 0)
        title = str(best.get("title_tr", "Bölgesel Aday"))
        locked_names = list(best.get("locked_piece_names") or [])

        # Populate detailed copyable report immediately!
        best_coll = res.get("collection")
        if best_coll is not None and isinstance(best.get("qa_report"), dict):
            try:
                qa_now = mold_qa_validator.run_independent_mold_qa(src, best_coll, props)
                recs_now = mold_revision_engine.generate_actionable_recommendations(src, qa_now, coll=best_coll)
                context.scene.easymold_qa_detailed_report_text = mold_qa_validator.format_detailed_qa_report_tr(
                    qa_now, coll=best_coll, source=src, recommendations=recs_now
                )
            except Exception:
                pass

        if ready:
            status_txt = f"PASS (Üretime Hazır=True): {title} ({n_pcs} parça, {n_cands} aday kıyaslandı, {res.get('elapsed_s', 0)}s)"
            adv_txt = f"Kazanan doğrudan kalıp bağımsız QA onaylı ({n_pcs} parça). Dışa Aktar ile STL/3MF alabilirsiniz."
            context.scene.easymold_wizard_rec_action = ""
            level = 'INFO'
        else:
            l_tag = ", ".join(locked_names[:3]) + (f" (+{len(locked_names)-3})" if len(locked_names) > 3 else "") if locked_names else "Kilitli parçalar"
            status_txt = f"FAIL (Üretime Hazır=False): {n_pcs} parça üretildi, kilitli={len(locked_names)} ({l_tag})."
            adv_txt = (
                f"Sorunlu parçalar ({l_tag}) için 'Sorunlu Parçayı Otomatik Düzelt' butonuna basın veya Test Et raporunu kopyalayın."
            )
            context.scene.easymold_wizard_rec_action = "AUTOFIX_LOCKED_PARTS"
            level = 'WARNING'

        context.scene.easymold_wizard_short_status = status_txt[:240]
        context.scene.easymold_wizard_short_advice = adv_txt[:200]
        if props is not None and hasattr(props, "wizard_qa_summary"):
            props.wizard_qa_summary = best.get("qa_report", {}).get("summary_tr", status_txt)

        if not res.get("ok") and not cands:
            self.report({'ERROR'}, res.get("stopped_reason") or "Adaptif bölgesel kalıp üretimi başarısız.")
            return {'CANCELLED'}
        self.report({level}, status_txt)
        return {'FINISHED'}


class EASYMOLD_OT_paint_anatomical_regions(bpy.types.Operator):
    """v7.0.0 Native Blender 5.3: Saf mesh topolojisi/geometrisi ile aday bölgeleri tespit edip ColorAttribute üzerine boya (topoloji değişmez)."""
    bl_idname = "object.easymold_paint_anatomical_regions"
    bl_label = "Bölge Haritası (Blender 5.3)"
    bl_description = "Modeli renk/materyalden bağımsız olarak saf topoloji ve geometriye göre aday bölgelere ayırır ve Blender 5.3 ColorAttribute üzerinde görselleştirir"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import anatomical_region_visualizer as arv, auto_mold_orchestrator as amo
        src = amo.resolve_real_source(context)
        if src is None:
            self.report({'ERROR'}, "Önce bir 3D kaynak model seçin.")
            return {'CANCELLED'}
        rep = arv.decompose_geometric_regions(src)
        if not rep.get("ok"):
            self.report({'ERROR'}, rep.get("error", "Bölge analizi başarısız."))
            return {'CANCELLED'}
        paint_res = arv.paint_region_overlay_blender53(src, rep)
        context.scene["easymold_regions_json"] = json.dumps(rep, ensure_ascii=False)
        msg = paint_res.get("summary_tr") or rep.get("note_tr", "")
        context.scene.easymold_wizard_short_status = msg[:160]
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_generate_regional_freeform_mold(bpy.types.Operator):
    """Bölgesel (kanat/kol/bacak/gövde) & serbest açılı asimetrik kesimle 18-nokta QA'dan geçen üretime hazır kalıp üret."""
    bl_idname = "object.easymold_generate_regional_freeform_mold"
    bl_label = "Bölgesel & Serbest Kesimli Kalıp (QA Onaylı)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        # v6.3.0 / v7.0.0: Delegate to adaptive_region_selector so ALL diverse candidates are compared fairly under RAM/time guards!
        return bpy.ops.object.easymold_generate_adaptive_regional(max_candidates=3)


class EASYMOLD_OT_freeform_cut_selected_piece(bpy.types.Operator):
    """Seçili 1 veya birden fazla kalıp parçasını +X/+Y/+Z, taslak ve Simetrik Kesim çizgileriyle kes (diğer parçalara dokunmadan)."""
    bl_idname = "object.easymold_freeform_cut_selected_piece"
    bl_label = "Seçili Parçaları Kesim Çizgileriyle Kes"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import regional_freeform_mold_engine as rfme, mold_qa_validator as mqa, auto_mold_orchestrator as amo
        props = getattr(context.scene, "easymold_props", None)
        auto_rp = bool(getattr(props, "auto_repin_after_cut", True)) if props is not None else True
        res = rfme.cut_selected_pieces_with_cut_lines(
            list(context.selected_objects), context=context, auto_repin=auto_rp, props=props
        )
        if not res.get("ok"):
            self.report({'ERROR'}, res.get("summary_tr", "Kesim başarısız."))
            return {'CANCELLED'}
        # EM-0707: Automatic re-verification after manual user cut edit!
        src = amo.resolve_real_source(context)
        coll = amo.resolve_mold_group(context=context, source=src) if src is not None else None
        extra = ""
        if src is not None and coll is not None and coll.get("easymold_gallery_slot") is None:
            try:
                qa = mqa.run_independent_mold_qa(src, coll, props)
                if props is not None and hasattr(props, "wizard_qa_summary"):
                    props.wizard_qa_summary = qa.summary_tr
                extra = f" | QA={qa.overall_status} (Üretime Hazır={qa.production_ready})"
            except Exception:
                pass
        msg = res["summary_tr"] + extra
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = msg[:160]
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_draft_prototype_test(bpy.types.Operator):
    """Hızlı taslak model ile kalıbı kurup G1-G7 kalite kapılarını, temasları ve A→B söküm grafiğini test et."""
    bl_idname = "object.easymold_draft_prototype_test"
    bl_label = "Taslak Prototip Testi & G1–G7"
    bl_options = {'REGISTER'}

    def execute(self, context):
        from . import draft_prototype_tester as dpt, auto_mold_orchestrator as amo
        props = getattr(context.scene, "easymold_props", None)
        src = amo.resolve_real_source(context)
        if src is None:
            self.report({'ERROR'}, "Önce bir 3D kaynak model seçin.")
            return {'CANCELLED'}
        res = dpt.run_draft_prototype_test(src, props, keep_draft_mold=False, context=context)
        if props is not None and hasattr(props, "wizard_qa_summary"):
            props.wizard_qa_summary = res.get("summary_tr", "")
        level = 'INFO' if res.get("digital_pass") else 'WARNING'
        self.report({level}, res.get("summary_tr", "Taslak test tamamlandı."))
        return {'FINISHED'}


class EASYMOLD_OT_hybrid_compare_workflows(bpy.types.Operator):
    """Aynı model için 3 farklı üretim yöntemini (Sert Bölgesel / Silikon+Mother Mold / Ağır Hizmet) G1-G6 & WP-09 ile karşılaştır."""
    bl_idname = "object.easymold_hybrid_compare_workflows"
    bl_label = "Hibrit 3-Yöntem Karşılaştır"
    bl_options = {'REGISTER'}

    def execute(self, context):
        from . import hybrid_workflow_engine as hwe, auto_mold_orchestrator as amo
        props = getattr(context.scene, "easymold_props", None)
        src = amo.resolve_real_source(context)
        if src is None:
            self.report({'ERROR'}, "Önce bir 3D kaynak model seçin.")
            return {'CANCELLED'}
        cast_mat = str(getattr(props, "wizard_cast_preset", "") or getattr(props, "cast_material", "EPOXY")) if props is not None else "EPOXY"
        res = hwe.compare_hybrid_workflows(src, props, casting_material=cast_mat, context=context)
        if props is not None and hasattr(props, "wizard_qa_summary"):
            props.wizard_qa_summary = res.get("summary_tr", "")
        self.report({'INFO'}, res.get("summary_tr", "Hibrit karşılaştırma tamamlandı."))
        return {'FINISHED'}


class EASYMOLD_OT_plan_parting_candidates(bpy.types.Operator):
    """v7.1.0: Kaynak modeli değiştirmeden topoloji, bölge grafı ve kesit boyun adaylarını (P=(O,N,R)) analiz et."""
    bl_idname = "object.easymold_plan_parting_candidates"
    bl_label = "Kesim Adaylarını Planla (v7.1)"
    bl_description = "Kaynak modeli değiştirmeden topolojik bileşenleri, bölge grafını ve serbest 3D kesim adaylarını (CANDIDATE_ONLY) raporlar"
    bl_options = {'REGISTER'}

    def execute(self, context):
        from . import auto_mold_orchestrator as amo, geometric_parting_planner as gpp
        src = amo.resolve_real_source(context)
        if src is None:
            self.report({'ERROR'}, "Önce bir 3D kaynak model seçin.")
            return {'CANCELLED'}
        plan = gpp.build_geometric_parting_plan(src, context=context)
        if not plan.get("ok"):
            self.report({'ERROR'}, plan.get("error", "Kesim planlaması başarısız."))
            return {'CANCELLED'}
        context.scene["easymold_parting_plan_json"] = json.dumps(
            {
                "primary_candidates": plan.get("primary_candidates", []),
                "local_candidates": plan.get("local_candidates", []),
                "disconnected_components": plan.get("disconnected_components"),
                "region_count": plan.get("region_count"),
                "summary_tr": plan.get("summary_tr", ""),
            },
            ensure_ascii=False,
        )
        msg = plan.get("summary_tr", "Kesim adayları planlandı.")
        context.scene.easymold_wizard_short_status = msg[:160]
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_export_failure_diagnostics(bpy.types.Operator):
    """v7.1.0: Aktif kalıp için her parçanın kilit noktası, denenen yönler ve QA hata kodlarıyla failure_diagnostics.json üret."""
    bl_idname = "object.easymold_export_failure_diagnostics"
    bl_label = "Hata Tanı Raporu (failure_diagnostics.json)"
    bl_description = "Aktif kalıptaki her parça için kilitlenme noktası, denenen çekiş yönleri, cidar kalınlığı ve QA hata kodlarını JSON olarak kaydeder"
    bl_options = {'REGISTER'}

    def execute(self, context):
        from . import auto_mold_orchestrator as amo, failure_diagnostics as fd
        src = amo.resolve_real_source(context)
        coll = amo.resolve_mold_group(context=context, source=src)
        if src is None or coll is None:
            self.report({'WARNING'}, "Tanı raporu için geçerli kaynak model ve aktif kalıp bulunamadı.")
            return {'CANCELLED'}
        out_path = os.path.join(_resolve_report_dir(context.scene), "failure_diagnostics.json")
        rep = fd.export_failure_diagnostics(src, coll, out_path, props=getattr(context.scene, "easymold_props", None))
        if not rep.get("ok"):
            self.report({'ERROR'}, rep.get("error", "Hata tanı raporu oluşturulamadı."))
            return {'CANCELLED'}
        msg = (
            f"Tanı Raporu: {rep['piece_count']} parça, kilitli={rep['locked_piece_count']}, "
            f"boş blok={rep['empty_block_count']} -> {out_path}"
        )
        context.scene.easymold_wizard_short_status = msg[:160]
        self.report({'INFO' if rep['locked_piece_count'] == 0 else 'WARNING'}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_build_silicone_mother_mold(bpy.types.Operator):
    """Seçili model için 2 aşamalı çıkarılabilirlik analiziyle Silikon Kalıp + 2 Parça Mother Mold Dış Kabuğu oluştur."""
    bl_idname = "object.easymold_build_silicone_mother_mold"
    bl_label = "Silikon + Mother Mold Oluştur"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import hybrid_workflow_engine as hwe, auto_mold_orchestrator as amo
        props = getattr(context.scene, "easymold_props", None)
        src = amo.resolve_real_source(context)
        if src is None:
            self.report({'ERROR'}, "Önce bir 3D kaynak model seçin.")
            return {'CANCELLED'}
        res = hwe.build_silicone_master_and_mother_mold(src, props, context=context)
        if props is not None and hasattr(props, "wizard_qa_summary"):
            props.wizard_qa_summary = res.get("summary_tr", "")
        level = 'INFO' if res.get("ok") else 'WARNING'
        self.report({level}, res.get("summary_tr", "Silikon + Mother Mold oluşturuldu."))
        return {'FINISHED'}


class EASYMOLD_OT_paint_feasibility_map(bpy.types.Operator):
    bl_idname = "object.easymold_paint_feasibility_map"
    bl_label = "Görünürlük & Kilit Fizibilite Haritası (v8)"
    bl_description = "Modeli 58 yönden tarayarak Yeşil (2-parça), Turuncu (çok-parça) ve Kırmızı (çıkarılamaz cep) olarak boyar (topoloji değişmez)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None:
            self.report({'WARNING'}, "Lütfen önce bir 3D mesh modeli seçin.")
            return {'CANCELLED'}
        from . import visibility_feasibility_engine as vfe
        rep = vfe.analyze_visibility_and_feasibility(source)
        if not rep.get("ok"):
            self.report({'WARNING'}, rep.get("error", "Fizibilite analizi başarısız."))
            return {'CANCELLED'}
        vfe.paint_feasibility_overlay(source, rep)
        context.scene.easymold_wizard_analysis = rep["summary_tr"]
        context.scene.easymold_wizard_short_status = rep["summary_tr"][:160]
        self.report({'INFO'}, rep["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_focus_locked_part(bpy.types.Operator):
    bl_idname = "object.easymold_focus_locked_part"
    bl_label = "Kilide Odaklan (3B)"
    bl_description = "Kilitli parçaları 3B sahnede kırmızı vurgula, kilit noktasına işaretçi + çekiş oku koy ve en sorunlu parçaya odaklan"
    bl_options = {'REGISTER', 'UNDO'}

    piece_name: bpy.props.StringProperty(name="Parça Adı", default="")

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        if coll is None:
            self.report({'WARNING'}, "Önce bir kalıp oluşturun ve 'Test Et' çalıştırın.")
            return {'CANCELLED'}
        res = mold_qa_validator.focus_locked_part_3d(context, coll, piece_name=self.piece_name)
        context.scene.easymold_wizard_short_status = res["summary_tr"][:160]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_clear_lock_viz(bpy.types.Operator):
    bl_idname = "object.easymold_clear_lock_viz"
    bl_label = "Kilit İşaretlerini Temizle"
    bl_description = "3B sahnedeki kilit işaretçi kürelerini ve çekiş oklarını kaldır"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        n = mold_qa_validator.clear_lock_visualization(coll)
        self.report({'INFO'}, f"{n} adet 3B kilit işaretçisi temizlendi.")
        return {'FINISHED'}


class EASYMOLD_OT_generate_nonplanar_mold(bpy.types.Operator):
    bl_idname = "object.easymold_generate_nonplanar_mold"
    bl_label = "v8 Non-Planar Akıllı Kalıp Oluştur"
    bl_description = "Görünürlük Graph-Cut + C++ süpürme ile eğrisel ayırma yüzeyli doğrudan çok-parçalı kalıp üret"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import native_geometry_bridge as ngb, nonplanar_mold_engine as nme
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None or source.type != "MESH":
            self.report({'ERROR'}, "Önce geçerli bir 3B kaynak model (MESH) seçin.")
            return {'CANCELLED'}
        props = getattr(context.scene, "easymold_props", None)
        ngb.apply_cpu_profile(getattr(props, "cpu_safety_profile", "SAFE_2") if props else "SAFE_2")
        res = nme.build_nonplanar_graphcut_mold(source, props, context=context)
        if not res.get("ok"):
            self.report({'ERROR'}, str(res.get("error", "Non-planar kalıp oluşturulamadı.")))
            return {'CANCELLED'}
        qa_dict = res.get("qa_report") or {}
        qa_obj = mold_qa_validator.run_independent_mold_qa(
            source, bpy.data.collections.get(res["collection_name"]), props
        ) if not qa_dict else None
        status = res.get("verdict_4state") or res.get("overall_status", "WARN")
        msg = (
            f"v8 Non-Planar Kalıp: {res['piece_count']} parça | Durum={status} | "
            f"Kilitli={res['locked_piece_count']} ({res['total_blocked_vol_mm3']:.1f} mm³) | "
            f"Eğrisellik={res['nonplanarity_span_mm']:.1f} mm ({res['elapsed_s']:.1f}s)"
        )
        context.scene.easymold_wizard_short_status = msg[:160]
        if qa_obj is not None:
            context.scene.easymold_qa_report_text = mold_qa_validator.format_detailed_qa_report_tr(qa_obj)
        self.report({'INFO' if res.get("production_ready") else 'WARNING'}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_add_local_silicone_inserts(bpy.types.Operator):
    bl_idname = "object.easymold_add_local_silicone_inserts"
    bl_label = "Kırmızı Ceplere Lokal Silikon İnsert Ekle"
    bl_description = "58 yönden çıkarılamayan kırmızı cepler için yalnızca lokal esnek silikon insert üret ve sert kalıpta yuvasını aç"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import nonplanar_mold_engine as nme
        source = auto_mold_orchestrator.resolve_real_source(context)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        if source is None or coll is None:
            self.report({'WARNING'}, "Önce bir kalıp oluşturun (kaynak model ve kalıp koleksiyonu gerekli).")
            return {'CANCELLED'}
        res = nme.build_local_silicone_inserts_for_red_pockets(source, coll)
        context.scene.easymold_wizard_short_status = res["summary_tr"][:160]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_preview_micro_draft(bpy.types.Operator):
    bl_idname = "object.easymold_preview_micro_draft"
    bl_label = "Mikro-Draft Ön-İzleme (Tahribatsız)"
    bl_description = "Orijinal modeli hiç değiştirmeden küçük kırmızı cepler için ±0.45mm draft-relief ön-izlemesi oluştur"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import nonplanar_mold_engine as nme
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None or source.type != "MESH":
            self.report({'WARNING'}, "Önce geçerli bir 3B kaynak model (MESH) seçin.")
            return {'CANCELLED'}
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        res = nme.build_micro_draft_relief_preview(source, coll=coll)
        context.scene.easymold_wizard_short_status = res["summary_tr"][:160]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_cancel_job(bpy.types.Operator):
    bl_idname = "object.easymold_cancel_job"
    bl_label = "İptal Et"
    bl_description = "Çalışan EasyMold işlemini güvenli biçimde durdurma isteği gönder"

    def execute(self, context):
        context.window_manager.easymold_cancel_requested = True
        context.scene.easymold_wizard_short_status = "İptal isteği gönderildi — aktif adım sonunda güvenli durdurulacak."
        self.report({'WARNING'}, "EasyMold iptal isteği gönderildi.")
        return {'FINISHED'}


class EASYMOLD_OT_export_pour_diagnostics(bpy.types.Operator):
    bl_idname = "object.easymold_export_pour_diagnostics"
    bl_label = "Döküm & Hava Kanalı JSON"
    bl_description = "POUR_ANALYSIS.json, VENT_ANALYSIS.json ve FILLING_RISK_REPORT.json dosyalarını dışa aktar (Non-CFD Geometrik Tahmin)"

    def execute(self, context):
        import os as _os
        import tempfile as _tf
        from . import pouring_engine
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None or source.type != "MESH":
            self.report({'WARNING'}, "Önce geçerli bir 3B kaynak model (MESH) seçin.")
            return {'CANCELLED'}
        props = getattr(context.scene, "easymold_props", None)
        out_dir = bpy.path.abspath(getattr(props, "export_path", "") or "") if props else ""
        if not out_dir or not _os.path.isdir(out_dir):
            out_dir = _os.path.join(_tf.gettempdir(), "easymold_v8_diagnostics")
        res = pouring_engine.export_casting_diagnostics_bundle(source, props, out_dir)
        context.scene.easymold_wizard_short_status = res["summary_tr"][:160]
        self.report({'INFO'}, f"{res['summary_tr']} -> {out_dir}")
        return {'FINISHED'}


class EASYMOLD_OT_generate_v8_guided(bpy.types.Operator):
    bl_idname = "object.easymold_generate_v8_guided"
    bl_label = "3. Kalıbı Oluştur (v8 Akıllı)"
    bl_description = "Seçilen v8 yöntemine (Pareto / Non-Planar / Düzlemsel / Hibrit) ve CPU profiline göre doğrulanmış kalıp üret"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import adaptive_region_selector as ars
        from . import native_geometry_bridge as ngb
        from . import nonplanar_mold_engine as nme
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None or source.type != "MESH":
            self.report({'ERROR'}, "Önce geçerli bir 3B kaynak model (MESH) seçin.")
            return {'CANCELLED'}
        props = getattr(context.scene, "easymold_props", None)
        wm = context.window_manager
        wm.easymold_cancel_requested = False
        ngb.apply_cpu_profile(getattr(props, "cpu_safety_profile", "SAFE_2") if props else "SAFE_2")
        job = ngb.JobControl(max_seconds=420.0, cancel_fn=lambda: bool(getattr(wm, "easymold_cancel_requested", False)))
        method = str(getattr(props, "mold_method_v8", "AUTO_PARETO") if props else "AUTO_PARETO").upper()

        if method == "PLANAR_FAST":
            return bpy.ops.object.easymold_confirm_build_mold()
        elif method == "KIT_SPLIT":
            return bpy.ops.object.easymold_generate_character_kit_molds()
        elif method == "NONPLANAR":
            res = nme.build_nonplanar_graphcut_mold(source, props, context=context, job=job)
        elif method == "HYBRID_INSERT":
            res = nme.build_nonplanar_graphcut_mold(source, props, context=context, job=job)
            if res.get("ok") and res.get("collection_name"):
                coll = bpy.data.collections.get(res["collection_name"])
                if coll is not None:
                    shore_v = int(getattr(props, "silicone_shore_hardness", 20) if props else 20)
                    nme.build_local_silicone_inserts_for_red_pockets(source, coll, shore_hardness=f"{shore_v}A")
        else:
            sel = ars.generate_best_regional_candidate(source, props, context=context, max_candidates=2)
            res = sel.get("result") or {"ok": False, "error": sel.get("warning", "Aday üretilemedi.")}
            try:
                import json as _j
                context.scene["easymold_adaptive_candidates_json"] = _j.dumps({
                    "candidates": sel.get("candidates", []),
                    "alternatives": sel.get("alternatives", []),
                    "rejected_candidates": sel.get("rejected_candidates", []),
                }, ensure_ascii=False)[:16000]
            except Exception:
                pass

        if not res.get("ok"):
            self.report({'ERROR'}, str(res.get("error", "Kalıp oluşturulamadı.")))
            return {'CANCELLED'}

        st = res.get("verdict_4state") or res.get("overall_status", "WARN")
        msg = (
            f"v8 Kalıp ({method}): {res.get('piece_count', 0)} parça | Durum={st} | "
            f"Kilitli={res.get('locked_piece_count', 0)} ({res.get('total_blocked_vol_mm3', 0.0):.1f} mm³) "
            f"({res.get('elapsed_s', 0.0):.1f}s)"
        )
        context.scene.easymold_wizard_short_status = msg[:160]
        self.report({'INFO' if res.get("production_ready") else 'WARNING'}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_generate_30_mold_gallery(bpy.types.Operator):
    bl_idname = "object.easymold_generate_30_mold_gallery"
    bl_label = "30 Farklı Kalıp Oluştur (Tek Sahne)"
    bl_description = "Seçili tek model için donmadan (modal + soğuma molalı) 6x5 çakışmasız ızgarada farklı kalıplar üret; ESC veya İptal ile anında durdurulabilir"
    bl_options = {'REGISTER'}

    count: bpy.props.IntProperty(name="Adet", default=0, min=0, max=30)

    _timer = None
    _session = None
    _cooldown = 0.45

    def _tag_redraw_all(self, context):
        for area in getattr(context.screen, "areas", []) or []:
            try:
                area.tag_redraw()
            except Exception:
                pass

    def _cleanup_modal(self, context, *, cancelled: bool = False):
        wm = context.window_manager
        if self._timer is not None:
            try:
                wm.event_timer_remove(self._timer)
            except Exception:
                pass
            self._timer = None
        res = None
        if self._session is not None:
            res = self._session.finish(cancelled=cancelled)
            self._session = None
        else:
            try:
                wm.easymold_running = False
                wm.easymold_status = ""
            except Exception:
                pass
        if res is not None:
            context.scene.easymold_wizard_short_status = res["summary_tr"][:160]
            self.report({'WARNING' if cancelled or not res.get("zero_overlaps") else 'INFO'}, res["summary_tr"])
        self._tag_redraw_all(context)
        return res

    def invoke(self, context, event):
        from . import mold_gallery_30_engine as mg30
        from . import native_geometry_bridge as ngb
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None or source.type != "MESH":
            self.report({'ERROR'}, "Önce geçerli bir 3B kaynak model (MESH) seçin.")
            return {'CANCELLED'}
        props = getattr(context.scene, "easymold_props", None)
        wm = context.window_manager
        wm.easymold_cancel_requested = False
        n_req = int(self.count) if int(self.count) > 0 else int(getattr(props, "gallery_variant_count", 30) if props else 30)
        self._cooldown = max(0.10, float(getattr(props, "gallery_cooldown_sec", 0.45) if props else 0.45))
        job = ngb.JobControl(max_seconds=3600.0, cancel_fn=lambda: bool(getattr(wm, "easymold_cancel_requested", False)))

        # NON-BLOCKING invoke: arm live status & return RUNNING_MODAL IMMEDIATELY before heavy prepare()!
        self._session = mg30.Gallery30Session(source, props, context=context, count=n_req, job=job)
        try:
            wm.easymold_running = True
            wm.easymold_progress = 0.02
            wm.easymold_status = f"Galeri hazırlanıyor (0/{n_req}) — çalışma modeli kuruluyor [ESC=İptal]"
            context.scene.easymold_wizard_short_status = f"Galeri hazırlanıyor (0/{n_req}) [ESC=İptal]..."
        except Exception:
            pass
        self._tag_redraw_all(context)

        # Short 0.08s first tick so UI paints immediately before prepare(), then switches to cooldown!
        self._timer = wm.event_timer_add(0.08, window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        wm = context.window_manager
        if event.type == 'ESC' or bool(getattr(wm, "easymold_cancel_requested", False)):
            self._cleanup_modal(context, cancelled=True)
            return {'CANCELLED'}

        if event.type == 'TIMER':
            if self._session is None or self._session.is_done or self._session.cancelled:
                self._cleanup_modal(context, cancelled=bool(self._session and self._session.cancelled))
                return {'FINISHED'}

            # Tick #1: Prepare shared watertight C++ solid once (now visibly inside modal with progress bar!)
            if not self._session.prepared:
                prep = self._session.prepare()
                if not prep.get("ok"):
                    self.report({'ERROR'}, str(prep.get("error", "Galeri başlatılamadı.")))
                    self._cleanup_modal(context, cancelled=True)
                    return {'CANCELLED'}
                if prep.get("high_poly_notice_tr"):
                    self.report({'WARNING'}, prep["high_poly_notice_tr"])
                # Switch timer to user's thermal cooldown interval between molds
                if self._timer is not None:
                    try:
                        wm.event_timer_remove(self._timer)
                    except Exception:
                        pass
                self._timer = wm.event_timer_add(self._cooldown, window=context.window)
                self._tag_redraw_all(context)
                return {'PASS_THROUGH'}

            self._session.step_one()
            self._tag_redraw_all(context)
            if self._session.is_done or self._session.cancelled:
                self._cleanup_modal(context, cancelled=bool(self._session.cancelled))
                return {'FINISHED'}
            return {'PASS_THROUGH'}

        return {'PASS_THROUGH'}

    def execute(self, context):
        """Headless / script execution path (with short thermal breathing pause)."""
        from . import mold_gallery_30_engine as mg30
        from . import native_geometry_bridge as ngb
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None or source.type != "MESH":
            self.report({'ERROR'}, "Önce geçerli bir 3B kaynak model (MESH) seçin.")
            return {'CANCELLED'}
        props = getattr(context.scene, "easymold_props", None)
        wm = context.window_manager
        wm.easymold_cancel_requested = False
        n_req = int(self.count) if int(self.count) > 0 else int(getattr(props, "gallery_variant_count", 30) if props else 30)
        cooldown = float(getattr(props, "gallery_cooldown_sec", 0.05) if props else 0.05)
        job = ngb.JobControl(max_seconds=3600.0, cancel_fn=lambda: bool(getattr(wm, "easymold_cancel_requested", False)))
        res = mg30.generate_30_mold_gallery(source, props, context=context, count=n_req, cooldown_sec=min(cooldown, 0.25), job=job)
        if not res.get("ok"):
            self.report({'ERROR'}, str(res.get("error", "30'lu kalıp galerisi oluşturulamadı.")))
            return {'CANCELLED'}
        context.scene.easymold_wizard_short_status = res["summary_tr"][:160]
        self.report({'INFO' if res.get("zero_overlaps") else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_generate_character_kit_molds(bpy.types.Operator):
    bl_idname = "object.easymold_generate_character_kit_molds"
    bl_label = "Geçmeli Karakter Parçala & Kalıpla (Kit)"
    bl_description = (
        "Seçili karakter/figürü anatomik eklemlerden D-Pim geçmeli birleştirilebilir alt-parçalara ayır ve "
        "her bir parça için 0-kilitli, mikro-kırıntısız, 7-Kapı QA doğrulamalı kalıplar üret"
    )
    bl_options = {'REGISTER'}

    max_kit_parts: bpy.props.IntProperty(name="Maks. Ürün Parçası", default=0, min=0, max=14)

    def execute(self, context):
        from . import character_kit_mold_engine as ckme
        from . import native_geometry_bridge as ngb
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None or source.type != "MESH":
            self.report({'ERROR'}, "Önce geçerli bir 3B kaynak model (MESH) seçin.")
            return {'CANCELLED'}
        props = getattr(context.scene, "easymold_props", None)
        wm = context.window_manager
        wm.easymold_cancel_requested = False
        max_kp = int(self.max_kit_parts) if int(self.max_kit_parts) > 0 else int(getattr(props, "kit_max_product_parts", 10) if props else 10)
        max_mp = int(getattr(props, "kit_max_mold_parts_per_sub", 6) if props else 6)
        clr = float(getattr(props, "kit_joint_clearance_mm", 0.25) if props else 0.25)
        job = ngb.JobControl(max_seconds=600.0, cancel_fn=lambda: bool(getattr(wm, "easymold_cancel_requested", False)))

        res = ckme.build_keyed_character_kit_molds(
            source, props, context=context,
            max_kit_parts=max_kp,
            max_mold_parts_per_kit=max_mp,
            clearance_mm=clr,
            job=job,
        )
        if not res.get("ok"):
            self.report({'ERROR'}, str(res.get("error", "Geçmeli karakter kiti oluşturulamadı.")))
            return {'CANCELLED'}
        context.scene.easymold_wizard_short_status = res["summary_tr"][:160]
        self.report({'INFO' if res.get("all_zero_lock") else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_toggle_kit_explode(bpy.types.Operator):
    bl_idname = "object.easymold_toggle_kit_explode"
    bl_label = "Kit Ürününü Patlat / Birleştir"
    bl_description = "Geçmeli karakter kiti ürün parçalarını ayırarak D-Pim geçme kilitlerini incele veya tekrar birleştir"
    bl_options = {'REGISTER', 'UNDO'}

    distance_mm: bpy.props.FloatProperty(name="Mesafe (mm)", default=16.0, min=2.0, max=80.0)

    def execute(self, context):
        kit_parts = [o for o in context.scene.objects if o.type == "MESH" and o.get("easymold_role") == "kit_product_part"]
        if not kit_parts:
            self.report({'WARNING'}, "Sahnede geçmeli karakter kiti ürün parçası bulunamadı.")
            return {'CANCELLED'}
        currently_exploded = any(bool(o.get("easymold_kit_exploded", False)) for o in kit_parts)
        for o in kit_parts:
            dv = o.get("easymold_kit_explode_dir")
            if dv is None or len(dv) != 3:
                continue
            vec = Vector((float(dv[0]), float(dv[1]), float(dv[2]))) * float(self.distance_mm)
            if currently_exploded:
                off = o.get("easymold_kit_applied_shift")
                if off is not None and len(off) == 3:
                    o.location = o.location - Vector((float(off[0]), float(off[1]), float(off[2])))
                o["easymold_kit_exploded"] = False
                o["easymold_kit_applied_shift"] = (0.0, 0.0, 0.0)
            else:
                o.location = o.location + vec
                o["easymold_kit_exploded"] = True
                o["easymold_kit_applied_shift"] = (float(vec.x), float(vec.y), float(vec.z))
        context.view_layer.update()
        self.report({'INFO'}, "Kit ürün parçaları birleştirildi." if currently_exploded else f"Kit ürün parçaları {self.distance_mm:.0f} mm ayrıldı (D-Pim geçmeleri görünür).")
        return {'FINISHED'}


class EASYMOLD_OT_clear_mold_animation(bpy.types.Operator):
    bl_idname = "object.easymold_clear_mold_animation"
    bl_label = "Seçili Kalıp Animasyonunu Temizle"
    bl_description = "Yalnızca seçili kalıp modelindeki patlama/birleşim animasyon karelerini silip kapalı konuma döndür"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        source = auto_mold_orchestrator.resolve_real_source(context)
        res = auto_mold_orchestrator.clear_automold_animation(context=context, source=source)
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res["summary_tr"][:160]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res["summary_tr"])
        return {'FINISHED'}


class EASYMOLD_OT_clear_cut_planes(bpy.types.Operator):
    bl_idname = "object.easymold_clear_cut_planes"
    bl_label = "Kesim Düzlemlerini Temizle"
    bl_description = "Sahnedeki tüm önizleme kesim düzlemlerini temizle"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        n = symmetric_cut_engine.clear_cut_tools()
        msg = f"{n} adet kesim düzlemi temizlendi." if n > 0 else "Temizlenecek kesim düzlemi yok."
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = msg
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_propose_lock_cut_plane(bpy.types.Operator):
    bl_idname = "object.easymold_propose_lock_cut_plane"
    bl_label = "Kilitli Bölgeden Otomatik Kesim Düzlemi Öner"
    bl_description = "Seçili kalıptaki kilitli parçayı C++ ile analiz edip en uygun kesim düzlemini düzenlenebilir olarak yerleştirir"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import regional_freeform_mold_engine as rfme
        res = rfme.propose_lock_unlock_cut_plane_in_scene(context=context)
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:160]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_repin_selected_mold(bpy.types.Operator):
    bl_idname = "object.easymold_repin_selected_mold"
    bl_label = "Seçili Kalıba Hizalama Pimi Ekle / Yenile"
    bl_description = "Seçili kalıptaki tüm pimsiz birleşim yüzeylerine C++ doğrulamalı hizalama pimi ve yuvası işler"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import regional_freeform_mold_engine as rfme
        props = getattr(context.scene, "easymold_props", None)
        source = auto_mold_orchestrator.resolve_real_source(context)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        res = rfme.repin_mold_collection(coll, props=props, source=source, context=context)
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:160]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_add_channel_handle(bpy.types.Operator):
    bl_idname = "object.easymold_add_channel_handle"
    bl_label = "Dolum / Hava Kanalı Tutamacı Ekle"
    bl_description = "Sürüklenebilir (G) ve döndürülebilir (R) 3B Dolum Ağzı (Turuncu) veya Hava Deliği (Mavi) tutamacı ekler"
    bl_options = {'REGISTER', 'UNDO'}

    kind: bpy.props.EnumProperty(
        name="Kanal Türü",
        items=[
            ('POUR', "Dolum Ağzı", "Turuncu hunili dolum kanalı tutamacı"),
            ('VENT', "Hava Deliği", "Mavi hava tahliye kanalı tutamacı"),
        ],
        default='POUR',
    )
    at_cursor: bpy.props.BoolProperty(name="3B İmleçte Oluştur", default=False)

    def execute(self, context):
        from . import channel_handle_engine as che
        props = getattr(context.scene, "easymold_props", None)
        use_cursor = bool(self.at_cursor or (props is not None and bool(getattr(props, "manual_cut_at_cursor", False))))
        res = che.add_channel_handle(kind=self.kind, context=context, at_cursor=use_cursor)
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:160]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_reveal_channels_for_edit(bpy.types.Operator):
    bl_idname = "object.easymold_reveal_channels_for_edit"
    bl_label = "Mevcut Kanalları Düzenle"
    bl_description = "Seçili kalıbın mevcut dolum ve hava deliklerini G/R ile sürüklenebilir 3B tutamaçlar olarak görünür yapar"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import channel_handle_engine as che
        res = che.reveal_existing_channels_as_handles(context=context)
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:160]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_apply_channel_handles(bpy.types.Operator):
    bl_idname = "object.easymold_apply_channel_handles"
    bl_label = "Kanalları Seçili Kalıba İşle"
    bl_description = "Konumlandırdığınız Turuncu dolum ağzı ve Mavi hava deliği tutamaçlarını seçili kalıba C++ manifold3d ile oyar"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import channel_handle_engine as che
        res = che.apply_channel_handles_to_mold(context=context, hide_handles_after=True)
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:160]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_clear_channel_handles(bpy.types.Operator):
    bl_idname = "object.easymold_clear_channel_handles"
    bl_label = "Kanal Tutamaçlarını Temizle"
    bl_description = "Sahnedeki düzenlenebilir dolum ve hava deliği tutamaçlarını temizler (işlenmiş kalıp deliklerine dokunmaz)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import channel_handle_engine as che
        n_rm = che.clear_channel_handles(context=context)
        msg = f"{n_rm} kanal tutamacı temizlendi."
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = msg
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_merge_micro_pieces(bpy.types.Operator):
    bl_idname = "object.easymold_merge_micro_pieces"
    bl_label = "Mikro Parçaları Büyük Komşularla Birleştir"
    bl_description = "Seçili kalıptaki (veya tüm 30'lu galerideki) kırılgan mikro parçacıkları en büyük komşu parçalarla C++ manifold3d ile su sızdırmaz birleştirir"
    bl_options = {'REGISTER', 'UNDO'}

    all_gallery: bpy.props.BoolProperty(name="Tüm 30'lu Galeri", default=False)

    def execute(self, context):
        from . import micro_piece_merger as mpm
        props = getattr(context.scene, "easymold_props", None)
        vol_pct = float(getattr(props, "micro_merge_vol_pct", 3.5) if props else 3.5)
        source = auto_mold_orchestrator.resolve_real_source(context)
        if self.all_gallery:
            res = mpm.merge_micro_pieces_in_gallery(
                source=source, context=context, props=props,
                volume_pct_threshold=vol_pct, check_demold=True, repin_after=False,
            )
        else:
            coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
            res = mpm.merge_micro_pieces_in_mold(
                coll, source=source, context=context, props=props,
                volume_pct_threshold=vol_pct, check_demold=True, repin_after=True,
            )
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:200]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_v9_run_analysis(bpy.types.Operator):
    bl_idname = "object.easymold_v9_run_analysis"
    bl_label = "14-Aşamalı Birleşik Analiz (v9)"
    bl_description = "Seçili kaynak modeli 14 aşamada (topoloji, görünürlük, undercut, strateji, döküm, yazıcı) analiz eder"
    bl_options = {'REGISTER'}

    def execute(self, context):
        from . import v9_analysis_pipeline as vap
        props = getattr(context.scene, "easymold_props", None)
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None:
            self.report({'WARNING'}, "Önce bir 3B mesh modeli seçin.")
            return {'CANCELLED'}
        rep = vap.run_unified_analysis(source, props, context=context)
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = rep.summary_tr[:200]
        if hasattr(context.scene, "easymold_qa_detailed_report_text"):
            context.scene.easymold_qa_detailed_report_text = rep.to_text_tr()
        self.report({'INFO' if rep.overall_status != 'FAIL' else 'WARNING'}, rep.summary_tr)
        return {'FINISHED'}


class EASYMOLD_OT_v9_auto_pipeline(bpy.types.Operator):
    bl_idname = "object.easymold_v9_auto_pipeline"
    bl_label = "Tek Tıkla Tam Otomatik Kalıp Üret (SssKolay)"
    bl_description = "Sırayla ve bellek kontrollü: 14-Aşamalı Analiz → Kesim & Parçalama → Mikro Parçaları Birleştir → 7-Kapı QA Test → İzole Otomatik Düzeltme & Yeniden Test"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import native_geometry_bridge as ngb, v9_auto_pipeline as v9p
        props = getattr(context.scene, "easymold_props", None)
        wm = context.window_manager
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None:
            self.report({'WARNING'}, "Önce sahneden bir 3B model seçin.")
            return {'CANCELLED'}

        wm.easymold_cancel_requested = False
        wm.easymold_running = True
        wm.easymold_progress = 0.0
        wm.easymold_status = "SssKolay v9 başlıyor..."

        def _on_prog(frac: float, msg: str) -> None:
            try:
                wm.easymold_progress = frac
                wm.easymold_status = msg
            except Exception:
                pass

        max_rnds = int(getattr(props, "v9_max_repair_rounds", 3) if props else 3)
        job = ngb.JobControl(
            max_seconds=150.0,
            cancel_fn=lambda: bool(getattr(wm, "easymold_cancel_requested", False)),
        )
        try:
            res = v9p.run_v9_full_auto_pipeline(
                source, props, context=context,
                max_repair_rounds=max_rnds,
                auto_merge_micros=True,
                progress_cb=_on_prog,
                job=job,
            )
        finally:
            wm.easymold_running = False
            wm.easymold_progress = 0.0
            wm.easymold_status = ""

        level = 'INFO' if res.get("verdict") in ("PASS", "PASS_WITH_WARNINGS") else 'WARNING'
        self.report({level}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_v95_kit_production(bpy.types.Operator):
    bl_idname = "object.easymold_v95_kit_production"
    bl_label = "v9.5 Kit-Split & Siluet Kalıp Üret (16-Kapı)"
    bl_description = "İşlem A (Sıfır-Regresyon & Mikro-Adasız Ürün Bölme) → İşlem B (Siluet Eğrisel / Çoklu-Ofset Kalıp, 16-Kapı Doğrulama & Sahneye Aktarım)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import v941_kit_production_engine as v95k
        props = getattr(context.scene, "easymold_props", None)
        wm = context.window_manager
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None:
            self.report({'WARNING'}, "Önce sahneden bir 3B model seçin.")
            return {'CANCELLED'}

        wm.easymold_cancel_requested = False
        wm.easymold_running = True
        wm.easymold_progress = 0.15
        wm.easymold_status = "EasyMold v9.5 Kit-Split & Siluet Kalıp çalışıyor..."
        try:
            preset = str(getattr(props, "v94_printer_preset", "FDM_04") if props else "FDM_04")
            max_rep = int(getattr(props, "v94_max_repair_iterations", 2) if props else 2)
            en_sil = bool(getattr(props, "v95_enable_silhouette_parting", True) if props else True)
            allow_rep = bool(getattr(props, "v95_allow_user_approved_repair", False) if props else False)
            res = v95k.run_v941_kit_production_pipeline(
                source,
                props=props,
                printer_profile=preset,
                cast_material="EPOXY",
                max_product_parts=4,
                max_mold_pieces_per_subpart=4,
                max_repair_iterations=max_rep,
                enable_silhouette_parting=en_sil,
                allow_user_approved_repair=allow_rep,
                materialize_in_scene=True,
                context=context,
            )
        finally:
            wm.easymold_running = False
            wm.easymold_progress = 0.0
            wm.easymold_status = ""

        ks = res.get("kit_summary") or {}
        if res.get("blocked_by_source_gate"):
            msg = (
                f"P0 Kaynak Engeli ({ks.get('kit_readiness', 'BLOCKED')}): Kritik topoloji hasarı. "
                "Güvenli onarım kopyasıyla devam etmek için 'Onaylı Güvenli Onarım (P0)' kutusunu işaretleyin."
            )
            context.scene["easymold_v95_kit_json"] = json.dumps({"summary": msg, "kit_summary": ks}, ensure_ascii=False)
            self.report({'WARNING'}, msg)
            return {'FINISHED'}

        msg = (
            f"v9.5 Kit Kalıp: {ks.get('product_part_count', 0)} ürün -> {ks.get('total_mold_components', 0)} kalıp "
            f"(Serbest: {ks.get('total_collision_free_components', 0)}/{ks.get('total_mold_components', 0)}, "
            f"Kilit ↓%{ks.get('product_lock_reduction_pct', 0):.1f}, Kapı: {ks.get('kit_checks_passed', 0)}/16, "
            f"Durum: {ks.get('kit_readiness', '')})"
        )
        context.scene["easymold_v95_kit_json"] = json.dumps({"summary": msg, "kit_summary": ks}, ensure_ascii=False)
        level = 'INFO' if ks.get("kit_production_ready") else 'WARNING'
        self.report({level}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_v9_diagnose_failures(bpy.types.Operator):
    bl_idname = "object.easymold_v9_diagnose_failures"
    bl_label = "Hata Taksonomisi Teşhisi (v9)"
    bl_description = "Seçili kalıbı 6 hata kategorisinde (GEOMETRY/PARTITION/DEMOLDING/ASSEMBLY/MOLD/PRINT) inceler ve onarım sırası çıkarır"
    bl_options = {'REGISTER'}

    def execute(self, context):
        from . import mold_qa_validator as mqa, v9_failure_taxonomy as vft
        props = getattr(context.scene, "easymold_props", None)
        source = auto_mold_orchestrator.resolve_real_source(context)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        if coll is None:
            self.report({'WARNING'}, "Önce bir kalıp modeli seçin.")
            return {'CANCELLED'}
        qa = mqa.run_independent_mold_qa(source, coll, props) if source is not None else None
        diag = vft.diagnose_mold_failures(source, coll, qa, props)
        try:
            context.scene["easymold_v9_diagnosis_json"] = json.dumps(diag.to_dict(), ensure_ascii=False)[:32000]
        except Exception:
            pass
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = diag.summary_tr[:200]
        self.report({'INFO' if diag.hard_fail_count == 0 else 'WARNING'}, diag.summary_tr)
        return {'FINISHED'}


class EASYMOLD_OT_v9_export_dataset(bpy.types.Operator):
    bl_idname = "object.easymold_v9_export_dataset"
    bl_label = "Altın Veri Setine Kaydet (v9)"
    bl_description = "Aktif kaynak model + kalıp parçaları + çekme yönleri + QA raporunu bağımsız EasyMold v9 veri setine kaydeder"
    bl_options = {'REGISTER'}

    def execute(self, context):
        from . import v9_dataset_manager as vdm
        props = getattr(context.scene, "easymold_props", None)
        source = auto_mold_orchestrator.resolve_real_source(context)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        if source is None or coll is None:
            self.report({'WARNING'}, "Veri seti kaydı için kaynak model ve kalıp gerekir.")
            return {'CANCELLED'}
        raw_dir = str(getattr(props, "v9_dataset_dir", "") or "").strip()
        ds_dir = bpy.path.abspath(raw_dir) if raw_dir else os.path.join(_resolve_report_dir(context.scene), "easymold_v9_dataset")
        qa_j = None
        an_j = None
        try:
            if context.scene.get("easymold_v9_pipeline_json"):
                pj = json.loads(context.scene["easymold_v9_pipeline_json"])
                qa_j = pj.get("final_diagnosis")
                an_j = pj.get("analysis")
        except Exception:
            pass
        res = vdm.export_current_mold_to_dataset(
            ds_dir, source, coll, props=props, qa_report=qa_j, analysis_report=an_j,
        )
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:200]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_v9_log_physical_defect(bpy.types.Operator):
    bl_idname = "object.easymold_v9_log_physical_defect"
    bl_label = "Fiziksel Döküm Hatasını Kaydet & Öneri Al"
    bl_description = "Gerçek döküm testinde oluşan hatayı JSON veri setine kaydeder ve deterministik mühendislik düzeltme önerisi verir"
    bl_options = {'REGISTER'}

    def execute(self, context):
        from . import v9_dataset_manager as vdm
        props = getattr(context.scene, "easymold_props", None)
        source = auto_mold_orchestrator.resolve_real_source(context)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        raw_dir = str(getattr(props, "v9_dataset_dir", "") or "").strip()
        ds_dir = bpy.path.abspath(raw_dir) if raw_dir else os.path.join(_resolve_report_dir(context.scene), "easymold_v9_dataset")
        cur_loc = list(context.scene.cursor.location) if hasattr(context.scene, "cursor") else [0.0, 0.0, 0.0]
        res = vdm.log_physical_casting_feedback(
            ds_dir,
            mold_name=coll.name if coll else (source.name if source else "Unknown"),
            mold_version=f"v{int(coll.get('easymold_version', 1))}" if coll else "v1",
            failure_type=str(getattr(props, "v9_physical_defect_type", "air_bubble") if props else "air_bubble"),
            location_3d=cur_loc,
            notes_tr=str(getattr(props, "v9_physical_defect_note", "") if props else ""),
        )
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:200]
        self.report({'INFO'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_v9_evaluate_score(bpy.types.Operator):
    bl_idname = "object.easymold_v9_evaluate_score"
    bl_label = "Çok Amaçlı Skor Hesapla"
    bl_description = "Seçili kalıp için Score = w1·C + w2·N + w3·R + w4·T + w5·D malzeme-uyarlamalı anti-puzzle skorunu hesaplar"
    bl_options = {'REGISTER'}

    def execute(self, context):
        from . import v9_mold_optimizer as vmo
        props = getattr(context.scene, "easymold_props", None)
        source = auto_mold_orchestrator.resolve_real_source(context)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        if coll is None:
            self.report({'WARNING'}, "Önce skorlanacak bir kalıp seçin.")
            return {'CANCELLED'}
        br = vmo.evaluate_mold_score(coll, props=props)
        try:
            context.scene["easymold_v9_score_json"] = json.dumps(br.to_dict(), ensure_ascii=False)
        except Exception:
            pass
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = br.summary_tr[:200]
        self.report({'INFO' if br.is_demoldable else 'WARNING'}, br.summary_tr)
        return {'FINISHED'}


class EASYMOLD_OT_v9_analyze_locked_parts(bpy.types.Operator):
    bl_idname = "object.easymold_v9_analyze_locked_parts"
    bl_label = "Kilitli Parçaları Bul (v9.0.2)"
    bl_description = "Seçili kalıpta hangi parçaların kilitli olduğunu C++ ile tespit edip her biri için en iyi çapraz/eğik kesim açısını hesaplar"
    bl_options = {'REGISTER'}

    def execute(self, context):
        from . import native_geometry_bridge as ngb, v9_locked_part_solver as vlps
        props = getattr(context.scene, "easymold_props", None)
        ngb.apply_cpu_profile(getattr(props, "cpu_safety_profile", "SAFE_2") if props else "SAFE_2")
        source = auto_mold_orchestrator.resolve_real_source(context)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        if source is None or coll is None:
            self.report({'WARNING'}, "Önce kilit analizi yapılacak bir kalıp seçin.")
            return {'CANCELLED'}
        res = vlps.analyze_locked_parts(coll, source, context=context, props=props, compute_best_cuts=True)
        try:
            context.scene["easymold_v9_locked_json"] = json.dumps({
                "collection": res.get("collection", ""),
                "piece_count": res.get("piece_count", 0),
                "locked_count": res.get("locked_count", 0),
                "solvable_count": res.get("solvable_count", 0),
                "total_blocked_vol_mm3": res.get("total_blocked_vol_mm3", 0.0),
                "summary_tr": res.get("summary_tr", ""),
                "top_locked": [
                    {
                        "piece": x["piece_name"],
                        "blocked": x["blocked_vol_mm3"],
                        "cut_label": (x.get("recommended_cut") or {}).get("label", "—"),
                        "reduction_pct": (x.get("recommended_cut") or {}).get("reduction_pct", 0.0),
                    }
                    for x in (res.get("locked_parts") or [])[:6]
                ],
            }, ensure_ascii=False)
        except Exception:
            pass
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:200]
        self.report({'INFO' if res.get("locked_count", 1) == 0 else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_v9_preview_diagonal_cuts(bpy.types.Operator):
    bl_idname = "object.easymold_v9_preview_diagonal_cuts"
    bl_label = "Çapraz Kesim Önizle"
    bl_description = "Kilitli parçaların tam kilit merkezinde optimal çapraz/eğik (45°/PCA) tel kafes kesim düzlemlerini sahnede gösterir"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import native_geometry_bridge as ngb, v9_locked_part_solver as vlps
        props = getattr(context.scene, "easymold_props", None)
        ngb.apply_cpu_profile(getattr(props, "cpu_safety_profile", "SAFE_2") if props else "SAFE_2")
        source = auto_mold_orchestrator.resolve_real_source(context)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        if source is None or coll is None:
            self.report({'WARNING'}, "Önce çapraz kesim önizlenecek bir kalıp seçin.")
            return {'CANCELLED'}
        res = vlps.preview_locked_part_diagonal_cuts(coll, source, context=context, props=props)
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:200]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_v9_auto_diagonal_unlock(bpy.types.Operator):
    bl_idname = "object.easymold_v9_auto_diagonal_unlock"
    bl_label = "Otomatik Çapraz Kes & Düzelt"
    bl_description = "Yalnızca kilitli parçaları optimal çapraz/eğik açıyla C++ ile keser, yeni derzleri pimler ve iyileşmezse geri alır"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import native_geometry_bridge as ngb, v9_locked_part_solver as vlps
        props = getattr(context.scene, "easymold_props", None)
        ngb.apply_cpu_profile(getattr(props, "cpu_safety_profile", "SAFE_2") if props else "SAFE_2")
        source = auto_mold_orchestrator.resolve_real_source(context)
        coll = auto_mold_orchestrator.resolve_mold_group(context=context, source=source)
        if source is None or coll is None:
            self.report({'WARNING'}, "Önce kilitleri açılacak bir kalıp seçin.")
            return {'CANCELLED'}
        max_r = int(getattr(props, "v9_diag_max_rounds", 2) if props else 2)
        res = vlps.auto_unlock_locked_parts_diagonal(
            coll, source, context=context, props=props, max_rounds=max_r, repin_after=True,
        )
        try:
            context.scene["easymold_v9_locked_json"] = json.dumps({
                "collection": res.get("collection", ""),
                "piece_count": res.get("pieces_after", 0),
                "locked_count": res.get("locked_after", 0),
                "solvable_count": 0,
                "total_blocked_vol_mm3": res.get("blocked_vol_after_mm3", 0.0),
                "summary_tr": res.get("summary_tr", ""),
                "top_locked": [],
            }, ensure_ascii=False)
        except Exception:
            pass
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:200]
        self.report({'INFO' if not res.get("rolled_back") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_v9_add_split_cut(bpy.types.Operator):
    bl_idname = "object.easymold_v9_add_split_cut"
    bl_label = "+ Bağlantılı Kesim Ekle"
    bl_description = "Kaynak model üzerine G/R ile düzenlenebilir düz, 45° eğik veya eğrisel yay (CatPin/kv1) kesim düzlemi ekler"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import v9_smart_connector_splitter as vscs
        props = getattr(context.scene, "easymold_props", None)
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None or source.type != "MESH":
            self.report({'WARNING'}, "Önce geçerli bir 3B kaynak model (MESH) seçin.")
            return {'CANCELLED'}
        res = vscs.add_editable_split_cut(
            source,
            context=context,
            mode=str(getattr(props, "v9_split_cut_mode", "PLANE") if props else "PLANE"),
            axis=str(getattr(props, "v9_split_cut_axis", "X") if props else "X"),
            angle_deg=float(getattr(props, "v9_split_cut_angle_deg", 0.0) if props else 0.0),
            connector_type=str(getattr(props, "v9_connector_type", "FLOATING_DOWEL") if props else "FLOATING_DOWEL"),
            clearance_mm=float(getattr(props, "v9_connector_clearance_mm", 0.25) if props else 0.25),
            kerf_mm=float(getattr(props, "v9_cut_kerf_mm", 0.0) if props else 0.0),
            at_cursor=bool(getattr(props, "manual_cut_at_cursor", False) if props else False),
        )
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:200]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_v9_clear_split_cuts(bpy.types.Operator):
    bl_idname = "object.easymold_v9_clear_split_cuts"
    bl_label = "Kesimleri Temizle"
    bl_description = "Sahnede eklenen tüm düzenlenebilir v9 ürün bölme kesim düzlemlerini temizler"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import v9_smart_connector_splitter as vscs
        n = vscs.clear_editable_split_cuts()
        msg = f"{n} adet v9 ürün bölme kesimi temizlendi."
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = msg
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class EASYMOLD_OT_v9_execute_connector_split(bpy.types.Operator):
    bl_idname = "object.easymold_v9_execute_connector_split"
    bl_label = "Bağlantılı Parçala (CatPin / Bambu)"
    bl_description = "Modeli bozmadan kopyasını seçili pim/tıkaç/kırlangıç bağlantılarıyla parçalar ve isteğe bağlı her parça için birleşik alt-kalıp üretir"
    bl_options = {'REGISTER', 'UNDO'}

    build_unified_molds: bpy.props.BoolProperty(
        name="Birleşik Alt-Kalıpları da Üret",
        default=False,
    )

    def execute(self, context):
        from . import native_geometry_bridge as ngb, v9_smart_connector_splitter as vscs
        props = getattr(context.scene, "easymold_props", None)
        ngb.apply_cpu_profile(getattr(props, "cpu_safety_profile", "SAFE_2") if props else "SAFE_2")
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None or source.type != "MESH":
            self.report({'WARNING'}, "Önce geçerli bir 3B kaynak model (MESH) seçin.")
            return {'CANCELLED'}
        res = vscs.execute_smart_connector_split(
            source,
            context=context,
            props=props,
            build_unified_molds=bool(self.build_unified_molds),
        )
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:200]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_v9_analyze_collars(bpy.types.Operator):
    bl_idname = "object.easymold_v9_analyze_collars"
    bl_label = "Halka & Gerçek Parça Analizi (v9.1)"
    bl_description = "Sıfır-atlamalı sürekli Z-Buffer ile kanat kökü/kol çevreleyen kapalı halkaları (genus>=1) ve gerçek gereken sert parça sayısını hesaplar"
    bl_options = {'REGISTER'}

    def execute(self, context):
        from . import native_geometry_bridge as ngb, v9_deep_demold_cutter as vddc
        props = getattr(context.scene, "easymold_props", None)
        ngb.apply_cpu_profile(getattr(props, "cpu_safety_profile", "SAFE_2") if props else "SAFE_2")
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None or source.type != "MESH":
            self.report({'WARNING'}, "Önce geçerli bir 3B kaynak model (MESH) seçin.")
            return {'CANCELLED'}
        res = vddc.analyze_collars_and_true_part_count(source, props=props, context=context)
        try:
            context.scene["easymold_v9_collar_json"] = json.dumps(res, ensure_ascii=False)
        except Exception:
            pass
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:200]
        self.report({'INFO' if res.get("ok") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_v9_deep_collar_mold(bpy.types.Operator):
    bl_idname = "object.easymold_v9_deep_collar_mold"
    bl_label = "Derin Halka-Kırıcı Kalıp Üret (v9.1)"
    bl_description = "Kanat kökü ve kolları saran tüm halkaları (genus>=1) sıfır-atlamalı sürekli tarama ile boydan boya açıp Maks. Parça hedefine kadar böler"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import native_geometry_bridge as ngb, v9_deep_demold_cutter as vddc
        props = getattr(context.scene, "easymold_props", None)
        ngb.apply_cpu_profile(getattr(props, "cpu_safety_profile", "SAFE_2") if props else "SAFE_2")
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None or source.type != "MESH":
            self.report({'WARNING'}, "Önce geçerli bir 3B kaynak model (MESH) seçin.")
            return {'CANCELLED'}
        res = vddc.build_deep_collar_free_mold(source, props=props, context=context)
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:200]
        self.report({'INFO' if res.get("production_ready") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


class EASYMOLD_OT_v9_build_zonal_even_rigid(bpy.types.Operator):
    bl_idname = "object.easymold_v9_build_zonal_even_rigid"
    bl_label = "Tek-Malzeme Bölgesel 2n Sert Kalıp (v9.2)"
    bl_description = "Ürünü bölmeden kalıbı 4 anatomik bölgeye (Kanatlar+Üst Gövde+Alt Pençe) ayırıp her bölgeyi 2 veya katları (2,4,6,8) tam sert parçalara böler"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import native_geometry_bridge as ngb, v9_zonal_even_mold_engine as vzem
        props = getattr(context.scene, "easymold_props", None)
        ngb.apply_cpu_profile(getattr(props, "cpu_safety_profile", "SAFE_2") if props else "SAFE_2")
        source = auto_mold_orchestrator.resolve_real_source(context)
        if source is None or source.type != "MESH":
            self.report({'WARNING'}, "Önce geçerli bir 3B kaynak model (MESH) seçin.")
            return {'CANCELLED'}
        per_z = int(getattr(props, "v9_zone_max_even_parts", "6") if props else "6")
        res = vzem.build_zonal_even_single_material_rigid_mold(
            source, props=props, context=context, max_even_per_zone=per_z,
        )
        if hasattr(context.scene, "easymold_wizard_short_status"):
            context.scene.easymold_wizard_short_status = res.get("summary_tr", "")[:200]
        self.report({'INFO' if res.get("production_ready") else 'WARNING'}, res.get("summary_tr", ""))
        return {'FINISHED'}


classes = (
    EASYMOLD_OT_add_preset,
    EASYMOLD_OT_generate,
    EASYMOLD_OT_edit_layout,
    EASYMOLD_OT_add_marker,
    EASYMOLD_OT_select_element,
    EASYMOLD_OT_transform_element,
    EASYMOLD_OT_delete_element,
    EASYMOLD_OT_clear_cache,
    EASYMOLD_OT_remove_layout,
    EASYMOLD_OT_check_usability,
    EASYMOLD_OT_auto_optimize,
    EASYMOLD_OT_demold_sim,
    EASYMOLD_OT_compare_designs,
    EASYMOLD_OT_apply_plan,
    EASYMOLD_OT_comparative_preview,
    EASYMOLD_OT_isolate_piece,
    EASYMOLD_OT_verify_fastening,
    EASYMOLD_OT_optimize_bolts,
    EASYMOLD_OT_simulate_animation,
    EASYMOLD_OT_anim_control,
    EASYMOLD_OT_reset_material_defaults,
    EASYMOLD_OT_analyze_casting,
    EASYMOLD_OT_analyze_wall_thickness,
    EASYMOLD_OT_smart_mold,
    EASYMOLD_OT_analyze_sealing,
    EASYMOLD_OT_analyze_clamp_distribution,
    EASYMOLD_OT_analyze_bending,
    EASYMOLD_OT_analyze_channel_collision,
    EASYMOLD_OT_run_mechanical_safety_suite,
    EASYMOLD_OT_run_export_gate,
    EASYMOLD_OT_export_with_gate,
    EASYMOLD_OT_generate_manufacturing_bundle,
    EASYMOLD_OT_generate_report,
    EASYMOLD_OT_save_snapshot,
    EASYMOLD_OT_diff_revisions,
    EASYMOLD_OT_capture_screenshots,
    EASYMOLD_OT_export_report_pdf,
    EASYMOLD_OT_run_full_pipeline,
    EASYMOLD_OT_cancel_variant_pipeline,
    EASYMOLD_OT_simulate_winner,
    EASYMOLD_OT_apply_winner,
    EASYMOLD_OT_system_verification,
    EASYMOLD_OT_create_backup,
    EASYMOLD_OT_restore_backup,
    EASYMOLD_OT_apply_revision_parameters,
    EASYMOLD_OT_verify_release,
    EASYMOLD_OT_build_package,
    EASYMOLD_OT_semantic_analyze,
    EASYMOLD_OT_auto_generate_mold,
    EASYMOLD_OT_delete_added_holes,
    EASYMOLD_OT_copy_error_report,
    EASYMOLD_OT_download_error_txt,
    EASYMOLD_OT_auto_fix_error,
    EASYMOLD_OT_toggle_simple_mode,
    EASYMOLD_OT_wizard_analyze,
    EASYMOLD_OT_draft_heatmap,
    EASYMOLD_OT_wizard_explode_toggle,
    EASYMOLD_OT_create_fit_test_plate,
    EASYMOLD_OT_generate_benchmark_molds,
    EASYMOLD_OT_create_draft,
    EASYMOLD_OT_confirm_build_mold,
    EASYMOLD_OT_add_symmetric_cut,
    EASYMOLD_OT_apply_symmetric_cuts,
    EASYMOLD_OT_simulate_top3_candidates,
    EASYMOLD_OT_auto_revise_mold,
    EASYMOLD_OT_auto_repair_mold,
    EASYMOLD_OT_usability_test,
    EASYMOLD_OT_copy_qa_report,
    EASYMOLD_OT_save_qa_report_txt,
    EASYMOLD_OT_autofix_locked_parts,
    EASYMOLD_OT_focus_locked_part,
    EASYMOLD_OT_clear_lock_viz,
    EASYMOLD_OT_paint_feasibility_map,
    EASYMOLD_OT_generate_nonplanar_mold,
    EASYMOLD_OT_add_local_silicone_inserts,
    EASYMOLD_OT_preview_micro_draft,
    EASYMOLD_OT_cancel_job,
    EASYMOLD_OT_export_pour_diagnostics,
    EASYMOLD_OT_generate_v8_guided,
    EASYMOLD_OT_generate_30_mold_gallery,
    EASYMOLD_OT_generate_character_kit_molds,
    EASYMOLD_OT_toggle_kit_explode,
    EASYMOLD_OT_clear_mold_animation,
    EASYMOLD_OT_clear_cut_planes,
    EASYMOLD_OT_propose_lock_cut_plane,
    EASYMOLD_OT_repin_selected_mold,
    EASYMOLD_OT_add_channel_handle,
    EASYMOLD_OT_reveal_channels_for_edit,
    EASYMOLD_OT_apply_channel_handles,
    EASYMOLD_OT_clear_channel_handles,
    EASYMOLD_OT_merge_micro_pieces,
    EASYMOLD_OT_v9_run_analysis,
    EASYMOLD_OT_v9_auto_pipeline,
    EASYMOLD_OT_v95_kit_production,
    EASYMOLD_OT_v9_diagnose_failures,
    EASYMOLD_OT_v9_export_dataset,
    EASYMOLD_OT_v9_log_physical_defect,
    EASYMOLD_OT_v9_evaluate_score,
    EASYMOLD_OT_v9_analyze_locked_parts,
    EASYMOLD_OT_v9_preview_diagonal_cuts,
    EASYMOLD_OT_v9_auto_diagonal_unlock,
    EASYMOLD_OT_v9_add_split_cut,
    EASYMOLD_OT_v9_clear_split_cuts,
    EASYMOLD_OT_v9_execute_connector_split,
    EASYMOLD_OT_v9_analyze_collars,
    EASYMOLD_OT_v9_deep_collar_mold,
    EASYMOLD_OT_v9_build_zonal_even_rigid,
    EASYMOLD_OT_apply_recommendation,
    EASYMOLD_OT_restore_mold_version,
    EASYMOLD_OT_draft_add_axis_cut,
    EASYMOLD_OT_set_view_mode,
    EASYMOLD_OT_export_assembly_guide,
    EASYMOLD_OT_optimize_min_demoldable,
    EASYMOLD_OT_generate_adaptive_regional,
    EASYMOLD_OT_paint_anatomical_regions,
    EASYMOLD_OT_plan_parting_candidates,
    EASYMOLD_OT_export_failure_diagnostics,
    EASYMOLD_OT_generate_regional_freeform_mold,
    EASYMOLD_OT_freeform_cut_selected_piece,
    EASYMOLD_OT_draft_prototype_test,
    EASYMOLD_OT_hybrid_compare_workflows,
    EASYMOLD_OT_build_silicone_mother_mold,
    EASYMOLD_OT_merge_selected_pieces,
    EASYMOLD_OT_wizard_print_layout,
    EASYMOLD_OT_wizard_animation,
    EASYMOLD_OT_wizard_generate,
    EASYMOLD_OT_wizard_export,
    EASYMOLD_OT_add_cut_plane,
    EASYMOLD_OT_slice_piece,
    EASYMOLD_OT_arrange_inspect,
    EASYMOLD_OT_export,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.app.handlers.depsgraph_update_post.append(snap_moved_markers)


def unregister():
    if snap_moved_markers in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(snap_moved_markers)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
