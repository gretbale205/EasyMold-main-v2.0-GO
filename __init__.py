# SPDX-FileCopyrightText: 2026 Eddy Moncada Garcia
# SPDX-License-Identifier: GPL-3.0-or-later

# Metadata lives in blender_manifest.toml (Blender extension format).
__version__ = "9.5.0"
bl_info = {
    "name": "EasyMold",
    "author": "Eddy Moncada Garcia",
    "version": (9, 5, 0),
    "blender": (5, 3, 0),
    "location": "View3D > Sidebar > EasyMold",
    "description": "16-gate verified Silhouette Non-Planar & zero-regression Kit-Split mold engine with swept demolding & STL round-trip",
    "category": "Mesh",
}

if "bpy" in locals():
    import importlib
    importlib.reload(i18n)
    importlib.reload(memory_manager)
    importlib.reload(native_geometry_bridge)
    importlib.reload(native_mesh_accelerator)
    importlib.reload(mesh_proxy_engine)
    importlib.reload(visibility_feasibility_engine)
    importlib.reload(nonplanar_mold_engine)
    importlib.reload(mold_gallery_30_engine)
    importlib.reload(character_kit_mold_engine)
    try:
        importlib.reload(channel_handle_engine)
    except NameError:
        from . import channel_handle_engine
    for _v9_mod in (
        "micro_piece_merger", "v93_data_contracts", "v94_validation_contracts",
        "v93_source_validator", "v93_collar_localizer", "v93_anatomical_segmenter",
        "v93_anatomical_cutter", "v93_kit_and_demold_engine",
        "v94_oblique_cut_and_mold_engine", "v94_swept_demold_simulator",
        "v94_local_repair_engine", "v94_manufacturing_pipeline",
        "v941_kit_production_engine",
        "v9_analysis_pipeline", "v9_failure_taxonomy",
        "v9_auto_pipeline", "v9_dataset_manager",
        "v9_mold_optimizer", "v9_locked_part_solver", "v9_smart_connector_splitter",
        "v9_deep_demold_cutter", "v9_zonal_even_mold_engine",
    ):
        try:
            importlib.reload(locals()[_v9_mod])
        except KeyError:
            importlib.import_module(f".{_v9_mod}", __name__)
    importlib.reload(exact_swept_oracle)
    importlib.reload(topology_anatomy_analyzer)
    importlib.reload(robust_predicates)
    importlib.reload(spatial_index)
    importlib.reload(mold_merge_engine)
    importlib.reload(regional_freeform_mold_engine)
    importlib.reload(adaptive_region_selector)
    importlib.reload(anatomical_region_visualizer)
    importlib.reload(anatomy_cut_planner)
    importlib.reload(geometric_parting_planner)
    importlib.reload(failure_diagnostics)
    importlib.reload(quality_gate_engine)
    importlib.reload(draft_prototype_tester)
    importlib.reload(hybrid_workflow_engine)
    importlib.reload(analysis)
    importlib.reload(collision_engine)
    importlib.reload(demolding_engine)
    importlib.reload(parting_line_engine)
    importlib.reload(cutting_engine)
    importlib.reload(multi_part_engine)
    importlib.reload(cut_optimizer)
    importlib.reload(clamping_analysis)
    importlib.reload(fastening_engine)
    importlib.reload(animation_engine)
    importlib.reload(material_profiles)
    importlib.reload(pouring_engine)
    importlib.reload(vent_engine)
    importlib.reload(wall_thickness_engine)
    importlib.reload(sealing_engine)
    importlib.reload(mechanical_safety_engine)
    importlib.reload(channel_collision)
    importlib.reload(leak_engine)
    importlib.reload(stl_validation_engine)
    importlib.reload(printability_engine)
    importlib.reload(feature_validation)
    importlib.reload(export_gate)
    importlib.reload(manufacturing_bundle)
    importlib.reload(project_history_engine)
    importlib.reload(report_data_collector)
    importlib.reload(report_html_renderer)
    importlib.reload(screenshot_capture)
    importlib.reload(cross_section_renderer)
    importlib.reload(report_pdf_exporter)
    importlib.reload(model_analyzer)
    importlib.reload(variant_generator)
    importlib.reload(variant_runner)
    importlib.reload(scoring_engine)
    importlib.reload(best_design_simulator)
    importlib.reload(variant_report)
    importlib.reload(system_verification)
    importlib.reload(backup_manager)
    importlib.reload(docs_generator)
    importlib.reload(release_manager)
    importlib.reload(advanced_topology_analyzer)
    importlib.reload(auto_mold_orchestrator)
    importlib.reload(hole_manager)
    importlib.reload(error_reporter)
    importlib.reload(mold_boolean_engine)
    importlib.reload(draft_heatmap_engine)
    importlib.reload(printer_profiles)
    importlib.reload(mold_qa_validator)
    importlib.reload(mold_benchmark_suite)
    importlib.reload(symmetric_cut_engine)
    importlib.reload(wireframe_draft_engine)
    importlib.reload(mold_revision_engine)
    importlib.reload(mold_hardware_controller)
    importlib.reload(view_mode_controller)
    importlib.reload(assembly_guide_engine)
    importlib.reload(geometric_accessibility_engine)
    importlib.reload(export)
    importlib.reload(utils)
    importlib.reload(properties)
    importlib.reload(preview)
    importlib.reload(operators)
    importlib.reload(ui)
else:
    import os
    import bpy
    from . import (i18n, memory_manager, native_geometry_bridge, native_mesh_accelerator, mesh_proxy_engine, visibility_feasibility_engine, nonplanar_mold_engine, mold_gallery_30_engine, character_kit_mold_engine, channel_handle_engine, micro_piece_merger, v93_data_contracts, v94_validation_contracts, v93_source_validator, v93_collar_localizer, v93_anatomical_segmenter, v93_anatomical_cutter, v93_kit_and_demold_engine, v94_oblique_cut_and_mold_engine, v94_swept_demold_simulator, v94_local_repair_engine, v94_manufacturing_pipeline, v941_kit_production_engine, v9_analysis_pipeline, v9_failure_taxonomy, v9_auto_pipeline, v9_dataset_manager, v9_mold_optimizer, v9_locked_part_solver, v9_smart_connector_splitter, v9_deep_demold_cutter, v9_zonal_even_mold_engine, exact_swept_oracle, topology_anatomy_analyzer, robust_predicates, spatial_index, mold_merge_engine, regional_freeform_mold_engine, adaptive_region_selector, anatomical_region_visualizer, anatomy_cut_planner, geometric_parting_planner, failure_diagnostics, quality_gate_engine, draft_prototype_tester, hybrid_workflow_engine, analysis, collision_engine, demolding_engine,
                   parting_line_engine, cutting_engine, multi_part_engine, cut_optimizer,
                   clamping_analysis, fastening_engine, animation_engine,
                   material_profiles, pouring_engine, vent_engine, wall_thickness_engine,
                   sealing_engine, mechanical_safety_engine, channel_collision, leak_engine,
                   stl_validation_engine, printability_engine, feature_validation,
                   export_gate, manufacturing_bundle,
                   project_history_engine, report_data_collector, report_html_renderer,
                   screenshot_capture, cross_section_renderer, report_pdf_exporter,
                   model_analyzer, variant_generator, variant_runner, scoring_engine,
                   best_design_simulator, variant_report,
                   system_verification, backup_manager, docs_generator, release_manager,
                   advanced_topology_analyzer, auto_mold_orchestrator, hole_manager, error_reporter,
                   mold_boolean_engine, draft_heatmap_engine, printer_profiles, mold_qa_validator,
                   mold_benchmark_suite, symmetric_cut_engine, wireframe_draft_engine, mold_revision_engine,
                   mold_hardware_controller, view_mode_controller, assembly_guide_engine,
                   geometric_accessibility_engine,
                   export, utils, properties, preview, operators, ui)

# The built-in presets ship in presets/easymold/ (Blender's preset system finds them with the user's own).
ADDON_DIR = os.path.dirname(os.path.abspath(__file__))


def register():
    try:
        native_geometry_bridge.apply_cpu_profile("SAFE_2")
    except Exception:
        pass
    bpy.utils.register_preset_path(ADDON_DIR)
    memory_manager.register_depsgraph_invalidation_handler()
    i18n.register()
    properties.register()
    preview.register()
    operators.register()
    ui.register()


def unregister():
    ui.unregister()
    operators.unregister()
    preview.unregister()
    properties.unregister()
    i18n.unregister()
    memory_manager.unregister_depsgraph_invalidation_handler()
    bpy.utils.unregister_preset_path(ADDON_DIR)


if __name__ == "__main__":
    register()
