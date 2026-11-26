"""Stage 7D API Backward-Compatibility & Non-Operator Context Regression Tests.

Verifies:
1. fastening_engine existing classes (BoltSpec, KeySpec, FasteningReport) work with legacy signatures.
2. clamping_analysis existing ClampingReport, MATERIAL_DEFAULTS, analyze_clamping, build_fea_payload
   retain all legacy fields and behavior.
3. material_profiles existing MOLD_MATERIALS / CAST_MATERIALS legacy keys & check_material_compatibility work.
4. run_mechanical_safety_suite() executes cleanly WITHOUT any Blender operator context (no self.report).
5. Full add-on register/unregister roundtrip works cleanly with all Stage 7 classes.
"""
import importlib
import os
import sys
from types import SimpleNamespace

import bpy
from mathutils import Vector

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(REPO_ROOT)
PKG_NAME = os.path.basename(REPO_ROOT)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

easymold = importlib.import_module(PKG_NAME)
fe = importlib.import_module(f"{PKG_NAME}.fastening_engine")
ca = importlib.import_module(f"{PKG_NAME}.clamping_analysis")
mp = importlib.import_module(f"{PKG_NAME}.material_profiles")
mse = importlib.import_module(f"{PKG_NAME}.mechanical_safety_engine")
utils = importlib.import_module(f"{PKG_NAME}.utils")


def run_tests():
    failures = []

    def check(name, cond, expected, actual):
        tag = "PASS" if cond else "FAIL"
        print(f"[{tag}] {name} | expected={expected} | actual={actual}")
        if not cond:
            failures.append(f"{name}: expected {expected}, got {actual}")

    # 1. fastening_engine legacy class signatures
    bolt = fe.BoltSpec(
        bolt_id="B1", axis="Z", origin=Vector((5, 5, 15)),
        start=Vector((5, 5, 0)), end=Vector((5, 5, 30)),
        diameter=4.0, hole_diameter=4.4, head_diameter=7.0,
        washer_diameter=8.0, countersink_depth=3.0, threaded=False, blind=False,
        clamped_pieces=["PartA", "PartB"],
    )
    key = fe.KeySpec(
        key_id="K1", axis="Z", location=Vector((10, 10, 15)),
        diameter=6.0, length=8.0, tolerance=0.2, shape="ROUND", asymmetric=True,
    )
    frep = fe.FasteningReport(source_name="Cube", overall_status="PASS", bolts=[bolt], keys=[key])
    check(
        "API1_fastening_legacy_classes",
        bolt.to_dict()["bolt_id"] == "B1" and key.to_dict()["key_id"] == "K1" and frep.to_dict()["overall_status"] == "PASS",
        "legacy BoltSpec/KeySpec/FasteningReport intact",
        f"bolt={bolt.bolt_id}, key={key.key_id}, rep={frep.overall_status}",
    )

    # 2. clamping_analysis legacy API & fields
    dummy_props = SimpleNamespace(
        mold_material="PLA", casting_pressure_bar=0.2, bolt_preload_n=150.0,
        bolt_diameter=4.0, bolt_clearance=0.2, bolt_washer_diameter=8.0,
        margin=10.0, sealing_type="GROOVE",
    )
    crep = ca.analyze_clamping([bolt], Vector((0, 0, 0)), Vector((40, 40, 30)), Vector((10, 10, 5)), Vector((30, 30, 25)), dummy_props)
    cdict = crep.to_dict()
    legacy_keys = {"status", "method_tag", "material", "pressure_bar", "separating_force_n", "total_clamping_force_n", "safety_factor", "sealing_status"}
    fea = ca.build_fea_payload("Cube", ["PartA", "PartB"], [bolt], crep)
    check(
        "API2_clamping_legacy_fields",
        legacy_keys.issubset(cdict.keys()) and fea["solver_target"] == "CalculiX_ccx",
        "all legacy ClampingReport + FEA payload keys present",
        f"missing={legacy_keys - set(cdict.keys())}",
    )

    # 3. material_profiles legacy keys & compatibility check
    pla = mp.MOLD_MATERIALS["PLA"]
    wax = mp.CAST_MATERIALS["WAX"]
    compat = mp.check_material_compatibility(pla, wax)
    check(
        "API3_material_profiles_legacy",
        pla.heat_resistance_c == 55.0 and wax.pour_temp_c == 72.0 and compat["status"] == "FAIL",
        "legacy attrs + thermal check intact",
        f"hdt={pla.heat_resistance_c}, pour={wax.pour_temp_c}, compat={compat['status']}",
    )

    # 4. run_mechanical_safety_suite() without operator context (no self.report)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    m_a = bpy.data.objects.new("Standalone_A", utils.box_mesh("SA", Vector((0, 0, 0)), Vector((30, 30, 15))))
    m_b = bpy.data.objects.new("Standalone_B", utils.box_mesh("SB", Vector((0, 0, 15)), Vector((30, 30, 30))))
    bpy.context.scene.collection.objects.link(m_a)
    bpy.context.scene.collection.objects.link(m_b)
    bpy.context.view_layer.update()

    suite = mse.run_mechanical_safety_suite(parts=[m_a, m_b], bolts=[bolt], channels=[], mold_profile="ABS", casting_profile="EPOXY")
    check(
        "API4_suite_without_operator_context",
        suite is not None and suite.overall_status in ("PASS", "WARNING", "FAIL"),
        "runs cleanly outside operator context",
        f"status={suite.overall_status}",
    )

    # 5. Add-on register/unregister roundtrip
    easymold.register()
    has_mech_settings = hasattr(bpy.context.scene, "easymold_mech_settings")
    has_suite_op = hasattr(bpy.ops.object, "easymold_run_mechanical_safety_suite")
    easymold.unregister()
    easymold.register()
    check(
        "API5_register_unregister_roundtrip",
        has_mech_settings and has_suite_op,
        "EasyMoldMechanicalSettings & Stage 7 operators registered cleanly",
        f"mech_settings={has_mech_settings}, suite_op={has_suite_op}",
    )

    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    else:
        print("FAILURES: none")


if __name__ == "__main__":
    run_tests()
