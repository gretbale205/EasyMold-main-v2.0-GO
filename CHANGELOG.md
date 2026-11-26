# Changelog — EasyMold

## [2.0.0] — System Verification, Multi-Variant Optimization & Release Readiness (Stages 2–10)
- **Stage 10 (`c6debba`, `782dcb7`, `1cb2231`, `2012695`, +10E/10F):** Deterministic model hint analyzer, 3-strategy variant generator, isolated sandbox runner with 7-field cache & stage-boundary timeout, 8-criteria weighted scoring engine, isolated winner simulator, 6-geometry × 12-cell verification matrix, checksum-protected backup & atomic parameter rollback (`apply_revision_parameters`), TR/EN docs, and Blender 5.3 extension release packaging.
- **Stage 9 (`8fbe91d`, `3dcc1b8`, `a7c26b4`, `e85f822`, `b31535c`):** Read-only project revision history (`easymold_history/`), single-file TR/EN HTML engineering report, headless-safe viewport & display-only cross-section renderers, honest PDF fallback (`wkhtmltopdf` / browser manual).
- **Stage 8 (`69342e4`, `816496b`, `62bc5e6`, `7d08a07`):** STL mesh integrity engine, 3D printer profile printability engine, BVH functional feature validation, blocking pre-export production gate (`EASYMOLD_OT_export_with_gate`), `mold_manifest.json` & printable summary.
- **Stage 7 (`eccb72b`, `2a55433`, `234d101`, `077efc3`, `41e3877`, `a3e5546`):** Geometric sealing & mating surface engine, Gaussian bolt clamping pressure distribution, analytical beam bending safety engine, BVH channel collision, heuristic leak risk engine.
- **Stage 6 (`0558516`):** Dual material profiles (Mold + Cast, `ESTIMATED_DEFAULT`), pouring & multi-directional venting engines, 3D wall thickness map, Smart Mold pipeline.
- **Stage 5 (`c6e3bd3`, `1811ad3`):** Physics-verified assembly & disassembly animation engine + audit fixes (DEFECT-1/2/3).
- **Stage 4 (`ce730c8`):** Smart fastening engine (independent clamping bolts & poka-yoke alignment pins, topological clamping graph, CalculiX FEA payload).
- **Stage 3 (`4cb0ab1`):** Geometry-driven parting line, cutting, multi-part mold builder, and design comparator.
- **Stage 2 (`434783f`):** Rigid-body demolding & BVH collision safety engine + viewport error overlay.

## [1.0.1] — Pre-Stage-2 Baseline (`18e01e8`)
- TR/EN localization (`i18n.py`), custom split offsets, sealing groove / tongue-and-groove, pry slots, staggered bolts, diagonal slice tool, layer inspector.

## [1.0.0] — Initial EasyMold Release
- Direct, Silicone Box, Shell, and 2-Part mold generation with STL/3MF export for Blender.
