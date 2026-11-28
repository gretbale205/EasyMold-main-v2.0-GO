# Changelog — EasyMold

## [3.0.0] — Major Stabilization & Production Release (Anti-Fragmentation, Crash-Proof Benchmark, Apply Recommendation, X-Ray/Mesh, Visual Assembly Guide)
- **Full `v2.6.0`–`v2.8.0` Milestone Consolidation:** Verified across all 14 automated Blender 5.3.0 test suites including real add-on installation smoke test (`easymold_v3.0.0.zip`).
- **Anti-Fragmentation & Storage Hygiene (`v2.6.0`):** Automatic sliver piece merging (`consolidate_sliver_pieces()`), smart pin seam budget (`>= 10 mm`), and 2-snapshot `EM_Version_*` pruning (fixes 147-piece puzzle fragmentation and 584 MB `.blend` bloat).
- **Crash-Proof 25-Model Subprocess Benchmark & Clickable Recommendation Application (`v2.7.0`):** Each benchmark runs in an isolated background Blender process with per-model timeout watchdog and streaming JSON results; Easy Mode Advice Box now applies recommendations (`Öneriyi Uygula` / `Geri Al`) directly with automatic V-backup & QA re-check.
- **X-Ray / Mesh Inspection Modes & Automated Visual HTML Assembly Guide (`v2.8.0`):** One-click `Normal`, `X-Ray`, `Mesh`, `Tel`, `X-Ray+Mesh` viewport modes + automatic mating adjacency graph (`A1 ↔ A2`), `montaj_kilavuzu.html`, `parca_listesi_bom.csv`, and `assembly_graph.json` on button click and Export.

## [2.8.0] — X-Ray / Wireframe / Mesh View Controller & Automatic Visual HTML Assembly Guide
- **Viewport Inspection Modes (`view_mode_controller.py`, `operators.py`, `ui.py`):** Added one-click `Normal`, `X-Ray`, `Mesh` (solid + wireframe), `Tel` (wireframe), and `X-Ray+Mesh` modes with automatic restoration of the user's original Blender viewport shading settings.
- **Automatic HTML Assembly Guide & BOM CSV (`assembly_guide_engine.py`):** Builds real mating adjacency graphs (`A1 ↔ A2`), bottom-up assembly sequences, reverse disassembly orders, Excel-ready `parca_listesi_bom.csv`, and visual Turkish `montaj_kilavuzu.html` (both on 1-click button and automatically on Export).

## [2.7.0] — Crash-Proof Subprocess 25-Benchmark & Clickable Apply Recommendation UI
- **Isolated Subprocess Benchmark Runner (`mold_benchmark_suite.py`):** Each benchmark model now runs in its own background Blender child process with per-model timeout watchdog and streaming JSON output — zero user scene wiping and zero RAM blow-up across 25 tests.
- **Clickable Apply Recommendation (`mold_revision_engine.py`, `operators.py`, `ui.py`):** Added `apply_recommendation()` + `EASYMOLD_OT_apply_recommendation` directly inside Easy Mode's Advice Box (`Öneriyi Uygula` + `Geri Al`) with automatic V-backup and post-QA re-verification.

## [2.6.0] — Anti-Fragmentation (Sliver Merging), Version Snapshot Pruning & Smart Pin Budget
- **Sliver Merging (`symmetric_cut_engine.py`):** Added `consolidate_sliver_pieces()` to merge tiny puzzle fragments (`< merge_sliver_pct%` volume or `< 7 mm` thick) into their largest touching neighbor via watertight `MANIFOLD`/`EXACT` UNION (`t1.blend`/`t3.blend` puzzle fix).
- **Version Snapshot Pruning (`mold_revision_engine.py`):** Automatically keeps only the latest 2 `EM_Version_*` snapshots per mold UUID, eliminating the 584 MB `.blend` file bloat seen in `t3.blend`.
- **Smart Pin Budget (`mold_revision_engine.py`):** Raised minimum seam area for pins (`>= 10×10 mm`, 2 pins for `>= 22 mm`) to eliminate excessive 350+ pin spam.

## [2.5.0] — Roadmap Stages 6 & 7: Complete Production Bundle, Turkish Assembly/Casting Guide & Final QA
- **Easy Mode Production Export Bundle (`operators.py`):** `EASYMOLD_OT_wizard_export` now exports all printable mold pieces (including 9-piece & custom grid pieces) together with `mold_qa_report.json` (14-point independent QA + Bambu Lab A1 Combo estimate) and `montaj_ve_dokum_talimati.md` (Turkish assembly order, hardware BOM, OrcaSlicer/Bambu A1 print settings, and Epoxy/Plaster casting & demolding guide).

## [2.4.0] — Roadmap Stages 4 & 5: Hex Nut Pockets & Material-Aware Epoxy/Plaster Pouring
- **Hex Nut / Bolt-Head Counterbore Pockets (`mold_hardware_controller.py`, `properties.py`, `ui.py`):** Added `use_nut_pockets` toggle in Easy & Advanced modes, carving watertight 6-sided DIN-934 hex pockets (`EM_Nut_*`) at outer through-bolt exits.
- **Material-Aware Pouring & Venting (`auto_mold_orchestrator.py`):** Enforced wider anti-clog sprue (`>= 4.5 mm` radius) & vent (`>= 1.5 mm` radius) geometry for Plaster/Gypsum and multi-peak bubble-escape priority for Epoxy Resin (clearly labeled as non-CFD geometric estimates).

## [2.3.0] — Roadmap Stage 3: Cavity-Carved Independent Cores & Strict Critical-FAIL Winner Selection
- **Real Cavity-Carved Cores (`auto_mold_orchestrator.py`):** Detached secondary islands now receive watertight Boolean-carved core blocks (`easymold_core_carved=True`) matching the actual product geometry instead of solid bounding boxes.
- **Strict Critical-FAIL Disqualification (`mold_benchmark_suite.py`):** `build_top_3_candidates()` re-ranks simulated candidates by real QA `production_ready` & fewest critical FAILs before lightweight score so a critical-FAIL design can never beat a passing design.

## [2.2.0] — Roadmap Stage 2: Independent Real Geometric Verification & Hardened QA
- **Real Raycast Pour & Vent Mouth Verification (`mold_qa_validator.py`):** Replaced AABB-only channel checks with true downward raycasting onto baked mold meshes — catches closed pour/vent mouths honestly as `FAIL`.
- **Real 3D Fastener & Cavity Clearance Audit (`mold_qa_validator.py`):** Integrated `mold_hardware_controller.audit_hardware_collisions` and full-shaft BVH cavity checks into independent QA (`pin_matching`, `bolts_functional`).
- **Real Local Wall Thickness & Deep Overlap Verification:** Upgraded wall thickness to sample real 3D source vertices against outer mold walls and added deep-penetration piece overlap detection.

## [2.1.0] — Multi-Cut Stabilization, Spatial Hardware Controller, Sealing & Exterior Marks (Stages 11–22)
- **Stage 22 (`v2.1.0`):** Removed mid-plane `max_pieces=64` cutoff that left multi-Y/Z draft cuts partially uncut (`test kalıp model.blend` / `m2.blend`), scaled explode & disassembly animation travel proportionally to mold diagonal so the inner 3D model is clearly visible, and added standardized `easymold_obj_role` tagging (`SOURCE`, `MASTER_PREVIEW`, `MOLD_PART`, `CORE`, `FASTENING_HARDWARE`, `ALIGNMENT_HARDWARE`, `POUR_CHANNEL`, `VENT_CHANNEL`).
- **Stage 21 (`965665c`):** Added user-adjustable bolt/pin/vent diameters in Easy & Advanced modes, full-shaft BVH cavity clearance guard (`test7.blend` 0/10 hits), baked 45° sealing grooves (`EM_Seal_*`), and support-free exterior alignment V-lines & alphanumeric piece codes (`EM_Mark_*`).
- **Stage 20 (`dc5430d`):** Added `mold_hardware_controller.py` (Cyclic Disjoint Datum-Lane algorithm + 3D segment-to-segment collision controller: 0 Bolt↔Bolt & 0 Pin↔Bolt collisions) and Easy Mode horizontal print-bed layout (`Yatay Diz (Baskı)` / `Montaja Dön`).
- **Stages 11–19:** Semantic topology analyzer, one-click Easy Mode Wizard, `CUSTOM_XYZ` draft grid, editable post-creation cut planes, non-overlapping Boolean baking (100% open pour mouth & 6 multi-peak air vents), 4 selectable pin shapes, and hidden-object true-transform baking.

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
