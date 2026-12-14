# EasyMold v9.4.0 — Engineering ChangeLog

## `[9.4.0]` — Engineering & Production Reliability Edition (`v9.4-dev`)

### Stage A — Forensic Baseline Audit (`b31af94`)
- Tagged immutable v9.3.0 baseline (`v9.3.0` @ `db29577`) and branched `v9.4-dev`.
- Cross-validated local v9.3.0 16-page PDF/HTML against `MASTER_14_MODELS_ANALYSIS_v9.3.0.json`: confirmed **57 discrepancies** (`20` CRITICAL, `21` HIGH, `16` MEDIUM), documented exact file+line root causes, and published Phase 13 Dependency & License Compatibility Matrix.

### Stage B — Core Correctness & Single-Source Data Contracts (`5041f4c`)
- Added [v94_validation_contracts.py](file:///E:/EasyMold-main/v94_validation_contracts.py) with 5-state explicit check statuses (`PASS/FAIL/NOT_RUN/INCONCLUSIVE/NOT_APPLICABLE`), 8-state `production_readiness`, 16-check `ValidationMatrixV94`, `ContourLoopRecord`, `LockedVolumeMetrics`, `PhaseTimingBreakdown`, and `compute_engineering_score()`.
- Upgraded [v93_source_validator.py](file:///E:/EasyMold-main/v93_source_validator.py): added NaN/Inf check, non-manifold vertices, zero-area faces, Euler characteristic, aspect ratio, stratified `SAMPLED_BVH` SI check for meshes `>35K` tris (never reporting unchecked as `0`), reliable signed-volume guard, and severe compound-defect `REQUIRES_USER_DECISION` policy.
- Fixed [v93_collar_localizer.py](file:///E:/EasyMold-main/v93_collar_localizer.py): eliminated pre-genus `simplify(0.28)` distortion and separated `cpp_peak_step_overlap_mm3` from `zbuf_continuous_swept_lock_mm3`.
- Fixed [v93_anatomical_segmenter.py](file:///E:/EasyMold-main/v93_anatomical_segmenter.py): preserved ALL independent closed contour loops (e.g., all 7 KARTAAAL neck loops) without flattening or artificial jump edges.
- Fixed [v93_anatomical_cutter.py](file:///E:/EasyMold-main/v93_anatomical_cutter.py) & [v9_analysis_pipeline.py](file:///E:/EasyMold-main/v9_analysis_pipeline.py): retired collar-OR `physically_useful` false positive and removed hardcoded constant `92` score.
- Hardened [material_profiles.py](file:///E:/EasyMold-main/material_profiles.py) against `props=None`.

### Stage C — Oblique Cuts & Real Multipart Mold Construction (`47b9064`)
- Added [v94_oblique_cut_and_mold_engine.py](file:///E:/EasyMold-main/v94_oblique_cut_and_mold_engine.py): `ToleranceModelV94` (FDM 0.4/0.2, SLA, SLS × Epoxy/Plaster/PU/Silicone), arbitrary-angle oblique plane contour extractor, `CutHistoryStack`, real watertight C++ manifold molds, mating-land validated alignment pins/sockets, gravity-oriented sprue/vents (`HEURISTIC_NON_CFD`), and true exterior-shell wall-thickness BVH audit.

### Stage D — Conservative Swept Demolding & Extraction DAG (`7670bab`)
- Added [v94_swept_demold_simulator.py](file:///E:/EasyMold-main/v94_swept_demold_simulator.py): adaptive temporal subdivision C++ volumetric collision + conservative Z-buffer bound, straight/2-stage/tilt path search, Kahn topological sort extraction DAG with circular-dependency detection, seated static assembly check, and per-component extraction/assembly guide. Distinguished intentional pouring-sprue holes (`pre_channel_genus`) from product-wrapping collars.

### Stage E — Localized Auto-Repair & Regression-Safe Rollback (`fe54cb7`)
- Added [v94_local_repair_engine.py](file:///E:/EasyMold-main/v94_local_repair_engine.py): repairs ONLY failing components at collision centroids using pure-normal (`±n`) & angled splits while verifying untouched passing components by Python object identity (`id(manif)`), with automatic rollback on regression.

### Stage F — Slicer-Safe STL Round-Trip & 16-Gate Orchestrator (`fb523d3`)
- Added [v94_manufacturing_pipeline.py](file:///E:/EasyMold-main/v94_manufacturing_pipeline.py): IEEE-754 binary STL writer with 0.5 µm sliver cleanup + 4 µm pinch-vertex separation, independent exact-float32 disk re-importer & topology/volume/bbox parity gate, and complete 16-gate orchestrator.
- Updated [__init__.py](file:///E:/EasyMold-main/__init__.py), [blender_manifest.toml](file:///E:/EasyMold-main/blender_manifest.toml), [properties.py](file:///E:/EasyMold-main/properties.py), and [ui.py](file:///E:/EasyMold-main/ui.py) to `v9.4.0`.

### Stage G — 20-Case Synthetic Suite, 14-Model Master Benchmark & Single-Source Reports (`37cf975`+)
- Verified **`20 / 20` PASS** on [run_v94_synthetic_20suite.py](file:///E:/EasyMold-main/tests/run_v94_synthetic_20suite.py) (`79.8 s`), including `16/16 PRODUCTION_READY` on clean geometries and 100% rejection accuracy on negative/cyclic/open/self-intersecting fixtures.
- Executed crash-safe checkpointed [run_v94_master_14models.py](file:///E:/EasyMold-main/tests/run_v94_master_14models.py) across ALL 14 benchmark STLs: **`13/14`** real watertight multi-part molds generated, **`43/43` (100%)** exported binary STLs passed independent round-trip QA, **`14/14`** source SHA-256 bit-identical, **`#13 Amazonin`** safely gated at `REQUIRES_USER_DECISION`.
- Built single-source verbatim HTML & JSON reports via [build_v94_reports.py](file:///E:/EasyMold-main/tests/build_v94_reports.py).
