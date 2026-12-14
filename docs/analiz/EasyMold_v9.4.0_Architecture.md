# EasyMold v9.4.0 — Architecture & Engineering Design

- **Version:** `9.4.0` (`v9.4-dev`)
- **Platform:** Blender `5.3.0` (Windows x64, Python `3.13`), C++ `manifold3d 3.5.5` (Apache-2.0), `mathutils.bvhtree`, `numpy` / `scipy`
- **Preserved Rollback Points:** `master` (`v9.2.0` @ `55ef289`), `v9.3-dev` + tag **`v9.3.0`** (`db29577`)

---

## 1. End-to-End 16-Gate Pipeline Architecture

```mermaid
flowchart TD
    STL["Immutable Source STL (SHA-256 Verified)"] --> P0["Stage B: v93_source_validator.py\n15 Topology Checks + SAMPLED/EXACT BVH SI\n5-Class Quality + User-Approval Safety Policy"]
    P0 -->|INVALID / REQUIRES_USER_DECISION| BLK["Hard Block: 0 Molds Built\nDownstream Gates = NOT_RUN"]
    P0 -->|VALID_SOLID / REPAIRABLE| AN["v9_analysis_pipeline.py (v9.4.0)\nSDF + Reeb Multi-Contour Preservation\nDual Lock Metrics (C++ Peak vs Z-Buf Swept)"]
    AN --> SC["Stage C: v94_oblique_cut_and_mold_engine.py\nToleranceModelV94 + Oblique Cuts\nReal Watertight Mold, Cavity, Mating-Land Pins, Channels & Wall QA"]
    SC --> SD["Stage D: v94_swept_demold_simulator.py\nAdaptive Temporal Subdivision + Conservative Swept Bound\nExtraction Dependency DAG + Cycle Detector + Assembly Fit"]
    SD -->|All Clean| SF["Stage F: v94_manufacturing_pipeline.py\n0.5um + Pinch-Safe Binary STL Export\nIndependent Disk Re-Import Round-Trip QA"]
    SD -->|Failed Components| SE["Stage E: v94_local_repair_engine.py\nLocalized Single-Component Split ONLY\nUntouched Clean Preservation + Rollback Safety"]
    SE --> SF
    SF --> VM["ValidationMatrixV94 (16 Mandatory Checks)\nTransparent EngineeringScoreBreakdown\n8-State production_readiness"]
    VM --> REP["Single-Source Immutable JSON -> HTML Reports\n(100% Verbatim Parity, Zero Recalculation)"]
```

---

## 2. Core v9.4.0 Module Boundaries

| Layer | Module | Primary Responsibilities |
| :--- | :--- | :--- |
| **Contracts & Governance** | [v94_validation_contracts.py](file:///E:/EasyMold-main/v94_validation_contracts.py) | 5-state check statuses (`PASS/FAIL/NOT_RUN/INCONCLUSIVE/NOT_APPLICABLE`), 8-state `production_readiness`, `ContourLoopRecord`, `LockedVolumeMetrics`, `PhaseTimingBreakdown`, `ValidationMatrixV94` (16 mandatory gates), `compute_engineering_score()` |
| **Source Integrity** | [v93_source_validator.py](file:///E:/EasyMold-main/v93_source_validator.py) | NaN/Inf, open edges, non-manifold edges & vertices, degenerate & zero-area tris, duplicates, winding, Euler characteristic, `EXACT_BVH` (`<=35K` tris) + `SAMPLED_BVH` (`>35K` tris) SI checks, nested shells, reliable signed-volume guard, severe compound-defect `REQUIRES_USER_DECISION` policy |
| **Geometry & Multi-Contours** | [v93_anatomical_segmenter.py](file:///E:/EasyMold-main/v93_anatomical_segmenter.py), [v93_collar_localizer.py](file:///E:/EasyMold-main/v93_collar_localizer.py), [v9_analysis_pipeline.py](file:///E:/EasyMold-main/v9_analysis_pipeline.py) | Preserves EVERY disjoint closed contour loop with unique ID & winding; separates discrete C++ peak overlap from continuous Z-buffer swept lock; eliminates constant `92` score |
| **Cut Planning & Mold Construction** | [v94_oblique_cut_and_mold_engine.py](file:///E:/EasyMold-main/v94_oblique_cut_and_mold_engine.py) | Process/material `ToleranceModelV94`, oblique ±35°/±45° collar-targeted cut candidates, `CutHistoryStack`, real watertight C++ manifold cavities, mating-land validated alignment pins/sockets, gravity-oriented sprue/vents (`HEURISTIC_NON_CFD`), exterior wall-thickness BVH audit |
| **Motion & Dependency QA** | [v94_swept_demold_simulator.py](file:///E:/EasyMold-main/v94_swept_demold_simulator.py) | Adaptive temporal subdivision C++ collision + conservative Z-buffer bound, straight/2-stage/tilt alternative path search, Kahn topological sort extraction DAG + cycle detection, seated static assembly validation, structured assembly/extraction guide |
| **Localized Recovery** | [v94_local_repair_engine.py](file:///E:/EasyMold-main/v94_local_repair_engine.py) | Splits ONLY failing components at collision centroids using cached screening proxies and full-res materialization; preserves passing components by exact object identity; rolls back automatically on regression |
| **Manufacturing Export & Orchestration** | [v94_manufacturing_pipeline.py](file:///E:/EasyMold-main/v94_manufacturing_pipeline.py) | Slicer-safe IEEE-754 binary STL exporter (0.5 µm sliver guard + 4 µm pinch-vertex separation), independent binary STL disk re-importer & topology/volume/bbox parity validator, 16-gate pipeline orchestrator |
| **Blender UI Separation** | [ui.py](file:///E:/EasyMold-main/ui.py), [properties.py](file:///E:/EasyMold-main/properties.py) | Easy Mode (`SssKolay` / `Kolay`) hides low-level algorithm controls while surfacing critical safety failures; Advanced Mode exposes process presets (`FDM_04`, `FDM_02`, `SLA_RESIN`, `SLS_NYLON`), oblique cuts, localized repair rounds, and STL round-trip enforcement |

---

## 3. Dependency & License Summary (Phase 13)

Full audit recorded in [STAGE_A_REPOSITORY_AND_DEPENDENCY_AUDIT.md](file:///E:/EasyMold-main/docs/v9.4/STAGE_A_REPOSITORY_AND_DEPENDENCY_AUDIT.md).
EasyMold remains **100% self-contained** on Blender 5.3's native stack (`manifold3d 3.5.5` Apache-2.0, `mathutils.bvhtree` GPL-3.0-or-later, `numpy`/`scipy` BSD-3-Clause) with zero CGAL GPLv3 commercial-license entanglement and zero fragile `cp313` native wheel compilation dependencies.
