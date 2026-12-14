# EasyMold v9.4.0 — Known Issues & Honest Engineering Limitations

1. **Monolithic Rigid Molds (`<= 8` pieces) vs Severely Undercut Fantasy Statues (13/14 Benchmark Models):**
   - In the 14-model master benchmark, all 13 non-critical fantasy miniatures/statues generated real watertight molds (`43/43` STL round-trip `PASS`), yet **0 / 13** achieved zero swept-volume collision as a single monolithic unsplit rigid mold of `<= 8` pieces (`REQUIRES_REPAIR`, score capped `<= 49.0`).
   - **Why:** Closed arms, weapons, capes, and eagle wings create deeply linked topological rings (`1..35` C++ collars). Releasing these cleanly in rigid plastic requires either:
     - **Option A:** Running Operation A (`KIT_SPLIT` anatomical product splitting into separate keyed parts) followed by independent Operation B per-subpart molds (`v93_kit_and_demold_engine.py`), OR
     - **Option B:** Single-material flexible RTV silicone casting (requires dedicated flexible elastomer stretch/tear validation rather than rigid-body collision).
   - **Honest Governance:** v9.4.0 refuses to upgrade any colliding rigid mold to `PRODUCTION_READY`. Clean non-trapped solids in the 20-case synthetic suite (`Cube`, `Cylinder`, `Thin Connected Limbs`, `Branching Organic`, `Narrow Passage`) achieve full **`16 / 16 PASS → PRODUCTION_READY`**.

2. **Severely Damaged Source STL (`#13 13Amazonin_Kriegerin_Druck.stl`):**
   - Contains `116` open boundary edges, `14` non-manifold edges, `27` non-manifold vertices, `28` inconsistent winding edges, `21` exact self-intersections, `30` components, and `15` nested shells.
   - Deliberately blocked as `REQUIRES_USER_DECISION` (`0` molds built) under the v9.4 Repair Safety Policy until the user explicitly inspects/cleans the source mesh or approves automated repair.

3. **Connector Placement on Split Complex Multi-Piece Molds (`#08 bat_girl`):**
   - On `#08 (8bat_girl_.stl)`, primary-land pin placement could not satisfy all 4 corner pin clearances without violating minimum web thickness around the flared cloak (`connector_validation = FAIL`, `13/16 PASS`). Dynamic perimeter pin search along secondary parting planes is planned for `v9.4.1`.

4. **High-Polygon Self-Intersection Sampling (`> 35,000` Triangles):**
   - Meshes `<= 35,000` triangles receive an `EXACT_BVH` full triangle-pair self-intersection audit. Meshes above `35,000` triangles (`#01–#12`, `#14`) run a deterministic stratified `SAMPLED_BVH` audit (`24,000` triangles) explicitly tagged `SAMPLED_APPROX` — never disguised as `EXACT` and never unchecked.

5. **Non-CFD Pouring & Venting Heuristics:**
   - Stage C/F `channel_validation` verifies geometric cavity connectivity, gravity high-point entry, and zero exterior side-wall leakage (`HEURISTIC_NON_CFD`, `is_cfd_validated = False`). It is NOT a physical computational fluid dynamics (CFD) fill simulation.

6. **Threshold Calibration Status (`PROVISIONAL`):**
   - Process tolerance presets (`FDM_04`, `FDM_02`, `SLA_RESIN`, `SLS_NYLON`), score weights (`DEFAULT_SCORE_WEIGHTS`), and round-trip tolerances (`vol_tol_pct=0.6%`, `bbox_tol_mm=0.08 mm`) are explicitly tagged `PROVISIONAL` until calibrated with physical 3D-printed & cast test coupons.

7. **Processing Time on 1.4M-Triangle Full-Resolution Molds:**
   - Cumulative wall time across all 14 real models (including full-resolution C++ Boolean cavities, pins, vents, swept collision, localized repair, and 43 STL disk round-trips on a 2-core thermal-safe profile) was `2,511 s` (`~3 min` average per model; `5–9 min` on 1.45M-tri models `#08, #09, #14`). Resumed-session wall time for `#09–#14` was `835 s`.
