# EasyMold User Guide (v2.0.0)

EasyMold is a Blender 5.3+ add-on for designing 3D-printed molds (for epoxy, plaster, wax, and similar casting materials) with end-to-end demolding, fastening, assembly simulation, sealing/mechanical safety, pre-export STL production gate, and shareable engineering reports.

## Installation
1. Open Blender **5.3.0** or later.
2. Go to `Edit → Preferences → Extensions / Add-ons → Install from Disk` and select `easymold_v2.0.0.zip`.
3. Enable **EasyMold** and open the **EasyMold** tab in the 3D Viewport sidebar (`N`).

## Basic Workflow
1. Select your 3D mesh and configure Mold Material (PLA/PETG/ABS/ASA/Resin) and Cast Material (Epoxy/Plaster/Wax) — all defaults are `ESTIMATED_DEFAULT` and user-editable.
2. Generate a multi-part mold via Smart Mold or manual splitting tools.
3. Verify Stage 2 (Demolding), Stage 4 (Fastening), Stage 5 (Assembly/Disassembly Simulation), Stage 6 (Pouring/Venting/Wall Thickness), Stage 7 (Sealing & Mechanical Safety), and Stage 8 (**Production Validation Gate**).
4. Export via **Export with Validation Gate** to produce STL files + `mold_manifest.json` + `printable_summary.md`.
5. Use **Engineering Report & History** to generate a single-file HTML (+ optional PDF) report and track revision snapshots.

## Variant Optimization
- **Multi-Variant Mold Optimizer** analyzes the model (`MODEL_ANALYSIS_HINT`), generates 3 deterministic strategies (`V1_MINIMAL`, `V2_SYMMETRIC`, `V3_SAFETY`), and evaluates them in isolated sandboxes without mutating the active scene.
- Variants are ranked across 8 user-editable weighted criteria.
- **Simulate Winner** runs Stage 5 animation in isolation; **Apply Winner to Scene** requires checking the confirmation box and prefixes created objects with `EM_Winner_`.
- Safe parameter rollback (`apply_revision_parameters`) previews diffs (`dry-run`) and atomically restores settings with automatic rollback on mismatch (geometry is unchanged; re-run mold generation afterward).

## Common Errors
- **`NOZZLE_INVALID`:** Printer nozzle diameter is `<= 0`; enter a valid positive value (e.g., `0.4 mm`).
- **`Export BLOCKED by Production Gate [FAIL]`:** One or more Stage 2–8 checks failed; fix the issue or explicitly override with reason.
- **`PDF_MANUAL_REQUIRED`:** `wkhtmltopdf` is not installed; open the generated HTML file in your browser and use `Print → Save as PDF`.
- **`NO_DATA`:** Engineering reports never re-run analyses; execute the required checks first.
