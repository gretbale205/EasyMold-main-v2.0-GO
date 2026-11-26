# EasyMold — Known Limitations (v2.0.0)

## No FEA/CFD
- No Finite Element Analysis (FEA) or Computational Fluid Dynamics (CFD) is performed in v2.0.0.
- Bending uses simply-supported beam theory (`5wL⁴/384EI`, `ANALYTICAL_ESTIMATE`); clamping pressure uses Gaussian superposition (`CLAMP_PRESSURE_ESTIMATE`); leak risk is a heuristic score (`LEAK_RISK_HEURISTIC`) and is not experimentally validated.
- Fill visualization is tagged `GEOMETRIC_FILL_PREVIEW (Non-CFD)`.
- Overhang/bridge checks, support material estimates, warp simulation, and print orientation optimization are not included; verify these in your slicer.

## Variant Limitations
- The "best" design is the result of deterministic 8-criteria weighted scoring; changing weights can change the winner.
- If all variants fail, the least-bad candidate is selected with a strict warning not to send it to production.
- Timeout enforcement occurs at stage boundaries (`timeout granularity: stage boundary; per-stage hangs not preemptible`).
- `apply_revision_parameters` restores settings only and does not modify mesh geometry; re-run mold generation afterward.

## PDF Dependency
- Blender has no built-in PDF generator; automatic PDF conversion requires `wkhtmltopdf` on PATH.
- When `wkhtmltopdf` is unavailable, EasyMold never produces fake PDFs; HTML is always generated with an honest `PDF_MANUAL_REQUIRED` browser print fallback.
- Captured images depend on machine/render settings and are excluded from determinism SHA-256 hashes.
