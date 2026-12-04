# Paper 3 pilot H1: dimensionless twist

Hypothesis, definitions, decision rule and null control are fixed in [`PREREGISTRATION.md`](PREREGISTRATION.md). Code checks on
synthetic data are in [`CODE_CHECKS.md`](CODE_CHECKS.md).

| File | What it does |
| --- | --- |
| `p3_build.py` | Adds `L_Mm` and `tau_last` (from `AREA_ACR` and `MEANALP`) to the Paper 2 window tables; stops if the area unit looks wrong or records are missing |
| `p3_pilot.py` | Compares SH, SHL, SHT on splits G, A, B with LR and HGB, runs 19 shuffled-tau nulls, prints the verdict |
| `../.github/workflows/paper3.yml` | Runs Paper 2 build, then both Paper 3 steps (tuned and default) on GitHub Actions; started by hand |
