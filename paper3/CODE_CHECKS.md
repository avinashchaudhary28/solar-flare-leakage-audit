# Code checks on synthetic data (before any real run)

Synthetic window tables (500 HARPs per cycle, 20,000 windows each) with a known label rule. These checks test the code only. They say
nothing about the Sun.

| Check | Expected | Result |
| --- | --- | --- |
| Negative control: label independent of tau (default models, 19 shuffles) | "no clear gain" | "no clear gain". SHT - SHL: G LR +0.008 [-0.007, 0.025]; G HGB -0.005; B LR -0.008; B HGB -0.034 |
| Positive control: label depends on tau (default models, 19 shuffles) | tau detected | "twist helps (LR)". SHT - SHL: LR +0.342 (G), +0.351 (A), +0.347 (B), all above the 19 nulls. HGB +0.011 (G), -0.002 (B): HGB already learns the alpha x L product from its inputs |
| Unit guard: AREA_ACR multiplied by 1e5 | build stops | stopped: "implied mean field 0.0 G is implausible" |
| Missing-data guard: half of the AREA_ACR records removed | build stops | stopped: "50.0000% windows without AREA_ACR" |
| Tuned path (grids, selection, edge flags), 2 shuffles | runs to the end | ran without error (verdict is "no clear gain" by construction, since fewer than 19 shuffles cannot satisfy the null criterion) |

One design change followed from the positive control: the decision rule needs the criteria for at least one model class, not both
(see `PREREGISTRATION.md`). It was made before any real-data result.
