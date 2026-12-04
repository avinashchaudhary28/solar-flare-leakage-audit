# Paper 3 pilot H1: does a dimensionless twist add skill beyond size and state?

Author: Avinash Kumar (ORCID 0009-0008-7613-1185), independent researcher.
Written before any result on real data exists. Only synthetic-data tests of the code were run (a positive and a negative
control, see "Code checks"). After the first real result, the hypothesis, features, comparisons and decision rule below do not
change. Any later change is listed under "Amendments" with its date and reason.

## Hypothesis (speculative, stated so that it can fail)

Flare probability depends on the dimensionless twist of a region, tau = |alpha| * L, in addition to its size L and the
state and history features of Paper 2. Motivation: reviews of flare triggering point to the flux and twist of an emerging flux
rope (Schrijver 2008), and helicity and flux together separate flare-productive regions (Sun et al. 2024). This is a motivation,
not a derived prediction. If tau adds nothing, the result is reported as negative.

## Definitions

- alpha = SHARP `MEANALP`, the Bz^2-weighted characteristic twist parameter, unit Mm^-1 (Bobra et al. 2014).
- L = sqrt(A), with A = SHARP `AREA_ACR` converted to Mm^2 assuming microhemispheres (1 microhemisphere = 3.044e6 km^2),
  so L[Mm] = 1.7447 * sqrt(AREA_ACR). The unit of AREA_ACR was not confirmed from the SHARP paper's keyword table. The build
  script therefore checks it: the median of USFLUX / (AREA_ACR * 3.044e16 cm^2) must lie between 50 and 5000 G, otherwise it
  stops. This check separates orders of magnitude only.
- tau_last = |MEANALP_last| * L. Both use the window-end record. No information after the window end is used.

## Data, windows, labels, splits, models, metrics

Identical to Paper 2 (`paper2/PREREGISTRATION.md`, amendment 2 settings): the Paper 1 v2c window tables with the Paper 2 history
columns; splits G (5-fold grouped CV over HARPs), A (forward in Cycle 24) and B (Cycle 24 to Cycle 25, 2023-2025); logistic
regression (max_iter 5000) and histogram gradient boosting; TSS with a 1,000-resample cluster bootstrap over HARPs;
paired differences. The 24-hour-change features are not used.

## Feature sets

| Name | Features |
| --- | --- |
| SH | the Paper 2 SH set: 17 `_last` + 17 `_mean` + `hist_c24`, `hist_m24` (36) |
| SHL | SH + `L_Mm` (37) |
| SHT | SHL + `tau_last` (38) |

## Comparisons

1. **Primary: SHT - SHL.** Does tau add skill beyond size and the Paper 2 state? Adding L first removes the explanation that tau
   only carries size information.
2. Secondary, reported without a decision: SHL - SH (does size add beyond the state?).

## Tuning

Per feature set and model, as in Paper 2 amendment 2: Cycle 24 2010-2013 windows (every third), grouped 3-fold CV over HARPs,
highest mean ROC AUC; LR grid C = 0.0003, 0.001, 0.003, 0.03, 0.3; HGB grid of 11 settings (the 8 of Paper 1 and the 3 added in
Paper 2 amendment 2). The tuned run is the primary run. A default-settings run (C = 0.1; 150 iterations, learning rate 0.08) is a robustness check. Grid-edge selections are reported.

## Null control

To separate a real effect from a gain by chance, tau is shuffled among windows of similar size: windows are sorted into ten
size deciles by L within each cycle table, and tau is permuted inside each decile. This keeps the distribution of tau and its
relation to L but removes its link to the label. The SHT model (with its tuned settings, no retuning) is evaluated on 19
independent shuffles. The null statistic is TSS(SHT with shuffled tau) - TSS(SHL).

## Decision rule

"Dimensionless twist helps" only if, for **at least one** of the two models (LR or HGB), both of these hold on **both** split G
and split B: (i) the paired SHT - SHL interval lies entirely above zero, and (ii) the observed SHT - SHL difference is larger
than all 19 null differences (a one-sided p of 0.05 or lower for that case). The model that passes is named in the result.
Otherwise the result is reported as "no clear gain from dimensionless twist". Split A is reported and does not enter the rule.
Why "at least one" and not "both" as in Paper 2: the positive control (see "Code checks") showed that HGB can learn the product
of alpha and L from its two inputs, so a real twist effect may be visible only to the linear model. The shuffled-tau null
keeps the false-positive rate low. This rule was fixed before any real-data result.
The final statement uses both runs: "twist helps" only if the tuned and the default run both say so. Split A is reported and
does not enter the rule.

## Limitations stated in advance

- tau uses the window-end values of a noisy parameter (alpha); averaging over the window is not tested.
- Only one functional form (the product |alpha| L) is tested. A threshold or other forms are not tested here.
- LR sees tau only linearly; HGB can form thresholds. A model-dependent result is reported as such.
- SHARP summaries carry no coronal field, so no instability criterion (for example a decay index) is tested.

## Code checks before the real run

`p3_build.py` and `p3_pilot.py` were run end to end on synthetic tables in which the label (a) did not depend on tau
(negative control) and (b) depended on tau (positive control). The pipeline must return "no clear gain" in (a) and "twist helps"
in (b). The results of these checks are in `paper3/CODE_CHECKS.md`.

## Amendments

None yet.
