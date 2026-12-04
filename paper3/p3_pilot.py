"""Paper 3 pilot, step 2: does a dimensionless twist tau = |alpha| * L add skill beyond size L and the Paper 2 state+history set?

Pre-registration: paper3/PREREGISTRATION.md. Input in AUDIT_WORK: p3_c24.pkl, p3_c25ext.pkl (p3_build.py).
Helper functions, splits, tuning grids (amendment 2 version) and the cluster bootstrap are copied unchanged from paper2/p2_pilot.py.
Environment: NBOOT (1000), NNULL (19 shuffles), TUNED ("1" = tuned models, the primary run).
"""
import os, json, time, platform, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

os.chdir(os.environ.get("AUDIT_WORK", "."))
NB = int(os.environ.get("NBOOT", "1000")); NNULL = int(os.environ.get("NNULL", "19"))
TUNED = os.environ.get("TUNED", "0") == "1"
TAG = "p3t" if TUNED else "p3"
LR_ITER = 5000                                  # paper 2 amendment 2 setting, fixed from the start here
NOCONV = [0]
OUT = "p3_out"; os.makedirs(OUT, exist_ok=True)
T0 = time.time()

def save(df, name):
    df.to_csv(f"{OUT}/{name}.csv", index=False)
    print(f"\n--> {OUT}/{name}.csv   [{(time.time() - T0) / 60:.1f} min]\n" + df.to_string(index=False), flush=True); return df

A = pd.read_pickle("p3_c24.pkl").reset_index(drop=True)
B = pd.read_pickle("p3_c25ext.pkl").reset_index(drop=True)
A["y"] = A.y_v2c.astype(int); B["y"] = B.y_v2c.astype(int)
P = [c[:-5] for c in A.columns if c.endswith("_last") and c != "tau_last"]; assert len(P) == 17, P
HIST = ["hist_c24", "hist_m24"]
SETS = {"SH": [p + "_last" for p in P] + [p + "_mean" for p in P] + HIST}
SETS["SHL"] = SETS["SH"] + ["L_Mm"]
SETS["SHT"] = SETS["SHL"] + ["tau_last"]
COMPARE = [("SHT", "SHL", "primary: dimensionless twist beyond size and state+history"),
           ("SHL", "SH", "size L beyond state+history (secondary, reported only)")]
print("C24", A.shape, "pos", round(A.y.mean(), 4), "| C25", B.shape, "pos", round(B.y.mean(), 4))

# ---- helpers copied from paper2/p2_pilot.py ----
def mk(name, **kw):
    if name == "LR": return make_pipeline(StandardScaler(), LogisticRegression(**{"C": 0.1, "class_weight": "balanced", "max_iter": LR_ITER, **kw}))
    return HistGradientBoostingClassifier(**{"max_iter": 150, "learning_rate": 0.08, "class_weight": "balanced", "random_state": 0, **kw})
def tss_pt(p, yy, t):
    pr = p >= t; tp = (pr & (yy == 1)).sum(); fn = ((~pr) & (yy == 1)).sum(); fp = (pr & (yy == 0)).sum(); tn = ((~pr) & (yy == 0)).sum()
    return tp / max(tp + fn, 1) - fp / max(fp + tn, 1)
def best_t(p, yy):
    ts = np.unique(np.quantile(p, np.linspace(.5, .999, 120))); return max(ts, key=lambda t: tss_pt(p, yy, t))
def counts(p, yy, codes, n, t):
    pr = p >= t; f = lambda w: np.bincount(codes, weights=w.astype(float), minlength=n)
    return np.c_[f(pr & (yy == 1)), f((~pr) & (yy == 1)), f(pr & (yy == 0)), f((~pr) & (yy == 0))]
def tss_c(c): s = c.sum(0); return s[0] / max(s[0] + s[1], 1) - s[2] / max(s[2] + s[3], 1)
def boot_idx(n, seed=1): return np.random.RandomState(seed).randint(0, n, (NB, n))
def ci(vals): return f"[{np.percentile(vals, 2.5):.3f}, {np.percentile(vals, 97.5):.3f}]"
def boot(c, seed=1):
    c = c[c.sum(1) > 0]; idx = boot_idx(len(c), seed); return np.array([tss_c(c[i]) for i in idx])
def boot_paired(c1, c2, seed=2):
    keep = (c1.sum(1) > 0) & (c2.sum(1) > 0); c1, c2 = c1[keep], c2[keep]; idx = boot_idx(len(c1), seed)
    return tss_c(c1) - tss_c(c2), np.array([tss_c(c1[i]) - tss_c(c2[i]) for i in idx])
def val_split(D, seed=0):
    ars = D.ar.unique(); v = set(np.random.RandomState(seed).choice(ars, int(.2 * len(ars)), replace=False))
    return D[~D.ar.isin(v)], D[D.ar.isin(v)]
def split_G(D):
    codes = pd.factorize(D.ar)[0]; rng = np.random.RandomState(0); out = []
    for a, te in GroupKFold(5).split(D, D.y, codes):
        ua = np.unique(codes[a]); vs = rng.choice(ua, int(.2 * len(ua)), replace=False)
        isv = np.isin(codes[a], vs); out.append((D.iloc[a[~isv]], D.iloc[a[isv]], D.iloc[te]))
    return out
def split_A(D):
    tr0 = D[D.time < "2014-01-01"]; te = D[(D.time >= "2014-01-15") & (~D.ar.isin(set(tr0.ar)))]
    tr, va = val_split(tr0); return [(tr, va, te)]
def split_B(DA, DB):
    tr0 = DA[DA.time < "2014-01-01"]; b0 = DB[DB.time < "2023-01-01"]
    te = DB[(DB.time >= "2023-01-15") & (~DB.ar.isin(set(b0.ar)))]
    tr, va = val_split(tr0); return [(tr, va, te)]

GRID = {
 "LR":  [dict(C=c) for c in (0.0003, 0.001, 0.003, 0.03, 0.3)],
 "HGB": [dict(learning_rate=0.06, max_iter=i, max_leaf_nodes=l, min_samples_leaf=s, l2_regularization=r) for i, l, s, r in
         [(100, 8, 200, 1), (300, 8, 200, 10), (100, 31, 500, 10), (300, 31, 500, 10), (150, 15, 100, 1), (150, 15, 500, 10), (300, 8, 500, 1), (100, 31, 50, 1),
          (100, 4, 200, 1), (50, 8, 200, 1), (50, 4, 500, 10)]]}
KW = {}
if TUNED:
    rows = []; tr_all = A[A.time < "2014-01-01"].reset_index(drop=True)
    for fs, feats in SETS.items():
        tune = tr_all.iloc[::3]
        g = pd.factorize(tune.ar)[0]; Xt, yt = tune[feats].values, tune.y.values
        for model, grid in GRID.items():
            aucs = [np.mean([roc_auc_score(yt[v], mk(model, **kw).fit(Xt[a], yt[a]).predict_proba(Xt[v])[:, 1])
                             for a, v in GroupKFold(3).split(Xt, yt, g)]) for kw in grid]
            i = int(np.argmax(aucs)); KW[(model, fs)] = grid[i]
            for j, kw in enumerate(grid):
                rows.append(dict(features=fs, model=model, params=json.dumps(kw), grouped_cv_auc=round(aucs[j], 4),
                                 selected=j == i, at_grid_edge=(j == i) and j in (0, len(grid) - 1)))
        print("tuned", fs, round((time.time() - T0) / 60, 1), "min", flush=True)
    save(pd.DataFrame(rows), "p3t_tuning_grid")

def evaluate(folds, feats, model, kw={}):
    te_all = pd.concat([f[2] for f in folds]); codes, uars = pd.factorize(te_all.ar)
    C = np.zeros((len(uars), 4)); ps, ys = [], []; pos = 0
    for tr, va, te in folds:
        m = mk(model, **kw).fit(tr[feats].values, tr.y.values)
        if model == "LR" and m[-1].n_iter_[0] >= LR_ITER: NOCONV[0] += 1
        t = best_t(m.predict_proba(va[feats].values)[:, 1], va.y.values)
        p = m.predict_proba(te[feats].values)[:, 1]
        C += counts(p, te.y.values, codes[pos:pos + len(te)], len(uars), t); pos += len(te); ps.append(p); ys.append(te.y.values)
    return C, roc_auc_score(np.concatenate(ys), np.concatenate(ps))

# ---- observed results ----
SPLITS = {"G": split_G(A), "A": split_A(A), "B": split_B(A, B)}
res, prs, CN = [], [], {}
for sn, folds in SPLITS.items():
    te = pd.concat([f[2] for f in folds])
    for model in ["LR", "HGB"]:
        for fs in SETS:
            C, auc = evaluate(folds, SETS[fs], model, KW.get((model, fs), {})); CN[(sn, model, fs)] = C
            res.append(dict(split=sn, model=model, features=fs, n_features=len(SETS[fs]), n_test=len(te), test_regions=te.ar.nunique(),
                            test_pos_rate=round(te.y.mean(), 4), TSS=round(tss_c(C), 3), CI95=ci(boot(C)), AUC=round(auc, 3),
                            lr_fits_not_converged_so_far=NOCONV[0]))
        print(sn, model, "done", round((time.time() - T0) / 60, 1), "min", flush=True)
save(pd.DataFrame(res), TAG + "_skill")
for a_, b_, what in COMPARE:
    for sn in ["G", "A", "B"]:
        for model in ["LR", "HGB"]:
            d, bd = boot_paired(CN[(sn, model, a_)], CN[(sn, model, b_)])
            lo, hi = np.percentile(bd, 2.5), np.percentile(bd, 97.5)
            prs.append(dict(comparison=f"{a_} - {b_}", meaning=what, split=sn, model=model, dTSS=round(d, 3), CI95=ci(bd),
                            above_zero=bool(lo > 0), below_zero=bool(hi < 0)))
pp = save(pd.DataFrame(prs), TAG + "_paired")

# ---- null control: tau shuffled among windows of similar size (deciles of L); L, SH and all other columns unchanged ----
def shuffled(D, seed):
    D = D.copy(); rng = np.random.RandomState(seed)
    q = pd.qcut(D.L_Mm.rank(method="first"), 10, labels=False).values; t = D.tau_last.values.copy()
    for b in range(10):
        idx = np.where(q == b)[0]; t[idx] = t[rng.permutation(idx)]
    D["tau_last"] = t; return D
nulls = []
for k in range(NNULL):
    As, Bs = shuffled(A, 1000 + k), shuffled(B, 2000 + k)
    for sn, folds in [("G", split_G(As)), ("B", split_B(As, Bs))]:
        for model in ["LR", "HGB"]:
            C, _ = evaluate(folds, SETS["SHT"], model, KW.get((model, "SHT"), {}))
            nulls.append(dict(split=sn, model=model, shuffle=k, dTSS_null=round(tss_c(C) - tss_c(CN[(sn, model, "SHL")]), 4)))
    print("null", k + 1, "of", NNULL, round((time.time() - T0) / 60, 1), "min", flush=True)
nl = pd.DataFrame(nulls)
if len(nl): save(nl, TAG + "_null")

# ---- pre-registered decision ----
prim = pp[(pp.comparison == "SHT - SHL") & pp.split.isin(["G", "B"])].copy()
exceeds = []
for _, r in prim.iterrows():
    nn = nl[(nl.split == r.split) & (nl.model == r.model)].dTSS_null
    exceeds.append(bool(len(nn) == NNULL and NNULL >= 19 and r.dTSS > nn.max()))
prim["exceeds_all_null"] = exceeds; save(prim[["split", "model", "dTSS", "CI95", "above_zero", "exceeds_all_null"]], TAG + "_decision_table")
def passes(model):
    r = prim[prim.model == model]
    return bool(len(r) == 2 and r.above_zero.all() and r.exceeds_all_null.all())
helps = {m: passes(m) for m in ["LR", "HGB"]}
verdict = "twist helps (" + ", ".join(m for m in helps if helps[m]) + ")" if any(helps.values()) else "no clear gain from dimensionless twist"
info = {"models": "tuned" if TUNED else "default", "lr_max_iter": LR_ITER, "lr_fits_not_converged": NOCONV[0], "n_null": NNULL,
        "verdict_preregistered_rule": verdict, "rule": "for at least one of LR, HGB: SHT - SHL interval above zero AND observed dTSS above all 19 shuffled-tau nulls, on both splits G and B",
        "n_boot": NB, "python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
        "minutes": round((time.time() - T0) / 60, 1)}
json.dump(info, open(f"{OUT}/{TAG}_run_info.json", "w"), indent=1)
print("\nPRE-REGISTERED VERDICT:", verdict)
