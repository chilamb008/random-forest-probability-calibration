"""Post-hoc calibration of Random Forest probabilities on small UCI-derived datasets.
Usage:  python Experimental_Code.py run <dataset> [repeats]   (datasets: breast_cancer, wine, digits)
        python Experimental_Code.py diag                     (certainty diagnostic, breast_cancer, small regime)
        python Experimental_Code.py control <dataset> [repeats] [frac]   (ensemble controls: 500-tree forest; five-forest average without calibrator)
        python Experimental_Code.py controlreport
        python Experimental_Code.py report                   (aggregates results_*.json, writes table + figure)
Seeds: fold seeds 42+repeat index; Random Forest random_state=0. No network access is required.
"""
import sys, json, glob, time
import numpy as np
from scipy.stats import wilcoxon
from sklearn.datasets import load_breast_cancer, load_wine, load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import log_loss

DATA = {"breast_cancer": load_breast_cancer, "wine": load_wine, "digits": load_digits}
METHODS = ["uncal", "sigmoid", "isotonic"]
FRACS = [0.25, 1.0]          # share of each outer training fold actually used
SEED = 42

def ece_top(P, y, bins=10):
    conf, ok = P.max(1), (P.argmax(1) == y).astype(float)
    b = np.clip(np.digitize(conf, np.linspace(0, 1, bins + 1)[1:-1], right=True), 0, bins - 1)
    return sum((b == i).mean() * abs(ok[b == i].mean() - conf[b == i].mean())
               for i in range(bins) if (b == i).any())

def brier(P, y):
    return float(np.mean(np.sum((P - np.eye(P.shape[1])[y]) ** 2, axis=1)))

def run(name, reps):
    X, y = DATA[name](return_X_y=True)
    K = len(np.unique(y)); out = {}
    t0 = time.time()
    for frac in FRACS:
        out[str(frac)] = {m: {"acc": [], "brier": [], "logloss": [], "ece": []} for m in METHODS}
        for r in range(reps):
            P = {m: np.zeros((len(y), K)) for m in METHODS}
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, y):
                if frac < 1:
                    tr, _ = train_test_split(tr, train_size=frac, stratify=y[tr], random_state=SEED + r)
                for m in METHODS:
                    rf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
                    clf = rf if m == "uncal" else CalibratedClassifierCV(rf, method=m, cv=5)
                    P[m][te] = clf.fit(X[tr], y[tr]).predict_proba(X[te])
            for m in METHODS:
                d = out[str(frac)][m]
                d["acc"].append(float((P[m].argmax(1) == y).mean()))
                d["brier"].append(brier(P[m], y))
                d["logloss"].append(float(log_loss(y, P[m], labels=np.arange(K))))
                d["ece"].append(float(ece_top(P[m], y)))
    out["meta"] = {"n": int(len(y)), "features": int(X.shape[1]), "classes": int(K), "repeats": reps,
                   "seconds": round(time.time() - t0, 1)}
    json.dump(out, open(f"results_{name}.json", "w"))
    print(name, out["meta"])

def report():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows, stats = [], []
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9})
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.7))
    sty = {"uncal": ("#000000", "o", "-", "Uncalibrated"), "sigmoid": ("#E69F00", "s", "--", "Platt"), "isotonic": ("#0072B2", "D", ":", "Isotonic")}
    for ax, name, lab in zip(axs, DATA, "abc"):
        R = json.load(open(f"results_{name}.json")); meta = R["meta"]
        for j, m in enumerate(METHODS):
            mu = [np.mean(R[str(f)][m]["ece"]) for f in FRACS]; sd = [np.std(R[str(f)][m]["ece"], ddof=1) for f in FRACS]
            c, mk, ls, lb = sty[m]
            ax.errorbar(np.arange(2) + (j - 1) * 0.08, mu, yerr=sd, color=c, marker=mk, ls=ls, capsize=2, ms=5, lw=1.4, label=lb)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["small", "full"]); ax.set_xlim(-.4, 1.4)
        ax.set_title(f"({lab})", fontsize=9, loc="left"); ax.grid(alpha=.3)
    axs[0].set_ylabel("Top-label ECE (mean ± SD)"); axs[1].set_xlabel("Training-set regime")
    axs[0].legend(fontsize=8, frameon=False); plt.tight_layout(); plt.savefig("fig_ece.png", dpi=600)
    for name in DATA:
        R = json.load(open(f"results_{name}.json"))
        for f in FRACS:
            D = R[str(f)]; g = lambda m, k: np.array(D[m][k])
            row = [name, f, R["meta"]["repeats"]]
            for k in ["acc", "brier", "logloss", "ece"]:
                row += [(np.mean(g(m, k)), np.std(g(m, k), ddof=1)) for m in METHODS]
            rows.append(row)
            for k in ["brier", "logloss", "ece"]:
                for a, b in [("sigmoid", "uncal"), ("isotonic", "uncal"), ("isotonic", "sigmoid")]:
                    d = g(a, k) - g(b, k)
                    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                    stats.append((name, f, k, a, b, float(d.mean()), int((d < 0).sum()), len(d), float(p)))
    json.dump({"rows": rows, "stats": stats}, open("summary.json", "w"), default=float)
    print("name frac | metric: uncal / sigmoid / isotonic (mean)")
    for r in rows:
        print(r[0], r[1], *[f"{k}:" + "/".join(f"{x[0]:.4f}" for x in r[3 + 3 * i:6 + 3 * i])
                            for i, k in enumerate(["acc", "brier", "logloss", "ece"])])
    print("\nname frac metric A-B meandiff wins(A<B)/n p")
    for s in stats: print(*s[:5], f"{s[5]:+.4f}", f"{s[6]}/{s[7]}", f"{s[8]:.4f}")
    ps = np.array([s[8] for s in stats]); order = np.argsort(ps); nrej = 0
    for i, idx in enumerate(order):
        if ps[idx] <= 0.05 / (len(ps) - i): nrej += 1
        else: break
    print(f"\n{len(ps)} tests; unadjusted p<0.05: {(ps<.05).sum()}; minimum p {ps.min():.5f}; Holm (alpha=0.05) rejections: {nrej}")

def diag(reps=10):
    """Diagnostic: how often does each method output (near-)certain predictions, and how often are those wrong?
    breast_cancer, small-training regime only."""
    X, y = load_breast_cancer(return_X_y=True); K = 2; res = {m: [] for m in METHODS}
    for r in range(reps):
        P = {m: np.zeros((len(y), K)) for m in METHODS}
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, y):
            tr, _ = train_test_split(tr, train_size=0.25, stratify=y[tr], random_state=SEED + r)
            for m in METHODS:
                rf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
                clf = rf if m == "uncal" else CalibratedClassifierCV(rf, method=m, cv=5)
                P[m][te] = clf.fit(X[tr], y[tr]).predict_proba(X[te])
        for m in METHODS:
            sure = P[m].max(1) >= 1 - 1e-9; wrong = P[m].argmax(1) != y
            res[m].append((sure.mean(), (sure & wrong).sum(), wrong.sum()))
    for m in METHODS:
        a = np.array(res[m]); print(m, "share with top-label prob >= 1-1e-9: %.3f" % a[:, 0].mean(),
              "| misclassified at that certainty (mean per repeat): %.2f of %.1f errors" % (a[:, 1].mean(), a[:, 2].mean()))

CONTROLS = ["rf500", "foldens"]

def control(name, reps, only=None):
    """Ensemble controls (added after the main study; main results files are not touched).
    rf500   : one uncalibrated forest with 500 trees on the whole training set.
    foldens : average of five uncalibrated 100-tree forests, each trained on four fifths of the training set
              (the same inner folds CalibratedClassifierCV(cv=5) uses), i.e. the calibrated structure without a calibrator."""
    import os
    X, y = DATA[name](return_X_y=True); K = len(np.unique(y)); fn = f"results_control_{name}.json"
    out = json.load(open(fn)) if os.path.exists(fn) else {}
    t0 = time.time()
    for frac in FRACS:
        if only is not None and frac != only: continue
        out[str(frac)] = {m: {"acc": [], "brier": [], "logloss": [], "ece": []} for m in CONTROLS}
        for r in range(reps):
            P = {m: np.zeros((len(y), K)) for m in CONTROLS}
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, y):
                if frac < 1:
                    tr, _ = train_test_split(tr, train_size=frac, stratify=y[tr], random_state=SEED + r)
                P["rf500"][te] = RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1).fit(X[tr], y[tr]).predict_proba(X[te])
                acc = np.zeros((len(te), K))
                for a, b in StratifiedKFold(5).split(X[tr], y[tr]):
                    acc += RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1).fit(X[tr][a], y[tr][a]).predict_proba(X[te])
                P["foldens"][te] = acc / 5
            for m in CONTROLS:
                d = out[str(frac)][m]
                d["acc"].append(float((P[m].argmax(1) == y).mean())); d["brier"].append(brier(P[m], y))
                d["logloss"].append(float(log_loss(y, P[m], labels=np.arange(K)))); d["ece"].append(float(ece_top(P[m], y)))
    out.setdefault("meta", {})["seconds_" + str(only)] = round(time.time() - t0, 1)
    json.dump(out, open(fn, "w")); print(name, "control done", round(time.time() - t0, 1), "s")

def control_report():
    rows = []; print("dataset frac | metric: uncal / platt / isotonic / rf500 / foldens (means)")
    for name in DATA:
        R = json.load(open(f"results_{name}.json")); C = json.load(open(f"results_control_{name}.json"))
        for f in FRACS:
            line = []
            for k in ["acc", "brier", "logloss", "ece"]:
                v = [np.mean(R[str(f)][m][k]) for m in METHODS] + [np.mean(C[str(f)][m][k]) for m in CONTROLS]
                line.append(f"{k}: " + " / ".join(f"{x:.4f}" for x in v)); rows.append([name, f, k] + [float(x) for x in v])
            print(name, f, "|", " | ".join(line))
    print("\npaired differences (A - B), mean, repetitions with A lower, unadjusted Wilcoxon p")
    st = []
    for name in DATA:
        R = json.load(open(f"results_{name}.json")); C = json.load(open(f"results_control_{name}.json"))
        get = lambda f, m, k: np.array(R[str(f)][m][k] if m in R[str(f)] else C[str(f)][m][k])
        for f in FRACS:
            for k in ["brier", "logloss", "ece"]:
                for a, b in [("rf500", "uncal"), ("foldens", "uncal"), ("isotonic", "foldens"), ("sigmoid", "foldens"), ("isotonic", "rf500"), ("sigmoid", "rf500")]:
                    d = get(f, a, k) - get(f, b, k); p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                    st.append([name, f, k, a, b, float(d.mean()), int((d < 0).sum()), len(d), float(p)])
                    print(name, f, k, a, "-", b, f"{d.mean():+.4f}", f"{int((d<0).sum())}/{len(d)}", f"p={p:.3f}")
    json.dump({"rows": rows, "stats": st}, open("control_summary.json", "w"))

if __name__ == "__main__":
    if sys.argv[1] == "run": run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
    elif sys.argv[1] == "diag": diag()
    elif sys.argv[1] == "control": control(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10, float(sys.argv[4]) if len(sys.argv) > 4 else None)
    elif sys.argv[1] == "controlreport": control_report()
    else: report()
