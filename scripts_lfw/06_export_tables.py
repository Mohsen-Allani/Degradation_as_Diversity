"""Step 6 — the report tables, as CSV and LaTeX.

    python scripts_lfw/06_export_tables.py
    python scripts_lfw/06_export_tables.py --datasets lfw_id

Writes to findings/report/ so nothing in findings/ is overwritten:

  T1_protocol.csv        identities, gallery, probes, enrolment rule per dataset
  T2_single_systems.csv  baseline and each branch, per dataset
  T3_fusion.csv          every strategy, per dataset, with gain over best branch
  T4_significance.csv    McNemar and bootstrap CI against the best branch
  tables.tex             the same four as LaTeX (booktabs)
"""

import argparse

import pandas as pd

from _common import ROOT, use, BRANCHES, BRANCH_SHORT, DS_TITLE

OUTDIR = ROOT / "findings" / "report"


def collect(name):
    config = use(name)
    from masface import fusion, metrics, results

    base, _ = results.load_agent_results("baseline")
    runs = {a: results.load_agent_results(a)[0] for a in BRANCHES}
    probe_labels, labels = base["probe_labels"], list(base["gallery_labels"])
    sims = [runs[a]["sim"] for a in BRANCHES]
    quals = [runs[a]["quality"] for a in BRANCHES]
    dets = [runs[a]["detected"].astype(bool) for a in BRANCHES]

    OK, singles = {}, []
    for nm, sim, det in [("clean baseline", base["sim"], base["detected"].astype(bool))] + \
                        [(BRANCH_SHORT[a], sims[i], dets[i]) for i, a in enumerate(BRANCHES)]:
        s, c = metrics.evaluate(nm, sim, probe_labels, labels, usable=det)
        OK[nm] = c["ok1"]
        singles.append({"dataset": DS_TITLE[name], "system": nm,
                        "detection rate": float(det.mean()), "rank-1": s["rank-1"],
                        "rank-5": s["rank-5"], "rank-1 per person": s["rank-1 per person"],
                        "EER": s["EER"], "errors": s["errors"]})

    branch_keys = [BRANCH_SHORT[a] for a in BRANCHES]
    best_key = max(branch_keys, key=lambda k: OK[k].mean())
    best_r1 = float(OK[best_key].mean())
    oracle = fusion.oracle_ceiling([OK[k] for k in branch_keys])

    fus, sig = [], []
    for nm in fusion.PAPER_STRATEGIES:
        fn = fusion.STRATEGIES[nm]
        fsim, usable = fn(sims, quals, dets)
        s, c = metrics.evaluate(nm, fsim, probe_labels, labels, usable=usable)
        ok = c["ok1"]
        fus.append({"dataset": DS_TITLE[name], "strategy": nm, "rank-1": s["rank-1"],
                    "rank-5": s["rank-5"], "EER": s["EER"],
                    "gain vs best branch": s["rank-1"] - best_r1,
                    "oracle": oracle})
        a_only, b_only, p = metrics.mcnemar(OK[best_key], ok)
        lo, hi = metrics.bootstrap_ci_diff(ok, OK[best_key])
        sig.append({"dataset": DS_TITLE[name], "strategy": nm,
                    "gain": float(ok.mean()) - best_r1, "95% CI low": lo, "95% CI high": hi,
                    "rescued": b_only, "broken": a_only, "p-value": p,
                    "verdict": "real gain" if (p < 0.05 and lo > 0) else
                               ("real loss" if (p < 0.05 and hi < 0) else "noise")})

    split_path = config.ARTIFACTS_DIR / "split.csv"
    proto = {}
    if split_path.exists():
        sp = pd.read_csv(split_path, dtype={"identity": str, "role": str})
        g, p_ = sp[sp.role == "gallery"], sp[sp.role == "probe"]
        proto = {"dataset": DS_TITLE[name], "identities": sp.identity.nunique(),
                 "gallery images": len(g), "probe images": len(p_),
                 "probes per identity": round(len(p_) / max(1, sp.identity.nunique()), 2),
                 "enrolment": "1 image per identity",
                 "best branch": best_key, "oracle ceiling": oracle}
    return proto, singles, fus, sig


def to_latex(df, caption, label, float_fmt="%.4f"):
    body = df.to_latex(index=False, escape=True, float_format=float_fmt,
                       column_format="l" + "r" * (df.shape[1] - 1))
    return (f"\\begin{{table}}[t]\n\\centering\n\\caption{{{caption}}}\n"
            f"\\label{{{label}}}\n{body}\\end{{table}}\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["kinect", "lffd", "lfw_id"])
    args = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)

    protos, singles, fus, sig = [], [], [], []
    for name in args.datasets:
        try:
            p, s, f, g = collect(name)
        except FileNotFoundError as e:
            print(f"skipping {name}: {e}")
            continue
        if p:
            protos.append(p)
        singles += s
        fus += f
        sig += g
        print(f"collected {name}")

    T1, T2 = pd.DataFrame(protos), pd.DataFrame(singles)
    T3, T4 = pd.DataFrame(fus), pd.DataFrame(sig)
    for nm, df in (("T1_protocol", T1), ("T2_single_systems", T2),
                   ("T3_fusion", T3), ("T4_significance", T4)):
        df.to_csv(OUTDIR / f"{nm}.csv", index=False)

    tex = (to_latex(T1, "Evaluation protocol per benchmark.", "tab:protocol") +
           to_latex(T2, "Clean baseline and each degraded branch alone.", "tab:singles") +
           to_latex(T3, "Score-level fusion strategies.", "tab:fusion") +
           to_latex(T4, "Significance against the best single branch.", "tab:significance"))
    (OUTDIR / "tables.tex").write_text(tex, encoding="utf-8")

    print(f"\ntables in {OUTDIR.relative_to(ROOT)}")
    if not T2.empty:
        print(T2.to_string(index=False))


if __name__ == "__main__":
    main()
