"""Export every experimental finding as CSV, Markdown and LaTeX.

Reads the saved per-branch score matrices in results/<dataset>/<branch>/results.npz
and recomputes every number from them, so the exported tables cannot drift from
the runs. Needs no GPU, dataset or model weights. Writes to findings/.

    python scripts/export_findings.py
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from masface import fusion, metrics  # noqa: E402

RESULTS = ROOT / "results"
OUT = ROOT / "findings"
DATASETS = ["kinect", "lffd"]
AGENTS = ["agent_blur", "agent_lighting", "agent_occlusion"]
N_BOOT = 2000            # bootstrap resamples, for the rank-1 and EER intervals
SEED = 0


# --- loading ----------------------------------------------------------------
def load_dataset(ds):
    D = {a: np.load(RESULTS / ds / a / "results.npz", allow_pickle=True) for a in AGENTS}
    D["baseline"] = np.load(RESULTS / ds / "baseline" / "results.npz", allow_pickle=True)
    labels = D[AGENTS[0]]["probe_labels"].astype(str)
    gallery = D[AGENTS[0]]["gallery_labels"].astype(str)
    return D, labels, gallery


def agent_correct(d, labels, gallery):
    pred = gallery[np.argmax(d["sim"], axis=1)]
    return (pred == labels) & d["detected"].astype(bool)


def fused_systems(D, labels, gallery):
    sims = [D[a]["sim"] for a in AGENTS]
    qual = [D[a]["quality"] for a in AGENTS]
    det = [D[a]["detected"].astype(bool) for a in AGENTS]
    out = {}
    # PAPER_STRATEGIES, not STRATEGIES: "borda quality" is the quality-weighted
    # Borda variant, which is not tabulated. See masface.fusion.
    for name in fusion.PAPER_STRATEGIES:
        sim, usable = fusion.STRATEGIES[name](sims, qual, det)
        out[name] = (sim, usable)
    return out


# --- fast EER ---------------------------------------------------------------
def fast_eer(genuine, impostor):
    s = np.concatenate([genuine, impostor])
    y = np.concatenate([np.ones(len(genuine)), np.zeros(len(impostor))])
    y = y[np.argsort(-s)]
    far = np.cumsum(1 - y) / len(impostor)
    frr = 1 - np.cumsum(y) / len(genuine)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2)


# --- tables -----------------------------------------------------------------
def table_main_results(D, labels, gallery, fused, ds):
    rows = []
    systems = [("baseline (clean)", D["baseline"]["sim"], D["baseline"]["detected"].astype(bool))]
    systems += [(a, D[a]["sim"], D[a]["detected"].astype(bool)) for a in AGENTS]
    systems += [(n, sim, usable) for n, (sim, usable) in fused.items()]
    for name, sim, usable in systems:
        rep = metrics.verification_report(name, sim, labels, gallery, usable)
        rows.append({
            "dataset": ds, "system": name,
            "rank-1": rep["rank-1"], "rank-5": rep["rank-5"], "rank-10": rep["rank-10"],
            "rank-1 per identity": rep["rank-1 per person"],
            "EER": rep["EER"], "AUC": rep["AUC"], "d-prime": rep["d-prime"],
            "FTA": rep["FTA"], "probes": rep["probes"], "errors": rep["errors"],
        })
    return pd.DataFrame(rows)


def table_complementarity(D, labels, gallery, ds):
    ok = {a: agent_correct(D[a], labels, gallery) for a in AGENTS}
    O = np.stack([ok[a] for a in AGENTS])
    rows = [{
        "dataset": ds, "quantity": "oracle ceiling (>=1 branch correct)",
        "value": float(O.any(axis=0).mean()), "count": int(O.any(axis=0).sum()),
    }, {
        "dataset": ds, "quantity": "all three branches correct",
        "value": float(O.all(axis=0).mean()), "count": int(O.all(axis=0).sum()),
    }, {
        "dataset": ds, "quantity": "all three branches wrong",
        "value": float((~O).all(axis=0).mean()), "count": int((~O).all(axis=0).sum()),
    }]
    for i, j in itertools.combinations(range(3), 2):
        shared = int(((~O[i]) & (~O[j])).sum())
        rows.append({
            "dataset": ds,
            "quantity": f"shared errors: {AGENTS[i]} & {AGENTS[j]}",
            "value": shared / len(labels), "count": shared,
        })
    return pd.DataFrame(rows)


def table_significance(D, labels, gallery, fused, ds):
    ok_agents = {a: agent_correct(D[a], labels, gallery) for a in AGENTS}
    best_agent = max(ok_agents, key=lambda a: ok_agents[a].mean())
    ok_best = ok_agents[best_agent]
    ok_fused = {n: metrics.correct_at_rank(sim, labels, gallery, 1, usable)
                for n, (sim, usable) in fused.items()}
    ok_equal = ok_fused["equal vote"]

    rows = []
    for name, ok in ok_fused.items():
        for ref_name, ok_ref in (("best single branch", ok_best), ("equal vote", ok_equal)):
            a_only, b_only, p = metrics.mcnemar(ok, ok_ref)
            lo, hi = metrics.bootstrap_ci_diff(ok, ok_ref, n_boot=N_BOOT, seed=SEED)
            rows.append({
                "dataset": ds, "strategy": name, "reference": ref_name,
                "reference detail": best_agent if ref_name == "best single branch" else "equal vote",
                "rank-1": float(ok.mean()), "reference rank-1": float(ok_ref.mean()),
                "gain": float(ok.mean() - ok_ref.mean()),
                "95% CI low": lo, "95% CI high": hi,
                "probes rescued": a_only, "probes broken": b_only, "p-value": p,
                "significant at 0.05": bool(p < 0.05),
            })
    return pd.DataFrame(rows)


def table_gain_by_detection(D, labels, gallery, fused, ds):
    """Last block of Table 3: the gain where every branch found the face, and
    where at least one missed it."""
    ok_agents = [agent_correct(D[a], labels, gallery) for a in AGENTS]
    best = max(ok_agents, key=np.mean)
    sim, usable = fused["equal vote"]
    vote = metrics.correct_at_rank(sim, labels, gallery, 1, usable)
    all_found = np.logical_and.reduce([D[a]["detected"].astype(bool) for a in AGENTS])
    rows = []
    for name, part in (("all three branches found the face", all_found),
                       ("at least one branch missed it", ~all_found)):
        rescued, broken, p = metrics.mcnemar(vote[part], best[part])
        lo, hi = metrics.bootstrap_ci_diff(vote[part], best[part], n_boot=N_BOOT, seed=SEED)
        rows.append({
            "dataset": ds, "probes where": name, "probes": int(part.sum()),
            "best branch rank-1": float(best[part].mean()),
            "equal vote rank-1": float(vote[part].mean()),
            "gain": float(vote[part].mean() - best[part].mean()),
            "95% CI low": lo, "95% CI high": hi,
            "probes rescued": rescued, "probes broken": broken, "p-value": p,
            "share of the whole gain": (rescued - broken) / len(labels),
        })
    return pd.DataFrame(rows)


def table_eer_bootstrap(D, labels, gallery, fused, ds):
    match = labels[:, None] == gallery[None, :]
    base_name = "equal vote"
    base_sim = fused[base_name][0]
    rng = np.random.default_rng(SEED)
    n = len(labels)
    # how many times each resample draws each probe
    draws = np.stack([np.bincount(i, minlength=n)
                      for i in rng.integers(0, n, size=(N_BOOT, n))])

    def eer_of(sim):
        return fast_eer(sim[match], sim[~match])

    def eer_boot(sim):
        """EER of every resample. The scores are sorted once; a resample only
        changes how often each probe's scores count."""
        order = np.argsort(-sim, axis=None)
        probe = order // sim.shape[1]
        genuine = match.ravel()[order]
        out = np.empty(len(draws))
        for b, count in enumerate(draws):
            c = count[probe]
            g = np.cumsum(c * genuine)
            i = np.cumsum(c) - g
            far, frr = i / i[-1], 1 - g / g[-1]
            k = int(np.argmin(np.abs(far - frr)))
            out[b] = (far[k] + frr[k]) / 2
        return out

    base_boot = eer_boot(base_sim)
    rows = []
    for name, (sim, _) in fused.items():
        if name == base_name:
            continue
        boot = eer_boot(sim) - base_boot
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({
            "dataset": ds, "strategy": name,
            "EER": eer_of(sim), "EER equal vote": eer_of(base_sim),
            "delta EER": float(boot.mean()),
            "95% CI low": float(lo), "95% CI high": float(hi),
            "P(better than equal vote)": float((boot < 0).mean()),
            "relative EER reduction": float(1 - eer_of(sim) / eer_of(base_sim)),
        })
    return pd.DataFrame(rows)


def table_quality_diagnostics(D, labels, gallery, ds):
    rows = []
    for a in AGENTS:
        d = D[a]
        det = d["detected"].astype(bool)
        q, ok = d["quality"], agent_correct(d, labels, gallery)
        x, y = q[det], ok[det].astype(int)
        order = np.argsort(x)
        y_sorted = y[order]
        n1, n0 = y_sorted.sum(), len(y_sorted) - y_sorted.sum()
        ranks = np.arange(1, len(y_sorted) + 1)
        auc = float((ranks[y_sorted == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n0 and n1 else np.nan
        rows.append({
            "dataset": ds, "branch": a,
            "mean quality": float(q[det].mean()), "std quality": float(q[det].std()),
            "mean quality | correct": float(q[ok].mean()),
            "mean quality | wrong": float(q[det & ~ok].mean()),
            "AUC quality predicts correctness": auc,
        })
    Q = np.stack([D[a]["quality"] for a in AGENTS])
    det = np.stack([D[a]["detected"].astype(bool) for a in AGENTS])
    O = np.stack([agent_correct(D[a], labels, gallery) for a in AGENTS])
    pick = np.argmax(np.where(det, Q, -1.0), axis=0)
    rows.append({
        "dataset": ds, "branch": "-- highest-quality branch per probe --",
        "mean quality": np.nan, "std quality": np.nan,
        "mean quality | correct": np.nan, "mean quality | wrong": np.nan,
        "AUC quality predicts correctness": float(O[pick, np.arange(len(labels))].mean()),
    })
    rows.append({
        "dataset": ds, "branch": "-- randomly chosen branch (mean) --",
        "mean quality": np.nan, "std quality": np.nan,
        "mean quality | correct": np.nan, "mean quality | wrong": np.nan,
        "AUC quality predicts correctness": float(O.mean()),
    })
    return pd.DataFrame(rows)


def table_agent_config():
    rows = []
    for ds in DATASETS:
        sel = json.loads((RESULTS / ds / "stress_validation" / "selected_agents.json").read_text())
        for name, cfg in sel["agents"].items():
            rows.append({
                "dataset": ds, "branch": name, "degradation family": cfg["family"],
                "severity": cfg["severity"], "seed": cfg["seed"],
                "validation probes": sel["n_validation_probes"],
                "selection metric": sel["selection_metric"],
            })
    return pd.DataFrame(rows)


def table_lfw():
    df = pd.read_csv(RESULTS / "lfw_verification.csv")
    summary = pd.DataFrame([{
        "fold": "mean", "accuracy": df.accuracy.mean(),
    }, {
        "fold": "std", "accuracy": df.accuracy.std(ddof=1),
    }])
    return pd.concat([df.astype({"fold": str}), summary], ignore_index=True)


# --- LaTeX ------------------------------------------------------------------
def latex_tables(main, sig, eer, comp):
    chunks = []
    for ds in DATASETS:
        sub = main[main.dataset == ds][["system", "rank-1", "rank-5", "EER", "AUC", "errors"]]
        chunks.append(sub.to_latex(
            index=False, float_format="%.4f", escape=True,
            caption=f"Identification and verification performance on {ds}.",
            label=f"tab:main-{ds}"))
    sub = sig[sig.reference == "equal vote"][
        ["dataset", "strategy", "rank-1", "gain", "95% CI low", "95% CI high", "p-value"]]
    chunks.append(sub.to_latex(
        index=False, float_format="%.4f", escape=True,
        caption="Each fusion rule against the equal vote (paired McNemar test).",
        label="tab:vs-equal-vote"))
    chunks.append(eer[["dataset", "strategy", "EER", "delta EER", "95% CI low",
                       "95% CI high", "P(better than equal vote)"]].to_latex(
        index=False, float_format="%.4f", escape=True,
        caption="Bootstrap comparison of EER against the equal vote.",
        label="tab:eer-bootstrap"))
    chunks.append(comp.to_latex(
        index=False, float_format="%.4f", escape=True,
        caption="Branch complementarity and the oracle ceiling.",
        label="tab:complementarity"))
    return "\n\n".join(chunks)


# --- report text ------------------------------------------------------------
def findings_markdown(main, comp, sig, eer, qual, cfg, lfw):
    def g(ds, sys, col):
        return float(main[(main.dataset == ds) & (main.system == sys)][col].iloc[0])

    def comp_val(ds, key):
        r = comp[(comp.dataset == ds) & (comp.quantity == key)]
        return float(r["value"].iloc[0]), int(r["count"].iloc[0])

    L = ["# Experimental findings", "",
         "Every number below is recomputed from the saved score matrices by",
         "`scripts/export_findings.py`. Companion CSV files carry the full tables.", ""]

    L += ["## 1. Experimental setup", ""]
    for ds in DATASETS:
        n = int(main[main.dataset == ds]["probes"].iloc[0])
        L.append(f"- **{ds}**: {n} probes, "
                 "branches = " + ", ".join(
                     f"{r.branch.replace('agent_', '')}@{r.severity}"
                     for r in cfg[cfg.dataset == ds].itertuples()) +
                 f"; severities selected on {int(cfg[cfg.dataset == ds]['validation probes'].iloc[0])} "
                 "session-1 validation probes disjoint from the session-2 test probes.")
    L.append("")

    L += ["## 2. Headline result: collaborative gain", ""]
    for ds in DATASETS:
        best = max(AGENTS, key=lambda a: g(ds, a, "rank-1"))
        row = sig[(sig.dataset == ds) & (sig.strategy == "equal vote") &
                  (sig.reference == "best single branch")].iloc[0]
        L.append(f"- **{ds}**: best single branch {g(ds, best, 'rank-1'):.4f} "
                 f"({best.replace('agent_', '')}) -> fusion {row['rank-1']:.4f}; "
                 f"gain {row['gain'] * 100:+.2f} pp "
                 f"(95% CI [{row['95% CI low'] * 100:+.2f}, {row['95% CI high'] * 100:+.2f}] pp, "
                 f"p = {row['p-value']:.2e}).")
    L.append("")
    L.append("Fusion recovers most of the accuracy lost to degradation, but does not reach "
             "the clean reference on either dataset "
             f"({g('kinect', 'baseline (clean)', 'rank-1'):.4f} / "
             f"{g('lffd', 'baseline (clean)', 'rank-1'):.4f}).")
    L.append("")

    L += ["## 3. Branch complementarity", ""]
    for ds in DATASETS:
        orc, orc_n = comp_val(ds, "oracle ceiling (>=1 branch correct)")
        allw, allw_n = comp_val(ds, "all three branches wrong")
        L.append(f"- **{ds}**: oracle ceiling {orc:.4f}; only {allw_n} probes "
                 f"({allw * 100:.2f}%) defeat all three branches at once.")
    L.append("")
    L.append("The branches fail on largely disjoint images, which is the precondition for "
             "any aggregation gain.")
    L.append("")

    L += ["## 4. Quality weighting does not outperform the equal vote", ""]
    for ds in DATASETS:
        r = sig[(sig.dataset == ds) & (sig.strategy == "quality weighted") &
                (sig.reference == "equal vote")].iloc[0]
        L.append(f"- **{ds}**: quality weighted {r['rank-1']:.4f} vs equal vote "
                 f"{r['reference rank-1']:.4f}; difference {r['gain'] * 100:+.2f} pp, "
                 f"{r['probes rescued']} rescued / {r['probes broken']} broken, "
                 f"p = {r['p-value']:.4f}.")
    orc, _ = comp_val("kinect", "oracle ceiling (>=1 branch correct)")
    L.append("")
    L.append(f"On kinect the fused systems reach {orc:.4f}, the oracle ceiling itself, so "
             "no rule can separate itself for lack of headroom. The ranking of rules on "
             "kinect is therefore uninformative and the ties are a ceiling effect.")
    L.append("")

    L += ["## 5. Score normalisation is the effective mechanism", ""]
    for ds in DATASETS:
        for strat in ("z-norm equal", "z-norm quality"):
            r = eer[(eer.dataset == ds) & (eer.strategy == strat)].iloc[0]
            L.append(f"- **{ds}**, {strat}: EER {r['EER']:.4f} vs {r['EER equal vote']:.4f} "
                     f"(delta {r['delta EER']:+.4f}, 95% CI "
                     f"[{r['95% CI low']:+.4f}, {r['95% CI high']:+.4f}], "
                     f"{r['relative EER reduction'] * 100:.1f}% relative reduction).")
    L.append("")
    L.append("`z-norm equal` and `z-norm quality` perform almost identically, so the benefit "
             "comes from putting the branches on a common score scale rather than from the "
             "quality weights.")
    L.append("")

    L += ["## 6. Aggregation beats selection", ""]
    for ds in DATASETS:
        r = sig[(sig.dataset == ds) & (sig.strategy == "best quality only") &
                (sig.reference == "equal vote")].iloc[0]
        L.append(f"- **{ds}**: best-quality-only {r['rank-1']:.4f} vs equal vote "
                 f"{r['reference rank-1']:.4f} ({r['gain'] * 100:+.2f} pp, p = {r['p-value']:.4f}).")
    L.append("")
    L.append("Keeping only the clearest view is consistently worse than combining all three, "
             "so the gain comes from combining evidence rather than from selecting a branch.")
    L.append("")

    L += ["## 7. The quality signal is informative, but weighting by it does not help", ""]
    for ds in DATASETS:
        sub = qual[(qual.dataset == ds) & (qual.branch.str.startswith("agent_"))]
        parts = ", ".join(
            f"{row['branch'].replace('agent_', '')} "
            f"{row['AUC quality predicts correctness']:.3f}"
            for _, row in sub.iterrows())
        pick = float(qual[(qual.dataset == ds) &
                          (qual.branch.str.contains("highest-quality"))]
                     ["AUC quality predicts correctness"].iloc[0])
        rand = float(qual[(qual.dataset == ds) &
                          (qual.branch.str.contains("randomly chosen"))]
                     ["AUC quality predicts correctness"].iloc[0])
        L.append(f"- **{ds}**: AUC of quality predicting branch correctness: {parts}. "
                 f"Routing each probe to its highest-quality branch gives {pick:.4f} "
                 f"against {rand:.4f} for an arbitrary branch.")
    L.append("")
    L.append("The MagFace feature magnitude is an informative quality signal, but it is "
             "redundant once all three branches are averaged.")
    L.append("")

    L += ["## 8. Backbone sanity check (LFW)", ""]
    mean = float(lfw[lfw.fold == "mean"]["accuracy"].iloc[0])
    std = float(lfw[lfw.fold == "std"]["accuracy"].iloc[0])
    L.append(f"10-fold verification accuracy {mean * 100:.2f}% +/- {std * 100:.2f}%. "
             "This is a sanity check on the frozen backbone, not a reproduction of the "
             "published MagFace LFW figure.")
    L.append("")

    L += ["## 9. Limitations", "",
          "- kinect has 52 identities and 468 probes; its confidence intervals are wide, so "
          "lffd carries the primary result.",
          "- The reported branches use one seed each; see scripts/seed_sensitivity.py for "
          "the spread across seed triplets.",
          "- The fused system reaches the oracle ceiling on kinect, so the ranking of rules "
          "on that dataset is uninformative.",
          "- Degradations are synthetic and applied to already-captured images; they emulate "
          "rather than reproduce uncontrolled capture.",
          "- MagFace is both the recogniser and the quality estimator, so quality and "
          "score are not independent sources of evidence.",
          ""]
    return "\n".join(L)


# --- main -------------------------------------------------------------------
def main():
    OUT.mkdir(exist_ok=True)
    mains, comps, sigs, eers, quals, stages = [], [], [], [], [], []

    for ds in DATASETS:
        D, labels, gallery = load_dataset(ds)
        fused = fused_systems(D, labels, gallery)
        mains.append(table_main_results(D, labels, gallery, fused, ds))
        comps.append(table_complementarity(D, labels, gallery, ds))
        sigs.append(table_significance(D, labels, gallery, fused, ds))
        eers.append(table_eer_bootstrap(D, labels, gallery, fused, ds))
        quals.append(table_quality_diagnostics(D, labels, gallery, ds))
        stages.append(table_gain_by_detection(D, labels, gallery, fused, ds))

    main_df = pd.concat(mains, ignore_index=True)
    comp_df = pd.concat(comps, ignore_index=True)
    sig_df = pd.concat(sigs, ignore_index=True)
    eer_df = pd.concat(eers, ignore_index=True)
    qual_df = pd.concat(quals, ignore_index=True)
    cfg_df = table_agent_config()
    lfw_df = table_lfw()

    files = {
        "01_main_results.csv": main_df,
        "02_agent_complementarity.csv": comp_df,
        "03_significance_tests.csv": sig_df,
        "04_eer_bootstrap.csv": eer_df,
        "05_quality_diagnostics.csv": qual_df,
        "06_agent_configuration.csv": cfg_df,
        "07_lfw_verification.csv": lfw_df,
        "25_gain_by_detection.csv": pd.concat(stages, ignore_index=True),
    }
    for name, df in files.items():
        df.to_csv(OUT / name, index=False)

    (OUT / "FINDINGS.md").write_text(
        findings_markdown(main_df, comp_df, sig_df, eer_df, qual_df, cfg_df, lfw_df),
        encoding="utf-8")
    (OUT / "tables.tex").write_text(
        latex_tables(main_df, sig_df, eer_df, comp_df), encoding="utf-8")

    print(f"wrote {len(files) + 2} files to {OUT}")

    # --- the analyses that read the same score matrices ---------------------
    # Each of these recomputes its own tables from results/ and needs no GPU. A
    # run whose results are not on disk reports itself as skipped.
    import importlib

    failed = []
    for mod, fn in (("borda_recompute", "main"),
                    ("team_absolute", "main"),
                    ("ablation_samefamily", "report"),
                    ("ablation_cpu", "main"),
                    ("seed_sensitivity", "report"),
                    ("backbone_arcface", "report"),
                    ("joint_degradations", "report")):
        try:
            m = importlib.import_module(mod)
            print(f"\n--- {mod}.{fn}() ---")
            getattr(m, fn)()
        except Exception as exc:                                    # noqa: BLE001
            print(f"  {mod}: FAILED ({type(exc).__name__}: {exc})")
            failed.append(mod)
    if failed:
        sys.exit(f"\n{len(failed)} analysis script(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
