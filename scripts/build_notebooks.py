"""Regenerate notebooks 01-05, 10 and 11 from one shared skeleton.

Every notebook walks the same six steps in the same order with the same display
grammar, so a reader who follows one can follow all five. Run from anywhere:

    python scripts/build_notebooks.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB = ROOT / "notebooks"
NB.mkdir(exist_ok=True)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text):
    lines = text.strip("\n").split("\n")
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def write(name, cells):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    (NB / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", name, f"({len(cells)} cells)")


# ---------------------------------------------------------------------------
SETUP = """
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # duplicate OpenMP runtimes (Windows)
os.environ.setdefault("MASFACE_NUM_THREADS", "0")       # 0 = auto (half the cores)

DATASET = os.environ.get("MASFACE_DATASET", "kinect")   # "kinect" | "lffd"

import sys, pathlib, warnings
ROOT = pathlib.Path.cwd()
while not (ROOT / "masface").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, cv2
from masface import (calibration, config, data, degradation, metrics, pipeline,
                     quality, report, results, runtime)
from masface.detection import Detector
from masface.recognition import MagFaceEmbedder

config.set_dataset(DATASET)
report.setup()
print(f"dataset: {config.DATASET}   branch severities: {config.AGENTS_SOURCE}")
runtime.gpu_report("GPU before loading models")
detector, embedder = Detector(), MagFaceEmbedder()
runtime.gpu_report("GPU after loading models")
"""

AGENT_STEPS = """
report.step(2, "Finding the face",
            "A detector locates the face in the frame and straightens it to a fixed 112x112 crop. "
            "If the degradation hides the face well enough that nothing is found, that is recorded "
            "as a failure — not skipped.")

aligned, detected, det_scores = pipeline.run_detection(
    detector, probes, degrade=degrade, desc=f"{AGENT} detect")

report.cards({
    "probes": len(probes),
    "face found": (f"{detected.mean():.1%}", f"{(~detected).sum()} misses"),
    "avg detector confidence": float(det_scores[detected].mean()),
})
report.strip([c for c in aligned if c is not None][:8],
             heading="What the branch actually hands to the recogniser",
             caption_text="Straightened 112x112 crops. The degradation survives alignment — that is the point.")
report.note("A miss here is a genuine result: under these viewing conditions this branch simply "
            "cannot see a face. Every miss is counted as a wrong answer in the scores below, and "
            "it is exactly the situation the other two branches exist to cover.")
"""


def embed_step(quality_source):
    return f"""
report.step(3, "Turning each face into numbers",
            "MagFace converts a crop into 512 numbers describing the person. The *length* of that "
            "vector is a free by-product that tracks how usable the face was, so it doubles as a "
            "quality score — no second network needed.")

emb, norm = pipeline.embed_frame(embedder, aligned, detected, desc=f"{{AGENT}} embed")
{quality_source}

shown = [i for i, d in enumerate(detected) if d][:6]
report.embedding_panel([aligned[i] for i in shown], [emb[i] for i in shown], [norm[i] for i in shown],
                       heading="One face, one row of 512 numbers",
                       caption_text="Red and blue are positive and negative values. Two photos of the "
                                    "same person produce two similar rows; two different people do not.")
report.cards({{
    "avg vector length": float(norm[detected].mean()),
    "avg quality score": float(q[detected].mean()),
    "lowest 5% quality": float(np.percentile(q[detected], 5)),
}})
report.note("A shorter vector means a less usable face. The quality score is that length rescaled "
            "to a 0-1 range, and it is what decides how loudly this branch gets to vote later.")
"""


MATCH_STEP = """
report.step(4, "Matching against the enrolled identities",
            "Each enrolled person has one reference vector built from their clean photo. A probe is "
            "compared to all of them; the closest one is the system's answer.")

templates = pipeline.load_or_build_templates(detector, embedder, split, labels)
sim = emb @ templates.T
sim[~detected] = -1.0        # never detected -> can never match

guess = np.array(labels)[sim.argmax(1)]
report.cards({
    "enrolled people": len(labels),
    "answers produced": int(detected.sum()),
    "top guess correct": float(((guess == probe_labels) & detected).mean()),
})
report.note("Similarity runs from -1 to 1. The reference vectors come from clean images only: "
            "enrolment happens under controlled conditions, and it is the live probe that is degraded.")
"""

RESULT_STEP = """
report.step(5, "Results")

summary, curves = metrics.evaluate(AGENT, sim, probe_labels, labels, usable=detected)
report.cards({
    "Correct first guess": summary["rank-1"],
    "Correct in top 5": summary["rank-5"],
    "Equal-error rate": summary["EER"],
    "Wrong answers": (summary["errors"], f"of {len(probes)} probes"),
})
report.curves(curves["cmc"], curves["roc"], curves["eer"], quality=q[detected],
              heading=f"{AGENT} — full result panel")
report.note("<b>Correct first guess</b> is how often the very first name the system gives is right. "
            "<b>Top 5</b> allows the right name anywhere in the five best guesses. "
            "<b>Equal-error rate</b> is the single number for the accept/reject decision: the point "
            "where letting in a stranger and turning away the right person happen equally often — "
            "lower is better. Every probe is counted, including the ones where no face was found.")
"""



def metric_sheet_step(system_expr):
    return f"""
report.step("5b", "The full metric sheet",
            "Rank-1 answers one question: is the first name right? These are the rest — how the "
            "system behaves when it has to accept or reject rather than rank.")

rep = metrics.verification_report({system_expr}, sim, probe_labels, labels, usable=detected)
report.metric_sheet(rep, heading=f"{{rep['system']}} — verification behaviour")
report.note(
    "<b>FAR</b> (false accept rate) — how often a stranger is let in. "
    "<b>FRR</b> (false reject rate) — how often the right person is turned away. "
    "The two trade off against each other: raise the threshold and FAR falls while FRR rises. "
    "<b>EER</b> is the single point where they are equal, quoted as one number for the whole "
    "system. <b>TAR at a fixed FAR</b> is the way deployments actually specify a requirement — "
    "'at most one stranger in a hundred accepted, how many genuine users get in?' "
    "<b>d-prime</b> measures how far apart the two score clouds sit; bigger is cleaner. "
    "<b>Failure to acquire</b> is the share of probes where no face was found at all — reported "
    "on its own so a detector problem is never mistaken for a recogniser problem.")
"""

def save_step(extra):
    return f"""
report.step(6, "Saved for the fusion stage")

results.save_agent_results(
    AGENT,
    probe_ids=probes.sample_id.to_numpy(),
    probe_labels=probe_labels,
    gallery_labels=np.array(labels),
    detected=detected,
    quality=q,
    norm=norm,
    sim=sim,
    extra={extra},
)
report.table(pd.DataFrame([summary]), caption_text=f"results/{{config.DATASET}}/{{AGENT}}/")
report.note("Notebook 05 loads this file alongside the other two branches and combines them.")
"""


# ---------------------------------------------------------------------------
# 01 — baseline
# ---------------------------------------------------------------------------
cells_01 = [
    md("# 01 — Clean reference\n\n"
       "Builds the dataset split, the reference identity templates and the quality scale that every "
       "other notebook reuses, and measures the score the multi-branch system has to beat."),
    md("## Setup"),
    code(SETUP + """
report.title("01 — Clean reference",
             "Sets up the experiment and measures the reference score. "
             "One camera, no degradation, ideal conditions.")
config.device_report()"""),

    md("## Step 1 — What we are looking at"),
    code("""
report.step(1, "What we are looking at",
            "One face database recorded under controlled variations. Each person was recorded twice: "
            "the first session enrols them, the second session is used to test.")

split = data.build_dataset_split()
from masface import imagecache
imagecache.build_cache(split)
split = imagecache.redirect_split(split)
data.save_split(split)

gallery = split[split.role == "gallery"].reset_index(drop=True)
probes  = split[split.role == "probe"].reset_index(drop=True)
labels  = data.gallery_label_order(split)
probe_labels = probes.identity.to_numpy()

report.cards({
    "people enrolled": len(labels),
    "enrolment photos": len(gallery),
    "test photos": len(probes),
    "sources": split.source.nunique() if "source" in split else 1,
})
overview = (split.groupby(["source", "role"]).size().unstack(fill_value=0)
            .rename(columns={"gallery": "enrolment photos", "probe": "test photos"})
            .reset_index()) if "source" in split else pd.DataFrame()
if len(overview):
    overview["people"] = [split[split.source == s].identity.nunique() for s in overview.source]
    report.table(overview, caption_text="Composition of the benchmark")
report.note("<b>Enrolment</b> is the one clean, frontal, neutral photo the system stores for each "
            "person — like the photo on an ID card. <b>Test photos</b> are everything else that "
            "person did in the second session: smiling, turned away, hidden behind a hand. The "
            "system never sees a test photo during enrolment.")"""),

    code("""
variants = data.one_per_variation(split, role="probe")
sources = sorted(variants.source.unique()) if "source" in variants else [config.DATASET]

for src in sources:
    sel = variants[variants.source == src] if "source" in variants else variants
    imgs, caps = [], []
    for _, r in sel.iterrows():
        im = cv2.imread(r.path)
        if im is not None:
            imgs.append(cv2.resize(im, (160, 160)))
            caps.append(r.variation)
    report.strip(imgs, caps, per_row=10,
                 heading=f"Natural variations recorded in {src}  ({len(imgs)} of them)")
report.note("Every tile is a different person, so the figure is about the <i>variation</i> rather "
            "than about one individual. These are the difficulties the database itself provides — "
            "expression, pose, real occlusions, lighting. The branches will add camera-side "
            "degradations on top of these.")"""),

    md("## Step 2 — Finding the face"),
    code("""
report.step(2, "Finding the face",
            "A detector locates the face in each frame and straightens it to a fixed 112x112 crop, "
            "so that every face reaches the recogniser at the same scale and angle.")

gal_aligned, gal_detected, _ = pipeline.run_detection(detector, gallery, desc="enrolment detect")
aligned, detected, det_scores = pipeline.run_detection(detector, probes, desc="probe detect")

report.cards({
    "enrolment faces found": f"{gal_detected.mean():.1%}",
    "test faces found": f"{detected.mean():.1%}",
    "misses": int((~detected).sum()),
})
report.strip([c for c in aligned if c is not None][:8],
             heading="Before and after straightening — what the recogniser receives")
report.note("Alignment is what makes two photos of the same person comparable at all. On clean "
            "images this stage almost never fails; it is the stage the degraded branches will "
            "struggle with in notebooks 02-04.")"""),

    md("## Step 3 — Turning each face into numbers"),
    code("""
report.step(3, "Turning each face into numbers",
            "MagFace turns a crop into 512 numbers that describe the person rather than the photo. "
            "The length of that vector tracks how usable the face was, so it also serves as the "
            "quality score used later for weighting.")

gal_emb, gal_norm = pipeline.embed_frame(embedder, gal_aligned, gal_detected, desc="enrolment embed")
emb, norm = pipeline.embed_frame(embedder, aligned, detected, desc="probe embed")

shown = [i for i, d in enumerate(detected) if d][:6]
report.embedding_panel([aligned[i] for i in shown], [emb[i] for i in shown], [norm[i] for i in shown],
                       heading="One face, one row of 512 numbers")
report.note("Two photos of the same person give two similar rows. Recognition is then just a "
            "question of which stored row this new row is closest to.")"""),

    code("""
report.step("3b", "Setting the quality scale",
            "The quality score has to be meaningful on degraded faces, not just clean ones, so it "
            "is calibrated on both — using session-1 data only, before the test split is read.")

norms_s1, cal_meta = calibration.collect_session1_norms(detector, embedder)
calib, clean_only = calibration.fit(norms_s1)

report.cards({"clean gallery faces": cal_meta["n_gallery"],
              "validation probes per branch": cal_meta["n_validation_probes"],
              "centre": round(calib.center, 3),
              "slope": round(calib.scale, 3)},
             "Fitted on session-1 magnitudes: the clean gallery plus the validation probes "
             "degraded by each branch at its selected severity and seed.")
report.table(calibration.diagnostics(norms_s1, calib, clean_only),
             caption_text="Measured on session-1 data only",
             pct=("floor share (degraded)", "floor share (pooled)"))
report.note("A calibrator fitted on clean faces alone pins most degraded probes to the minimum "
            "score, so the quality weights become a constant and the weighting mechanism does "
            "nothing. Fitting on both distributions restores the range. Both pools are "
            "session-1: the gallery images that enrol each identity, and the validation probes "
            "(every <i>other</i> session-1 variation) degraded by the three branches. The test "
            "probes are not read here &mdash; that is what lets the paper say the calibrator is "
            "frozen before the test set is touched.")

q = calib.transform(norm); q[~detected] = 0.0"""),

    md("## Step 4 — Matching against the enrolled identities"),
    code("""
report.step(4, "Matching against the enrolled identities",
            "Each person's enrolment photos are averaged into one reference vector. A test photo is "
            "compared against all of them and the closest is the answer.")

templates = pipeline.build_templates(gallery, gal_emb, gal_detected, labels)
pipeline.save_templates(templates, labels)

sim = emb @ templates.T
sim[~detected] = -1.0
guess = np.array(labels)[sim.argmax(1)]

report.cards({
    "enrolled people": len(labels),
    "reference vectors": templates.shape[0],
    "top guess correct": float(((guess == probe_labels) & detected).mean()),
})
report.note("These reference vectors are built once, from clean images, and reused unchanged by "
            "every branch. Enrolment is controlled; only the live probe is degraded. That keeps the "
            "three branches comparable — they differ in what they see, nothing else.")"""),

    md("## Step 5 — Results"),
    code("""
report.step(5, "Results", "The reference score. Every later number is read against this one.")

summary, curves = metrics.evaluate("baseline (clean)", sim, probe_labels, labels, usable=detected)
report.cards({
    "Correct first guess": summary["rank-1"],
    "Correct in top 5": summary["rank-5"],
    "Equal-error rate": summary["EER"],
    "Wrong answers": (summary["errors"], f"of {len(probes)} probes"),
})
report.curves(curves["cmc"], curves["roc"], curves["eer"], quality=q[detected],
              heading="Clean reference — full result panel")
report.note("<b>Correct first guess</b>: how often the first name offered is right. "
            "<b>Top 5</b>: the right name is somewhere in the five best guesses. "
            "<b>Equal-error rate</b>: the accept/reject quality of the system, at the threshold "
            "where letting a stranger in and turning away the right person are equally likely — "
            "lower is better.")

if "source" in probes:
    by_src = pd.DataFrame([{
        "source": s,
        "test photos": int((probes.source == s).sum()),
        "correct first guess": float(curves["ok1"][(probes.source == s).to_numpy()].mean()),
    } for s in sorted(probes.source.unique())])
    report.table(by_src, caption_text="Broken down by database")"""),

    md("## Step 5b — The full metric sheet"),
    code(metric_sheet_step('"baseline (clean)"')),

    md("## Step 6 — Saved for the fusion stage"),
    code("""
report.step(6, "Saved for the fusion stage")

results.save_agent_results(
    "baseline",
    probe_ids=probes.sample_id.to_numpy(),
    probe_labels=probe_labels,
    gallery_labels=np.array(labels),
    detected=detected, quality=q, norm=norm, sim=sim,
    extra={"rank1": summary["rank-1"], "rank5": summary["rank-5"],
           "eer": summary["EER"], "auc": summary["AUC"]},
)
report.table(pd.DataFrame([summary]), caption_text=f"results/{config.DATASET}/baseline/")
report.note("Also saved: the gallery/probe split, the reference vectors and the quality scale. "
            "Notebooks 02-04 load all three unchanged, which is what makes the branches comparable.")"""),
]
write("01_baseline_clean.ipynb", cells_01)


# ---------------------------------------------------------------------------
# 02-04 — the three branches
# ---------------------------------------------------------------------------
AGENT_NB = [
    ("02_agent_blur.ipynb", "agent_blur", "02 — Branch 1: blur",
     "This branch's camera cannot focus. Fine detail — skin texture, eye shape, the exact line of "
     "the mouth — is smeared away, while the overall shape of the face survives.",
     "camera_blur"),
    ("03_agent_lighting.ipynb", "agent_lighting", "03 — Branch 2: lighting and sensor noise",
     "This branch is pointed into harsh light or working in near darkness, and its sensor is grainy. "
     "Contrast is crushed and speckle is added on top.",
     "lighting"),
    ("04_agent_occlusion.ipynb", "agent_occlusion", "04 — Branch 3: occlusion",
     "This branch's view is partly blocked — a hand, a mask, a hat brim. One region of the face is "
     "gone completely while the rest stays perfectly sharp.",
     "occlusion"),
]

for fname, branch, title, blurb, _ in AGENT_NB:
    n = fname[:2]
    cells = [
        md(f"# {title}\n\n{blurb}\n\n"
           "Loads the split, the reference vectors and the quality scale from notebook 01 unchanged."),
        md("## Setup"),
        code(SETUP + f"""
AGENT = "{branch}"
spec  = config.AGENTS[AGENT]
degrade = degradation.agent_degrader(AGENT)

report.title("{title}", "{blurb}")"""),

        md("## Step 1 — What this branch sees"),
        code("""
report.step(1, "What this branch sees",
            "The degradation is applied to the whole frame before anything else happens, exactly as "
            "a real camera would deliver it. Nothing downstream knows the image was altered.")

split  = data.load_split()
calib  = quality.QualityCalibrator.load()
labels = data.gallery_label_order(split)
probes = split[split.role == "probe"].reset_index(drop=True)
probe_labels = probes.identity.to_numpy()

report.cards({
    "problem": degradation.FAMILY_TEXT[spec["family"]],
    "strength": (f'{spec["severity"]:.2f}', "0 = untouched, 1 = hardest"),
    "test photos": len(probes),
})
report.note("The strength is not a guess: notebook 08 sweeps this family across the severity range "
            "on the session-1 validation split — never on these test probes — and this value is the "
            "one that maximised collaborative gain there. The target is "
            "for each of the three branches to land at a similar difficulty — around nine probes in "
            "ten correct — so that no single branch is doing all the losing. Set it much weaker and "
            "the branch becomes indistinguishable from a clean camera.")"""),

        code("""
demo = data.one_per_variation(split, role="probe").head(6)
clean_imgs, dirty_imgs, caps = [], [], []
for _, r in demo.iterrows():
    im = cv2.imread(r.path)
    if im is None:
        continue
    clean_imgs.append(cv2.resize(im, (170, 170)))
    dirty_imgs.append(cv2.resize(degrade(im, int(r.sample_id)), (170, 170)))
    caps.append(r.variation)

report.before_after(clean_imgs, dirty_imgs, caps,
                    heading=f"Same photo, as the ideal camera sees it and as {AGENT} sees it")
report.note("Each column is a different person and a different natural variation, so the figure "
            "shows the degradation rather than one unlucky photo. A human can still name the person "
            "in the bottom row — that is the ceiling the degradation is tuned to stay under.")"""),

        md("## Step 2 — Finding the face"),
        code(AGENT_STEPS),

        md("## Step 3 — Turning each face into numbers"),
        code(embed_step("q = calib.transform(norm); q[~detected] = 0.0")),

        md("## Step 4 — Matching against the enrolled identities"),
        code(MATCH_STEP),

        md("## Step 5 — Results"),
        code(RESULT_STEP),

        md("## Step 5b — The full metric sheet"),
        code(metric_sheet_step("AGENT")),

        md("## Step 6 — Saved for the fusion stage"),
        code(save_step('{"family": spec["family"], "severity": spec["severity"], '
                       '"seed": spec["seed"], "rank1": summary["rank-1"], '
                       '"rank5": summary["rank-5"], "eer": summary["EER"], "auc": summary["AUC"]}')),
    ]
    write(fname, cells)
print("done")


# ---------------------------------------------------------------------------
# 05 — fusion
# ---------------------------------------------------------------------------
cells_05 = [
    md("# 05 — Multi-branch fusion\n\n"
       "Three branches, three different bad viewing conditions, one answer. Ten ways of combining "
       "their opinions are implemented, explained and benchmarked against each other and against "
       "the best branch working alone."),
    md("## Setup"),
    code(SETUP + """
from masface import fusion

AGENTS = config.AGENT_NAMES
report.title("05 — Multi-branch fusion",
             "Does a team of three partly-blinded branches beat the best of them working alone?")"""),

    md("## Step 1 — What each branch brought back"),
    code("""
report.step(1, "What each branch brought back",
            "Each notebook 02-04 saved the same three things per test photo: whether it found a "
            "face, how clear that face was, and how similar it looked to every enrolled person.")

split = data.load_split()
base, _ = results.load_agent_results("baseline")
runs = {a: results.load_agent_results(a)[0] for a in AGENTS}

probe_labels, labels = base["probe_labels"], list(base["gallery_labels"])
for a, d in runs.items():
    assert np.array_equal(d["probe_ids"], base["probe_ids"]), f"{a}: probe order differs"
    assert np.array_equal(d["gallery_labels"], base["gallery_labels"]), f"{a}: gallery order differs"

sims = [runs[a]["sim"] for a in AGENTS]
quals = [runs[a]["quality"] for a in AGENTS]
dets = [runs[a]["detected"].astype(bool) for a in AGENTS]

singles, curves, OK, FUSED = [], {}, {}, {}
for name, sim, det in [("baseline (clean)", base["sim"], base["detected"].astype(bool))] + \\
                      [(a, runs[a]["sim"], dets[i]) for i, a in enumerate(AGENTS)]:
    s, c = metrics.evaluate(name, sim, probe_labels, labels, usable=det)
    s["problem"] = degradation.FAMILY_TEXT[config.AGENTS[name]["family"]] if name in config.AGENTS else "none"
    s["face found"] = float(det.mean())
    singles.append(s); curves[name] = c; OK[name] = c["ok1"]

singles = pd.DataFrame(singles)
report.table(singles[["system", "problem", "face found", "rank-1", "rank-5", "EER", "errors"]],
             caption_text="Each branch alone, scored on all probes with a missed face counted as an error",
             pct=("face found",))
report.note("The clean reference is the ideal camera nobody actually has. The three branches are the "
            "realistic ones. Each is clearly worse than clean and each is worse in its own way — "
            "that difference is the raw material fusion works with.")"""),

    md("## Step 2 — Do the branches fail on the same photos?"),
    code("""
report.step(2, "Do the branches fail on the same photos?",
            "If all three fail together, there is nothing to combine. If they fail on different "
            "photos, a good combination rule can recover the difference.")

A = np.stack([OK[a] for a in AGENTS])
n_right = A.sum(0)
oracle = fusion.oracle_ceiling([OK[a] for a in AGENTS])
best_agent_name = max(AGENTS, key=lambda a: OK[a].mean())
best_single = float(OK[best_agent_name].mean())

report.cards({
    "best branch alone": best_single,
    "ceiling (at least one right)": (oracle, "a referee who always picks the right branch"),
    "room available": (oracle - best_single, "between the best branch and that referee"),
    "all three wrong": int((n_right == 0).sum()),
})
report.table(pd.DataFrame({
    "branches that got it right": ["none", "one", "two", "all three"],
    "photos": [int((n_right == k).sum()) for k in range(4)],
    "share": [float((n_right == k).mean()) for k in range(4)],
}), caption_text="How the three branches agree, photo by photo", pct=("share",))

overlap = pd.DataFrame(
    [[float((~OK[a] & ~OK[b]).sum() / max(1, (~OK[a] | ~OK[b]).sum())) for b in AGENTS] for a in AGENTS],
    index=AGENTS, columns=AGENTS).reset_index().rename(columns={"index": "agent"})
report.table(overlap, caption_text="Share of failures the two branches share (1.0 = identical failures)")
report.note("<b>Room available</b> is the single most important number on this page. It is the gap "
            "between the best branch alone and a hypothetical perfect referee who always picks "
            "whichever branch happened to be right. If this gap is near zero, there is almost nothing "
            "for a fusion rule to win, however well it is designed.")"""),

    md("## Step 3 — Ten ways to combine three opinions"),
    code("""
report.step(3, "Ten ways to combine three opinions",
            "Every rule takes three rows of scores and returns one. They differ only in who they "
            "trust and why.")

report.table(pd.DataFrame({"strategy": fusion.PAPER_STRATEGIES,
                           "what it does": [fusion.DESCRIPTIONS[n] for n in fusion.PAPER_STRATEGIES]}),
             caption_text="Implemented in masface/fusion.py")
report.note("Three families are represented. <b>Equal, median and max</b> ignore quality entirely — "
            "they are the baselines any weighting scheme must beat. <b>The quality rules</b> trust the "
            "best-placed branch more, some gently and some aggressively. <b>The z-norm and Borda rules</b> attack a different problem: "
            "a blurred branch's scores are all lower than a sharp branch's, so averaging them raw lets "
            "the sharp branch dominate for the wrong reason.")"""),

    md("## Step 4 — Benchmark"),
    code("""
report.step(4, "Benchmark", "Every rule scored on exactly the same probes, by the same protocol.")

rows = []
for name in fusion.PAPER_STRATEGIES:
    fn = fusion.STRATEGIES[name]
    fsim, usable = fn(sims, quals, dets)
    s, c = metrics.evaluate(name, fsim, probe_labels, labels, usable=usable)
    curves[name] = c; OK[name] = c["ok1"]; FUSED[name] = (fsim, usable)
    rows.append(s)

fused = pd.DataFrame(rows).sort_values("rank-1", ascending=False).reset_index(drop=True)
report.table(fused[["system", "rank-1", "rank-5", "EER", "AUC", "errors"]],
             caption_text="Fusion strategies, best first", highlight="rank-1")

order = list(AGENTS) + list(fused.system)
vals = [float(OK[a].mean()) for a in AGENTS] + list(fused["rank-1"])
report.bars(order, vals, highlight=set(fused.system), reference=best_single,
            reference_label="best single branch", xlabel="correct first guess",
            heading="Single branches (grey) against fusion strategies (blue)")"""),

    md("## Step 4b — How much does each strategy actually gain?"),
    code("""
report.step("4b", "How much does each strategy actually gain?",
            "Three ways of reading the same improvement: against the best branch alone, against "
            "the simplest possible fusion, and against the maximum that was ever available.")

equal_r1 = float(OK["equal vote"].mean())
room = oracle - best_single

gains = pd.DataFrame([{
    "strategy": n,
    "rank-1": float(OK[n].mean()),
    "gain vs best branch": float(OK[n].mean()) - best_single,
    "gain vs equal vote": float(OK[n].mean()) - equal_r1,
    "headroom captured": (float(OK[n].mean()) - best_single) / room if room > 0 else np.nan,
    "errors removed": int((~OK[best_agent_name]).sum() - (~OK[n]).sum()),
    "error reduction": 1 - (~OK[n]).sum() / max(1, (~OK[best_agent_name]).sum()),
} for n in fusion.PAPER_STRATEGIES]).sort_values("gain vs best branch", ascending=False).reset_index(drop=True)

report.table(gains, caption_text=f"Every strategy against the best single branch ({best_agent_name})")
report.gain_bars(list(gains.strategy), list(gains["gain vs best branch"]), ceiling=room,
                 heading="Collaborative gain per strategy")
report.note("<b>Gain vs best branch</b> is the headline number: how much better the team is than "
            "its strongest member. <b>Gain vs equal vote</b> isolates what the weighting scheme "
            "itself contributes — a rule that beats the best branch but not a plain average has "
            "shown that <i>combining</i> works, not that <i>quality weighting</i> works. "
            "<b>Headroom captured</b> divides the gain by the ceiling from step 2: 100% means the "
            "rule did as well as always picking a branch that got the probe right.")"""),

    md("## Step 5 — Is the gain real?"),
    code("""
report.step(5, "Is the gain real?",
            "Three checks on the improvement: is it bigger than chance, how "
            "uncertain is it, and does it come from the branches being different or just from "
            "averaging three tries?")

sig = []
for name in fused.system:
    a_only, b_only, p = metrics.mcnemar(OK[best_agent_name], OK[name])
    lo, hi = metrics.bootstrap_ci_diff(OK[name], OK[best_agent_name])
    sig.append({"strategy": name,
                "gain": float(OK[name].mean() - OK[best_agent_name].mean()),
                "95% CI low": lo, "95% CI high": hi,
                "photos rescued": b_only, "photos broken": a_only,
                "p-value": p,
                "verdict": "real gain" if (p < 0.05 and lo > 0) else
                           ("real loss" if (p < 0.05 and hi < 0) else "noise")})
report.table(pd.DataFrame(sig), caption_text=f"Each strategy against the best single branch ({best_agent_name})")
report.note("<b>Photos rescued</b> are ones the best branch got wrong and fusion got right; "
            "<b>photos broken</b> are the reverse. The p-value asks whether that imbalance could "
            "happen by chance. The gain is taken as real only if the confidence interval also "
            "stays above zero.")"""),

    code("""
RUN_CONTROL = True   # re-runs three extra branches on a small subset; a few minutes on GPU

if RUN_CONTROL:
    sub = data.balanced_sample(split, per_id=2)
    mask = np.isin(base["probe_ids"], sub.sample_id.to_numpy())
    sub_lab, LAB = probe_labels[mask], np.array(labels)
    templates = pipeline.load_or_build_templates(detector, embedder, split, labels)

    calib = quality.QualityCalibrator.load()

    def build(family, severity, seed, tag):
        d = degradation.make_degrader(family, severity, seed)
        a, det, _ = pipeline.run_detection(detector, sub, degrade=d, desc=tag)
        e, n = pipeline.embed_frame(embedder, a, det, desc="embed")
        s = e @ templates.T; s[~det] = -1.0
        q = calib.transform(n); q[~det] = 0.0
        return s, det.astype(bool), q

    hetero = ([sims[i][mask] for i in range(len(AGENTS))],
              [quals[i][mask] for i in range(len(AGENTS))],
              [dets[i][mask] for i in range(len(AGENTS))])
    blur_sev = config.AGENTS["agent_blur"]["severity"]
    homo_runs = [build("blur", blur_sev, s, f"control blur seed {s}") for s in (11, 12, 13)]
    homo = ([r[0] for r in homo_runs], [r[2] for r in homo_runs], [r[1] for r in homo_runs])

    def gain_of(pack):
        S, Q, D = pack
        oks = [metrics.correct_at_rank(s, sub_lab, LAB, 1, d) for s, d in zip(S, D)]
        fsim, usable = fusion.quality_weighted(S, Q, D)
        ok = metrics.correct_at_rank(fsim, sub_lab, LAB, 1, usable)
        return {"best branch alone": max(float(o.mean()) for o in oks),
                "fused": float(ok.mean()),
                "gain": float(ok.mean()) - max(float(o.mean()) for o in oks),
                "ceiling": fusion.oracle_ceiling(oks)}

    ctrl = pd.DataFrame([{"setup": "three different problems (blur / light / occlusion)", **gain_of(hetero)},
                         {"setup": "the same problem three times (blur x3)", **gain_of(homo)}])
    report.table(ctrl, caption_text=f"Control experiment on {int(mask.sum())} probes, quality-weighted fusion")
    report.verdict(ctrl.gain.iloc[0] > 3 * max(ctrl.gain.iloc[1], 1e-6),
                   "The gain comes from the branches being different, not from averaging three tries "
                   "at the same problem." if ctrl.gain.iloc[0] > 3 * max(ctrl.gain.iloc[1], 1e-6) else
                   "Three copies of the same branch gain nearly as much — the result is averaging, "
                   "not complementarity, and the claim must be weakened.")
    report.note("This is the control that turns a bigger number into a scientific claim. Both rows "
                "fuse three branches at the same difficulty; only the top row gives them different "
                "problems. If both gained equally, the improvement would just be noise cancellation "
                "and the multi-branch framing would add nothing.")"""),

    md("## Step 6 — Conclusion and saved output"),
    code("""
report.step(6, "Conclusion")

winner = fused.iloc[0]
equal = fused[fused.system == "equal vote"].iloc[0]       # the rule the paper reports
report.cards({
    "best branch alone": best_single,
    "equal-vote fusion": equal["rank-1"],
    "collaborative gain": (equal["rank-1"] - best_single, "against the best branch"),
    "best rule overall": (winner["system"], f"{winner['rank-1']:.4f}"),
})
report.verdict(equal["rank-1"] > best_single,
               "Collaborative performance exceeds individual performance." if equal["rank-1"] > best_single
               else "Collaborative performance does not exceed individual performance.")

win_sim, win_usable = FUSED[winner["system"]]
rep = metrics.verification_report(f"Fusion — {winner['system']}", win_sim, probe_labels, labels,
                                  usable=win_usable)
report.metric_sheet(rep, heading=f"Best fusion rule ({winner['system']}) — verification behaviour")

summary = pd.concat([singles.drop(columns=["problem", "face found"]), fused],
                    ignore_index=True)
out = config.RESULTS_DIR / "fusion_summary.csv"
summary.to_csv(out, index=False)
pd.DataFrame(sig).to_csv(config.RESULTS_DIR / "fusion_significance.csv", index=False)
gains.to_csv(config.RESULTS_DIR / "fusion_gains.csv", index=False)
report.table(summary, caption_text=f"saved -> {out}")"""),
]
write("05_multi_agent_fusion.ipynb", cells_05)


# ---------------------------------------------------------------------------
# 10 — LFW verification (backbone sanity check, standalone, run once)
# ---------------------------------------------------------------------------
cells_10 = [
    md("# 10 — LFW verification: backbone sanity check\n\n"
       "Runs the standard LFW 6,000-pair, 10-fold verification protocol with the exact "
       "detector and embedder used everywhere else. One number comes out; it should sit "
       "close to MagFace's published LFW accuracy. Its only job in the paper is to show "
       "the recognition stack is correctly integrated, so that low numbers on the degraded "
       "benchmarks are attributable to the degradations, not to a broken pipeline.\n\n"
       "Standalone: not per-dataset, not part of `run_all.py`. Needs the official pairs list, "
       "`data/lfw/pairs.txt` (or its CSV version, `pairs.csv`), and the LFW-deepfunneled images."),
    md("## Setup"),
    code("""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MASFACE_NUM_THREADS", "0")

import sys, pathlib, warnings
ROOT = pathlib.Path.cwd()
while not (ROOT / "masface").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd, cv2
from masface import config, pipeline, report, runtime
from masface.detection import Detector
from masface.recognition import MagFaceEmbedder

report.setup()
report.title("10 — LFW verification",
             "Standard 6,000-pair protocol. A sanity check on the backbone, nothing more.")
runtime.gpu_report("GPU before loading models")
detector, embedder = Detector(), MagFaceEmbedder()
runtime.gpu_report("GPU after loading models")"""),

    md("## Step 1 — The official pairs"),
    code("""
report.step(1, "The official pairs",
            "LFW verification asks one question 6,000 times: are these two photos the same "
            "person? Half the pairs are, half are not, split into 10 fixed folds.")

def lfw_path(name, num):
    return str(config.LFW_IMAGES / name / f"{name}_{int(num):04d}.jpg")

# After a header line, matched rows have 3 fields (name, n1, n2) and mismatched
# rows have 4 (name1, n1, name2, n2). pairs.txt separates them with tabs, the CSV
# version with commas.
rows = []
for line in config.LFW_PAIRS.read_text(encoding="utf-8").splitlines()[1:]:
    vals = line.replace(",", "\t").strip().split("\t")
    if len(vals) == 3:
        rows.append((lfw_path(vals[0], vals[1]), lfw_path(vals[0], vals[2]), 1))
    elif len(vals) == 4:
        rows.append((lfw_path(vals[0], vals[1]), lfw_path(vals[2], vals[3]), 0))
pairs = pd.DataFrame(rows, columns=["path_a", "path_b", "same"])
assert len(pairs) == 6000, f"expected 6000 pairs, got {len(pairs)}"
folds = np.repeat(np.arange(10), 600)

report.cards({"pairs": len(pairs), "same-person pairs": int(pairs.same.sum()),
              "folds": 10, "pairs per fold": 600})"""),

    md("## Step 2 — Embedding every image"),
    code("""
report.step(2, "Embedding every image",
            "Each unique image is detected, aligned and embedded once, then looked up per pair.")

paths = sorted(set(pairs.path_a) | set(pairs.path_b))
frame = pd.DataFrame({"sample_id": np.arange(len(paths)), "path": paths,
                      "identity": "", "role": "probe"})
aligned, detected, _ = pipeline.run_detection(detector, frame, desc="LFW detect")
emb, norm = pipeline.embed_frame(embedder, aligned, detected, desc="LFW embed")
lookup = {p: i for i, p in enumerate(paths)}

report.cards({"unique images": len(paths),
              "faces found": f"{detected.mean():.1%}",
              "misses": int((~detected).sum())})
report.note("A missed detection scores the pair with similarity -1, i.e. it is counted "
            "against the system rather than dropped.")"""),

    md("## Step 3 — Ten-fold verification accuracy"),
    code("""
report.step(3, "Ten-fold verification accuracy",
            "For each fold, the accept/reject threshold is chosen on the other nine folds "
            "and applied unseen, as the standard protocol asks.")

ia = pairs.path_a.map(lookup).to_numpy(); ib = pairs.path_b.map(lookup).to_numpy()
ok = detected[ia] & detected[ib]
sims = np.where(ok, (emb[ia] * emb[ib]).sum(1), -1.0)
same = pairs.same.to_numpy().astype(bool)

accs = []
for k in range(10):
    te = folds == k; tr = ~te
    ths = np.unique(sims[tr])
    acc_tr = [( (sims[tr] >= th) == same[tr] ).mean() for th in ths]
    th = ths[int(np.argmax(acc_tr))]
    accs.append(((sims[te] >= th) == same[te]).mean())
accs = np.array(accs)

report.cards({
    "LFW verification accuracy": f"{accs.mean():.4f}",
    "std across folds": f"{accs.std():.4f}",
    "published MagFace (iResNet100)": ("~0.998", "Meng et al., CVPR 2021"),
})
report.table(pd.DataFrame({"fold": np.arange(10), "accuracy": accs}),
             caption_text="Per-fold accuracy, threshold chosen on the other nine folds")
pd.DataFrame({"fold": np.arange(10), "accuracy": accs}).to_csv(
    config.ROOT / "results" / "lfw_verification.csv", index=False)
report.note("This number checks that the front-end is integrated correctly. With the detector keeping its highest-scoring face this test read "
            "0.9800, because on some images the top-scoring detection is a bystander rather "
            "than the labelled subject, because detection score measures how confidently a region "
            "is a face, not whose face it is. Selecting instead by bounding-box area penalised by "
            "distance from the frame centre (see masface.detection._pick) recovers 0.9958. The "
            "residual gap to the published ~0.998 is expected: that figure is measured on "
            "pre-aligned crops, whereas every image here passes through the SCRFD "
            "detection and alignment. Original and deep-funneled LFW images were both tested and "
            "differ by under half a point, so the image source is not a factor.")"""),
]
write("10_lfw_verification.ipynb", cells_10)


# ---------------------------------------------------------------------------
# 11 — cross-dataset comparison (CPU only, reads saved results)
# ---------------------------------------------------------------------------
cells_11 = [
    md("# 11 — Cross-dataset comparison\n\n"
       "Loads the saved results of both datasets and puts them side by side. No models, "
       "no GPU, seconds to run — re-render every comparison table and figure after any "
       "change without touching the pipeline notebooks.\n\n"
       "Requires notebooks 01-05 to have completed for BOTH datasets."),
    md("## Setup"),
    code("""
import os, sys, pathlib, json, warnings
ROOT = pathlib.Path.cwd()
while not (ROOT / "masface").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd
from masface import config, report

report.setup()
report.title("11 — Cross-dataset comparison",
             "KinectFaceDB and IST-EURECOM LFFD, side by side.")

DATASETS = ["kinect", "lffd"]
def load(ds, name):
    p = config.ROOT / "results" / ds / name
    return pd.read_csv(p) if p.exists() else None"""),

    md("## Step 1 — Selected branch configurations"),
    code("""
report.step(1, "Selected branch configurations",
            "What notebook 08 chose on each dataset's validation split.")

rows = []
for ds in DATASETS:
    p = config.ROOT / "results" / ds / "stress_validation" / "selected_agents.json"
    if not p.exists():
        continue
    sel = json.loads(p.read_text(encoding="utf-8"))
    for name, a in sel["agents"].items():
        rows.append({"dataset": ds, "agent": name.replace("agent_", ""),
                     "family": a["family"], "severity": a["severity"]})
sev = pd.DataFrame(rows).pivot_table(index=["agent", "family"], columns="dataset",
                                     values="severity").reset_index()
report.table(sev, caption_text="Validation-selected severities per dataset")
report.note("If the two selections are close, one shared configuration is defensible; "
            "if not, the difference itself is a finding about the two capture conditions.")"""),

    md("## Step 2 — Headline table"),
    code("""
report.step(2, "Headline table",
            "Clean reference, each branch alone, and every fusion rule, per dataset.")

parts = []
for ds in DATASETS:
    df = load(ds, "fusion_summary.csv")
    if df is None:
        print(f"!! results/{ds}/fusion_summary.csv missing — run 01-05 on {ds} first")
        continue
    df.insert(0, "dataset", ds)
    parts.append(df)
summary = pd.concat(parts, ignore_index=True)

wide = summary.pivot_table(index="system", columns="dataset", values="rank-1")
wide = wide.reindex(summary[summary.dataset == summary.dataset.iloc[0]].system).reset_index()
report.table(wide, caption_text="Rank-1 per system, side by side", highlight="kinect")"""),

    md("## Step 3 — Collaborative gain"),
    code("""
report.step(3, "Collaborative gain",
            "Fusion against the best single branch, on each benchmark separately.")

rows = []
for ds in DATASETS:
    g = load(ds, "fusion_gains.csv")
    s = load(ds, "fusion_significance.csv")
    if g is None or s is None:
        continue
    qw_g = g[g.strategy == "quality weighted"].iloc[0]
    qw_s = s[s.strategy == "quality weighted"].iloc[0]
    rows.append({
        "dataset": ds,
        "gain vs best branch": qw_g["gain vs best branch"],
        "gain vs equal vote": qw_g["gain vs equal vote"],
        "headroom captured": qw_g["headroom captured"],
        "95% CI low": qw_s["95% CI low"], "95% CI high": qw_s["95% CI high"],
        "p-value": qw_s["p-value"], "verdict": qw_s["verdict"],
    })
report.table(pd.DataFrame(rows),
             caption_text="Quality-weighted fusion against the best single branch")
report.note("The claim the paper can make is the one that holds on BOTH rows. "
            "<b>Gain vs equal vote</b> is the honest read on the weighting scheme itself: "
            "if it is ~0, the contribution is that fusion works and quality weighting "
            "matches the plain average at no extra cost — say exactly that.")"""),

    md("## Step 4 — Gains side by side"),
    code("""
report.step(4, "Gains side by side")

fig_rows = []
for ds in DATASETS:
    g = load(ds, "fusion_gains.csv")
    if g is None:
        continue
    for _, r in g.iterrows():
        fig_rows.append({"dataset": ds, "strategy": r["strategy"],
                         "gain": r["gain vs best branch"]})
fr = pd.DataFrame(fig_rows)
piv = fr.pivot_table(index="strategy", columns="dataset", values="gain")
piv = piv.sort_values(piv.columns[0], ascending=False)
report.table(piv.reset_index(), caption_text="Collaborative gain per strategy per dataset")

out = config.ROOT / "results" / "cross_dataset_summary.csv"
summary.to_csv(out, index=False)
report.note(f"Saved -> {out}. Every table above is regenerated from saved CSVs, so this "
            "notebook can be re-run in seconds after any figure or wording change.")"""),
]
write("11_cross_dataset_comparison.ipynb", cells_11)


TEARDOWN = md("## Step 7 — Releasing the GPU")
TEARDOWN_CODE = code("""
SHUTDOWN_WHEN_DONE = False   # True also ends the kernel; see the note below

report.step(7, "Releasing the GPU",
            "Jupyter keeps one kernel alive per notebook, and a kernel holds its GPU memory until it "
            "stops — not until the cell ends. On a small GPU that is why the next notebook hangs "
            "waiting for memory that is never returned.")

runtime.release(detector, embedder)
del detector, embedder
runtime.finish(shutdown=SHUTDOWN_WHEN_DONE)
report.note("Model weights and the ONNX memory arena are freed by <code>release()</code>, which is "
            "normally enough. The CUDA context itself, roughly 300 MB, belongs to the process and "
            "only goes when the kernel stops. Set <code>SHUTDOWN_WHEN_DONE = True</code> if the line "
            "above says headroom is short — but note that VS Code reports a self-shutdown as "
            "<i>The Kernel crashed</i>. That banner is the shutdown, not a failure: your outputs are "
            "already saved and the run completed.")
""")

for _f in sorted(list(NB.glob("0[1-5]*.ipynb")) + list(NB.glob("10*.ipynb"))):
    _nb = json.loads(_f.read_text(encoding="utf-8"))
    if "runtime.finish" in "".join(_nb["cells"][-1]["source"]):
        continue
    _nb["cells"] += [TEARDOWN, TEARDOWN_CODE]
    _f.write_text(json.dumps(_nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("teardown ->", _f.name)
