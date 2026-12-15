# Degradation as Diversity

### Score-Level Fusion of Complementary Degraded Views for Face Recognition

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](requirements.txt)
[![Conference](https://img.shields.io/badge/I2COMSAPP-2026-00539A.svg)](#citation)
[![Status](https://img.shields.io/badge/paper-to%20appear%20%E2%80%94%20Springer%20LNNS-lightgrey.svg)](#citation)

**Mohsen Allani, Laila Ouannes, Sami Gazzah**
LATIS – Laboratory of Advanced Technology and Intelligent Systems, Université de Sousse, Tunisia

Code and saved results for the paper above, to appear in *I2COMSAPP 2026* (Springer, Lecture Notes in
Networks and Systems). This repository contains the full pipeline, the evaluation protocol and the
score matrices needed to reproduce every table and figure without a GPU, a dataset or model weights.

---

A single face image captured in the wild carries one particular defect: it is out
of focus, or badly lit, or partly covered. Instead of trying to restore it, this
work observes the same probe through three branches, each of which applies a
different synthetic degradation (blur, lighting with sensor noise, occlusion) to
the full frame before detection, and fuses the three similarity score rows into
one decision. The branches therefore fail on largely disjoint images, which is
what the fusion can exploit: across two cross-session single-sample benchmarks,
KinectFaceDB and IST-EURECOM LFFD, an unweighted equal vote over the three
branches reaches 98.50% and 99.30% rank-1 against 94.87% and 95.80% for the best
single branch, closing most of the gap to the 99.79% / 99.90% clean reference.
Ten fusion strategies — eight score-level rules, a rank-level Borda count, and a
best-quality selection baseline — are compared under one protocol, with exact
McNemar tests, paired bootstrap confidence intervals and an oracle ceiling, and
the gain is shown not to be an averaging artefact: teams whose three members
share a degradation family gain far less, and what gain they do show comes from
the probes on which their members happened to fail differently.

<p align="center"><img src="figures/pipeline_overview.png" alt="Pipeline: three degraded branches share one frozen detector and backbone, fused at the score level" width="900"></p>

## Contents

- [Installation](#installation)
- [Data](#data)
- [Model weights](#model-weights)
- [Protocol](#protocol)
- [Results](#results)
- [Why fusion works](#why-fusion-works)
- [Reproducing the results](#reproducing-the-results)
- [Layout](#layout)
- [Citation](#citation)
- [License](#license)

## Installation

```bash
git clone https://github.com/Mohsen-Allani/Degradation_as_Diversity.git
cd Degradation_as_Diversity
python -m venv .venv
```

Activate the environment, then install the dependencies:

```powershell
.venv\Scripts\Activate.ps1          # Windows PowerShell
```

```bash
source .venv/bin/activate           # Linux / macOS
```

```bash
# install PyTorch first, matched to your CUDA version, from https://pytorch.org
pip install -r requirements.txt

python scripts/verify_setup.py      # reports anything still missing
```

Tested with Python 3.11.15 and torch 2.11.0+cu128 on an NVIDIA GTX 1650 (4 GB)
under Windows 11. Install exactly one OpenCV distribution and exactly one
ONNXRuntime: two of either in the same environment is a common cause of a silent
crash. Reproducing the tables and figures from the saved results needs no GPU.

## Data

Both face databases belong to their owners and must be requested from them. They
are not redistributed here.

| Database | Obtain from |
|---|---|
| KinectFaceDB (EURECOM) | <http://rgb-d.eurecom.fr/> |
| IST-EURECOM LFFD | <https://lffd.eurecom.fr> (the 50 subjects captured at IST are distributed separately by Instituto de Telecomunicações) |
| LFW | <http://vis-www.cs.umass.edu/lfw/> — only for the backbone sanity check |

Expected layout under `data/`, with the `Train` and `Test` folders being
sessions 1 and 2:

```
data/
  Kinect_Face_Database/
    Train/0001/rgb_0001_s1_Neutral.bmp ...     # 52 identities x 9 variations
    Test/0001/rgb_0001_s2_Neutral.bmp  ...
  LFFD_Database/
    Train/001/NFF.bmp ...                      # 100 identities x 20 variations
    Test/001/NFF.bmp  ...
  lfw/
    lfw/<Person_Name>/<Person_Name>_0001.jpg ...
    pairs.csv
```

The LFFD renders are uncompressed BMPs of about 2022x1404 (~8.5 MB each, ~34 GB
in total), so reading them dominates every pass. `scripts/build_cache.py` writes a
parallel tree of lossless PNG copies downscaled to a long side of 1024 px, i.e.
**1024x711**, and the split is redirected onto them; all reported LFFD numbers were
computed at that resolution. Downscaling is part of the protocol: it is applied
identically to gallery and probes, before any degradation, and it changes nothing
the models see, since SCRFD detects on a 640x640 resize and MagFace consumes a
112x112 crop. KinectFaceDB images are 256x256 and are used as they are.

Each branch applies one degradation family, at a severity selected on validation,
to the full frame before detection:

<p align="center"><img src="figures/fig2_degradation_strip.png" alt="A clean probe beside the blur, lighting and occlusion views given to each branch" width="820"></p>

## Model weights

| Weight | Obtain from | Put it in |
|---|---|---|
| MagFace iResNet100, trained on MS1MV2 | <https://github.com/IrvingMeng/MagFace> (the checkpoint links in its README) | `models/magface_iresnet100_ms1mv2.pth` |
| InsightFace `buffalo_l` (SCRFD detector, and the ArcFace `w600k_r50.onnx` used for the backbone control) | downloaded automatically by `insightface` on first use, or from the <https://github.com/deepinsight/insightface> model zoo | `~/.insightface/models/buffalo_l/` |

The iResNet architecture in `masface/backbone.py` is vendored from the MagFace
repository (Apache-2.0); only the architecture, not the weights.

## Protocol

* **Gallery.** One image per identity: the session-1 neutral frontal capture
  (`Neutral` for KinectFaceDB, `NFF` for LFFD). Single-sample enrolment, never
  degraded.
* **Validation.** Every *other* session-1 variation: 416 probes for KinectFaceDB,
  and for LFFD 1,000 of the 1,900 available, subsampled to 10 per identity with
  seed 42. Every fitted or chosen value comes from here.
* **Test.** All session-2 variations: 468 probes for KinectFaceDB (52 identities
  x 9 variations), 2,000 for LFFD (100 x 20).
* **The rule.** Session 2 is test data. The three severities and the quality
  calibrator are selected on session 1 only, and the calibrator refuses to load
  unless its stored provenance says so. A probe whose face is never detected stays
  in the denominator and counts as an error, for single branches and for fusion
  alike.

Severity is a hyperparameter, searched per family over nine values on the
validation split and selected by the gain it gives a fused team over its own
best branch, never by rank-1 alone:

<p align="center"><img src="figures/fig7_gain_landscape.png" alt="Validation collaborative gain against the weakest severity in the assignment, with the selected assignment starred" width="820"></p>

## Results

Rank-1 identification accuracy on the session-2 test probes:

| System | KinectFaceDB | IST-EURECOM LFFD |
|---|---|---|
| Best single branch | 0.9487 (occlusion) | 0.9580 (lighting) |
| Equal-vote fusion of the three branches | **0.9850** | **0.9930** |
| Clean reference (no degradation) | 0.9979 | 0.9990 |

<p align="center"><img src="figures/results_overview.png" alt="Rank-1 error rate per branch and fusion, both databases" width="900"></p>

Both fusion gains are significant under the exact McNemar test (p = 1.5×10⁻⁵ on
KinectFaceDB, p = 1.0×10⁻¹⁷ on LFFD), and hold at p < 10⁻⁴ across five seed draws,
a second backbone and every score-level rule. The full set of ten strategies, the
EER bootstrap, the complementarity and oracle figures, the same-family controls,
the seed sweep and the ArcFace backbone control are all written to `findings/` by
`scripts/export_findings.py`.

## Why fusion works

Fusion only helps if the branches fail on different probes. They do: all three
are wrong together on just 1.50% of KinectFaceDB and 0.40% of LFFD probes, so at
least one branch is correct on the rest — the *oracle ceiling* fusion is measured
against. Control teams in the paper (three branches from a single degradation
family, differing only in their random seed) confirm this is diversity of
*failure*, not an artefact of averaging: such teams gain far less than the
heterogeneous one, and sometimes nothing at all.

<p align="center"><img src="figures/fig3_error_venn.png" alt="Rank-1 error sets of the three branches: all errors, detection failures, and misidentifications" width="820"></p>

## Reproducing the results

`findings/` and `figures/` are regenerated from the saved score matrices in
`results/`, so **no GPU, dataset or model weights are needed** for the two
commands that produce every table and figure in the paper:

```bash
python scripts/export_findings.py     # all tables, and every analysis below
python scripts/make_figures.py        # all figures
```

`export_findings.py` writes `findings/01…07`, `FINDINGS.md` and `tables.tex`, then
runs each analysis that reads the same matrices: the Borda row and rule spreads
(`19`, `20`), the absolute team comparison, mode diagnostic and joint team
(`21`–`24`), the same-family control (`10`), the leave-one-out ablation (`17`,
`18`), the seed sweep (`13`), the ArcFace control (`14`) and the joint
degradations (`15`). Two figures are the exception and skip themselves with a
message: `fig2_degradation_strip` re-reads the source images, and
`supp_per_variation` needs `artifacts/<dataset>/split.csv`.

To rerun the experiment itself, from the databases up — **every step below needs
the GPU**, and `--dataset` is run once for `kinect` and once for `lffd`:

```bash
python scripts/build_cache.py   --dataset lffd        # PNG cache at 1024 px long side
python scripts/run_all.py       --dataset kinect --only 08   # severity selection (validation)
python scripts/fit_calibrator.py --dataset kinect     # quality calibrator, session 1 only
python scripts/run_all.py       --dataset kinect      # notebooks 01-05: clean reference,
                                                      # the three branches, fusion
python scripts/ablation_samefamily.py --dataset kinect   # same-family control teams
python scripts/seed_sensitivity.py    --dataset kinect   # four further seed triplets
python scripts/backbone_arcface.py    --dataset kinect   # ArcFace instead of MagFace
python scripts/joint_degradations.py  --dataset kinect   # two families on one probe
python scripts/timing.py                                 # per-probe inference cost
```

Severity selection must precede everything else: the severities are read from
`results/<dataset>/stress_validation/selected_agents.json` and there are no
defaults. Notebook 01 must precede 02-05, because the quality scale is fitted on
faces degraded at the selected severities. Then regenerate the tables and figures
with the two GPU-free commands above.

Other entry points: `scripts/audit_validation.py` prints the composition of the
validation split, `scripts/inspect_failures.py` breaks the remaining errors into
detection failures and misidentifications, `scripts/build_notebooks.py`
regenerates `notebooks/01-05, 10, 11` from one shared skeleton, and
`scripts_lfw/` runs LFW as a third identification benchmark (see
[scripts_lfw/README.md](scripts_lfw/README.md)).

## Layout

```
masface/      library: config, data, degradation, detection, recognition,
              quality, calibration, fusion, metrics, pipeline, report
scripts/      one entry point per experiment
scripts_lfw/  the LFW identification side pipeline
lfw_id/       LFW dataset support for that pipeline
notebooks/    the pipeline as notebooks, output-free
results/      saved score matrices and metadata (the input to export_findings.py)
figures/      the four figures the paper includes (fig1-fig3, fig7; PNG + PDF),
              plus two overview images; five of the six are shown above
```

`results/<dataset>/<run>/results.npz` holds one run in a fixed schema:
`probe_ids`, `probe_labels`, `gallery_labels`, `detected`, `quality`, `norm` and
the `sim` matrix, all probe-aligned, with undetected probes kept rather than
dropped. On disk the three branches are named `agent_blur`, `agent_lighting` and
`agent_occlusion`; those identifiers are kept so that the saved results stay
readable, and the paper calls them branches 1-3.

## Citation

If you use this code or these results, please cite:

```bibtex
@inproceedings{allani2026degradation,
  title     = {Degradation as Diversity: Score-Level Fusion of Complementary
               Degraded Views for Face Recognition},
  author    = {Allani, Mohsen and Ouannes, Laila and Gazzah, Sami},
  booktitle = {I2COMSAPP 2026},
  series    = {Lecture Notes in Networks and Systems (LNNS)},
  publisher = {Springer},
  year      = {2026},
  note      = {To appear}
}
```

I2COMSAPP 2026, Springer LNNS (to appear). A machine-readable citation is also
available in [CITATION.cff](CITATION.cff).

## License

MIT — see [LICENSE](LICENSE). The licence covers this code only. KinectFaceDB,
IST-EURECOM LFFD, LFW and the MagFace and InsightFace model weights remain under
the terms of their respective owners.
