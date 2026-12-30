# Degradation as Diversity

### Score-Level Fusion of Complementary Degraded Views for Face Recognition

[![Conference](https://img.shields.io/badge/I2COMSAPP-2026-00539A.svg)](#citation)
[![Paper](https://img.shields.io/badge/paper-to%20appear%2C%20Springer%20LNNS-lightgrey.svg)](#citation)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Mohsen Allani, Laila Ouannes, Sami Gazzah**<br>
LATIS – Laboratory of Advanced Technology and Intelligent Systems, Université de Sousse, Tunisia

Presented at the 3rd I2COMSAPP conference, Nouakchott, Mauritania, 14–16 December 2026.

When several cameras observe the same person, each image may be damaged in its own way: one
is blurred, one is badly lit, one is partly covered. Instead of restoring one view or keeping
only the best, this work combines the recognition scores of all of them. No public database
records the same people through several cameras with known and distinct defects, so the setting is
simulated: three branches see the same photo through synthetic blur, lighting and occlusion, and
share one frozen face detector and recogniser.

**The three damaged views together reach 98.50% and 99.30% rank-1 accuracy on two databases,
against 94.87% and 95.80% for the best single branch.**

<p align="center"><img src="figures/demo.webp" alt="Film of the paper. A person walks past three cameras: one gives a blurred view, one a badly lit view, one a view with the eyes hidden. The same situation is simulated from one real photo. SCRFD finds the face in two of the three views, MagFace compares it with 100 enrolled people, and the average score gives the right person. The film then shows the photos missed by each camera, the accuracy of the three together on both databases, and a comparison with three views damaged in the same way." width="900"></p>

*The idea, the method and the results in just over two minutes.*<br>
<sub>Face images: IST-EURECOM LFFD, subjects 001 to 005 [[2]](#references). Degradations added by the authors.</sub>

<p align="center"><img src="figures/pipeline_overview.png" alt="One test photo seen through blur, lighting and occlusion. The detector finds no face in the lighting view, which casts no vote; the blur and occlusion views both match the right person, and fusion returns the correct identity." width="900"></p>

*One test photo of KinectFaceDB with its real scores. The lighting branch loses the face, the
other two still recognise it, and fusion returns the right person. "cos" is the similarity with
that person's enrolled photo, and "next best" the highest similarity with anyone else.*<br>
<sub>Face images: KinectFaceDB, EURECOM [[1]](#references). Degradations added by the authors.</sub>

[Results](#results) · [Why it works](#why-it-works) · [Rebuild the tables and figures](#rebuild-the-tables-and-figures) · [Method](#method) · [Protocol](#protocol) · [Limitations](#limitations) · [Full experiment](#run-the-full-experiment) · [Citation](#citation)

## Results

Rank-1 accuracy: the share of test photos (probes) for which the right person
comes first.

| System | KinectFaceDB | IST-EURECOM LFFD |
|---|---|---|
| Best single branch | 94.87% (occlusion) | 95.80% (lighting) |
| **Equal-vote fusion of the three branches** | **98.50%** | **99.30%** |
| Gain over the best branch, with 95% confidence interval | +3.63 points [1.92, 5.56] | +3.50 points [2.70, 4.35] |
| Exact McNemar test | p = 1.5×10⁻⁵ | p = 1.0×10⁻¹⁷ |
| For comparison: keeping only the view of best quality | 97.44% | 97.30% |
| Reference without any degradation | 99.79% | 99.90% |

<p align="center"><img src="figures/results_overview.png" alt="Rank-1 error rates. KinectFaceDB: blur 12.0%, lighting 14.1%, occlusion 5.1%, fusion 1.5%. LFFD: blur 5.8%, lighting 4.2%, occlusion 6.6%, fusion 0.7%." width="900"></p>

*The same results as error rates. The dashed line marks the photos that all three branches get
wrong.*

- **Random seeds.** The gain holds at p < 10⁻⁴ for all five seed draws of the degradations.
- **Fusion rules.** Each of the eight score-level rules beats the best branch, at p < 2×10⁻⁴.
  The Borda count, which only uses ranks, gains less, and not significantly on KinectFaceDB
  (p = 0.093).
- **Another recogniser.** With ArcFace instead of MagFace the gain is smaller but still
  significant: +1.92 points (p = 0.004) and +0.35 points (p = 0.039).

## Why it works

Fusion helps when the branches fail on different photos. All three fail together on only 7 of
the 468 KinectFaceDB probes and 8 of the 2,000 LFFD probes, and more than 80% of the
probes that defeat any branch defeat only one.

<p align="center"><img src="figures/errors_overview.png" alt="Overlap of the errors of the three branches. KinectFaceDB: blur only 38, lighting only 50, occlusion only 9, all three 7 of 468 probes. LFFD: blur only 70, lighting only 65, occlusion only 94, all three 8 of 2,000 probes." width="900"></p>

*Number of probes each branch gets wrong; the circles are not to scale. On KinectFaceDB fusion
mostly makes up for faces a branch did not detect; on LFFD it also corrects wrong identities
(+1.05 points where all branches found the face, p = 1.8×10⁻⁴). [Fig. 4 of the
paper](figures/fig3_error_venn.png) shows the two kinds of error separately.*

Is this diversity, or only the effect of averaging three scores? The control teams use one
kind of degradation three times, with different random seeds:

| Team (equal vote) | KinectFaceDB | IST-EURECOM LFFD |
|---|---|---|
| **Blur + lighting + occlusion** | **98.50%** | **99.30%** |
| Blur ×3 | 90.17% | 94.60% |
| Lighting ×3 | 95.30% | 98.80% |
| Occlusion ×3 | 98.72% | 98.05% |

The random draws differ inside each control team: a photo may be darkened or brightened, and the
eyes or the mouth covered. Five of the six control teams end below the mixed team. The exception, occlusion on
KinectFaceDB, differs from it by a single photo. Lighting on
KinectFaceDB and occlusion on LFFD gain more over their own best member (+9.40 and +4.30
points), but from a lower start.

## Rebuild the tables and figures

The score matrices of every run are saved in `results/`, so this part needs no GPU, no
dataset and no model weights. With Python 3.11 or later:

```bash
git clone https://github.com/Mohsen-Allani/Degradation_as_Diversity.git
cd Degradation_as_Diversity
pip install -r requirements-report.txt

python -m pytest tests                # checks the main results, a few seconds
python scripts/export_findings.py     # all result tables, in findings/ (several minutes)
python scripts/make_figures.py        # the figures, in figures/
```

Use a virtual environment if you have other projects. The saved scores do not cover three
things: the pictures of the degraded views (such as Fig. 2 of the paper) read the original photos,
the severity search ran on validation photos and only its tables are saved, and the time per photo
has to be measured on a GPU. `pipeline_overview.png` was made separately, from a real run.

<details>
<summary>Which file holds which table or figure of the paper</summary>

| In the paper | In `findings/` |
|---|---|
| Table 1, selected severities | `06_agent_configuration.csv` |
| Table 2, cost of the degradations | `01_main_results.csv` |
| Table 3, complementarity and significance | `02_agent_complementarity.csv`, `03_significance_tests.csv`, `25_gain_by_detection.csv` |
| Table 4, control teams | `10_samefamily_control.csv`, `21_team_absolute.csv`, `23_joint_team.csv` |
| Table 5, fusion rules, and our rows of Table 6 | `01_main_results.csv` |
| Five seed draws | `13_seed_sensitivity_summary.csv` |
| ArcFace instead of MagFace | `14_backbone_arcface.csv` |

The published results quoted in Table 6 come from the papers cited there.

| In the paper | In `figures/` |
|---|---|
| Fig. 1, the framework | `fig1_framework` |
| Fig. 2, the degraded views | `fig2_degradation_strip` |
| Fig. 3, the severity search | `fig7_gain_landscape` |
| Fig. 4, the errors of the branches | `fig3_error_venn` |

</details>

## Method

Each branch applies one kind of degradation to the whole photo, **before** face detection. A
branch can therefore lose the face completely, and this counts as its error.

<p align="center"><img src="figures/degradations_overview.png" alt="A clean photo from each database beside its blurred, darkened, brightened and partly covered versions" width="900"></p>

*What each branch receives, at the severity chosen on validation data. The lighting branch
darkens or brightens a photo with equal probability and adds sensor noise. The black band covers
the eyes or the mouth, also at random. The same views are [Fig. 2 of the
paper](figures/fig2_degradation_strip.png).*<br>
<sub>Face images: top row, KinectFaceDB, EURECOM [[1]](#references); bottom row, IST-EURECOM Light Field Face Database, subject 001, Instituto de Telecomunicações – Instituto Superior Técnico, Lisbon [[2]](#references). Degradations added by the authors.</sub>

1. **Detect and align.** SCRFD [[3]](#references) finds the face and its landmarks.
2. **Recognise.** MagFace iResNet100 [[4]](#references) compares it with one enrolled photo per
   person. The length of its feature vector also serves as a quality score.
3. **Fuse.** The three rows of scores become one. A branch that found no face has no vote.

Ten ways to fuse are compared: eight score-level rules (equal vote, median, maximum, three
weighted by quality, two after z-score normalisation), one rank-level rule (Borda count), and
one baseline that keeps only the view of best quality. The plain equal vote is as good as or
better than every other rule in rank-1 accuracy; weighting by quality brings no gain.

## Protocol

- **Gallery.** One neutral, frontal photo per person from session 1, never degraded.
- **Validation.** The other session-1 photos: 416 for KinectFaceDB, and 1,000 of 1,900 for
  LFFD (10 per person, seed 42). The severities and the quality calibrator use session 1 only.
- **Severities.** The strength of each degradation, from 0 (untouched) to 1. The combination with
  the largest validation gain was kept. Once every view is clearly degraded (0.7 or more), all the
  combinations tried gain from fusion: 9 of 9 on KinectFaceDB and 64 of 64 on LFFD.
- **Test.** All session-2 photos: 468 for KinectFaceDB (52 people × 9 variations) and 2,000
  for LFFD (100 people × 20 variations).
- **Missed faces.** A photo whose face is never detected stays in the count, as an error.

<details>
<summary>How the severity of each degradation was chosen</summary>

Nine severities per family, from 0.2 to 1.0, were tried on the validation photos. Those that
hide more than 10% of the faces were left out. The selected combination is the one with the largest
gain of the quality-weighted fusion over the best branch of the same team: blur 0.7, lighting 0.7
and occlusion 0.9 on KinectFaceDB, and 0.6, 1.0 and 1.0 on LFFD.

<p align="center"><img src="figures/fig7_gain_landscape.png" alt="Validation gain of every combination of severities, plotted against the weakest severity it contains; a star marks the selected combination" width="820"></p>

*Fig. 3 of the paper. Fusion starts to help once every branch is clearly degraded.*

</details>

## Limitations

- The degradations are synthetic, and the three views share the same pose and moment. Real
  cameras would differ in both, so a test on real multi-camera images is still needed.
- The result without degradation is a reference: in the situation studied here, no clean image
  is available.
- KinectFaceDB is small (52 people, 468 test photos), so its confidence intervals are wide.
- The severities were selected for MagFace. With ArcFace the gain is smaller.

## Run the full experiment

This needs an NVIDIA GPU, the two databases and the model weights. The results were produced
between August and October 2026 with Python 3.11.15 and PyTorch 2.11.0+cu128 on a GTX 1650 (4 GB),
under Windows 11, and the code was published here in December. A new GPU run can differ slightly
from the saved scores.

### 1. Install

Install [PyTorch](https://pytorch.org) for your CUDA version first, then:

```bash
pip install -r requirements.txt
pip uninstall -y onnxruntime onnxruntime-gpu      # insightface installs a second, CPU-only copy
pip install onnxruntime-gpu==1.22.0
python scripts/verify_setup.py                    # lists anything still missing
```

### 2. Data

Apart from the sample photos in the figures, the databases are not redistributed here. They
must be requested from their owners. EURECOM does not accept requests for KinectFaceDB from
students: a representative of the organisation has to ask.

| Database | Where |
|---|---|
| KinectFaceDB [[1]](#references) | [rgb-d.eurecom.fr](https://rgb-d.eurecom.fr/) |
| IST-EURECOM LFFD [[2]](#references) | [EURECOM](https://lffd.eurecom.fr/) and [Instituto de Telecomunicações](http://www.img.lx.it.pt/LFFD/), 50 people each |
| LFW [[5]](#references), optional | the original site is offline; see its [archived page](https://web.archive.org/web/20250105084504/https://vis-www.cs.umass.edu/lfw/) |

LFW serves to check the recogniser (99.58% ± 0.29 on its standard pairs), and for an extra
experiment that is not in the paper: [scripts_lfw/](scripts_lfw/README.md).

<details>
<summary>Expected folders, and the image cache</summary>

`Train` and `Test` are sessions 1 and 2:

```
data/
  Kinect_Face_Database/
    Train/0001/rgb_0001_s1_Neutral.bmp ...     # 52 people x 9 variations
    Test/0001/rgb_0001_s2_Neutral.bmp  ...
  LFFD_Database/
    Train/001/NFF.bmp ...                      # 100 people x 20 variations
    Test/001/NFF.bmp  ...
  lfw/
    lfw/<Person_Name>/<Person_Name>_0001.jpg ...
    pairs.txt                                  # or its CSV version, pairs.csv
```

LFFD files are renamed to the last part of their name, inside a folder per person and session:
`2D_051_1_01_NFF` (person 051, session 1) becomes `Train/051/NFF.bmp`.

The LFFD images are BMP files of about 2022×1404 (about 34 GB in total).
`scripts/build_cache.py` writes PNG copies of 1024×711, and all reported LFFD results use
them. This reduction is the same for gallery and test photos and comes before any degradation.
KinectFaceDB images are 256×256 and are used as they are.

</details>

### 3. Model weights

| Model | Where | Put it in |
|---|---|---|
| MagFace iResNet100, trained on MS1MV2 [[4]](#references) | [MagFace repository](https://github.com/IrvingMeng/MagFace) | `models/magface_iresnet100_ms1mv2.pth` (rename the downloaded file) |
| InsightFace `buffalo_l`: SCRFD detector [[3]](#references) and ArcFace recogniser [[6]](#references) | downloaded by `insightface` on first use, or from its [model zoo](https://github.com/deepinsight/insightface) | `~/.insightface/models/buffalo_l/` |

### 4. Run

Run each command once with `--dataset kinect` and once with `--dataset lffd`:

```bash
python scripts/build_cache.py    --dataset lffd               # LFFD only
python scripts/run_all.py        --dataset kinect --only 08   # choose the severities
python scripts/run_all.py        --dataset kinect             # notebooks 01 to 05

python scripts/ablation_samefamily.py --dataset kinect --force   # control teams
python scripts/seed_sensitivity.py    --dataset kinect --force   # four more seed draws
python scripts/backbone_arcface.py    --dataset kinect --force   # ArcFace
python scripts/joint_degradations.py  --dataset kinect --force   # two degradations at once
```

The severities must be chosen first, because every later step reads them from
`results/<dataset>/stress_validation/selected_agents.json`. The file used in the paper is
included. Without `--force`, the last four scripts keep the saved runs. `scripts/timing.py`
measures the time per photo.

## Repository layout

```
masface/      library: data, degradation, detection, recognition, quality, fusion, metrics
scripts/      one script per experiment
notebooks/    the main pipeline, step by step
results/      saved score matrices and settings of every run
figures/      figures of the paper, figures and film of this page
tests/        checks of the main results and of the fusion rules
scripts_lfw/  extra experiment on LFW, with lfw_id/
```

In the files, the three branches are named `agent_blur`, `agent_lighting` and
`agent_occlusion`. The paper calls them branches 1 to 3.

## Citation

```bibtex
@inproceedings{allani2026degradation,
  title     = {Degradation as Diversity: Score-Level Fusion of Complementary
               Degraded Views for Face Recognition},
  author    = {Allani, Mohsen and Ouannes, Laila and Gazzah, Sami},
  booktitle = {3rd International Conference on Artificial Intelligence and its Practical
               Applications in the Age of Digital Transformation (I2COMSAPP 2026)},
  series    = {Lecture Notes in Networks and Systems},
  publisher = {Springer},
  year      = {2026},
  note      = {To appear}
}
```

If you use the databases or the models, please cite their authors too.

## References

1. R. Min, N. Kose, J.-L. Dugelay. KinectFaceDB: A Kinect Database for Face Recognition. *IEEE Transactions on Systems, Man, and Cybernetics: Systems*, 44(11):1534–1548, 2014. [doi](https://doi.org/10.1109/TSMC.2014.2331215)
2. A. Sepas-Moghaddam, V. Chiesa, P. L. Correia, F. Pereira, J.-L. Dugelay. The IST-EURECOM Light Field Face Database. *IWBF*, 2017. [doi](https://doi.org/10.1109/IWBF.2017.7935086)
3. J. Guo, J. Deng, A. Lattas, S. Zafeiriou. Sample and Computation Redistribution for Efficient Face Detection. *ICLR*, 2022. [paper](https://openreview.net/forum?id=RhB1AdoFfGE)
4. Q. Meng, S. Zhao, Z. Huang, F. Zhou. MagFace: A Universal Representation for Face Recognition and Quality Assessment. *CVPR*, 2021. [doi](https://doi.org/10.1109/CVPR46437.2021.01400)
5. G. B. Huang, M. Ramesh, T. Berg, E. Learned-Miller. Labeled Faces in the Wild. Technical Report 07-49, University of Massachusetts, Amherst, 2007. [pdf](https://people.cs.umass.edu/~elm/papers/lfw.pdf)
6. J. Deng, J. Guo, N. Xue, S. Zafeiriou. ArcFace: Additive Angular Margin Loss for Deep Face Recognition. *CVPR*, 2019. [doi](https://doi.org/10.1109/CVPR.2019.00482)

## License

The code is under the [MIT License](LICENSE), except `masface/backbone.py`. That file is a
modified copy of the iResNet code of [MagFace](https://github.com/IrvingMeng/MagFace) and stays
under the [Apache License 2.0](LICENSES/Apache-2.0.txt). It also carries the
[MIT notice](LICENSES/MIT.txt) of
[pytorch-insightface](https://github.com/nizhib/pytorch-insightface). The changes are listed at
the top of the file.

These licences do not cover the databases, the sample face photos in `figures/` or the model
weights, which remain under the terms of their owners. The InsightFace models are available for
non-commercial research only.
