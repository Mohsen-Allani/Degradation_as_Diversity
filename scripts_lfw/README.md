# LFW identification side pipeline

Evaluates LFW as a closed-set identification benchmark under the same protocol as
KinectFaceDB and IST-EURECOM LFFD. It is a sanity check on the method, not part of
the paper's main results.

The code reuses `masface/` unchanged by patching the active dataset onto
`masface.config` at runtime. Code lives in `lfw_id/` and `scripts_lfw/`; outputs
land in `artifacts/lfw_id/`, `results/lfw_id/`, `figures/report/` and
`findings/report/`. No extra dependencies.

## Run order

```bash
cd <project root>

python scripts_lfw/01_build_split.py          # split + cached clean pass
python scripts_lfw/02_select_severities.py    # severities on held-out identities
python scripts_lfw/03_run_branches.py         # baseline + 3 branches
python scripts_lfw/04_fusion.py               # 10 strategies + significance
python scripts_lfw/05_make_report_figures.py  # figures, all 3 datasets
python scripts_lfw/06_export_tables.py        # tables, all 3 datasets
python scripts_lfw/07_degradation_strip.py    # qualitative views figure
```

Steps 1-4 are LFW only and need the GPU. Steps 5 and 6 read saved results only
and take seconds. Step 7 needs the image files on disk.

## Protocol

| | value |
|---|---|
| identities kept | more than 10 images (`--min-images 11`) |
| enrolment | 1 image per identity, highest MagFace feature norm |
| probes | every other image of that identity |
| task | closed-set identification, rank-1 |
| severity tuning | identities with 5-10 images, disjoint from the test pool |

Two placeholder columns keep the shared split schema: `session` is 0 and
`variation` is `unlabelled`, because LFW has neither. Per-variation analyses
therefore apply to Kinect and LFFD only.

## Notes

* **Enrolment bias.** Selecting the highest-quality gallery image with the same
  model that is later scored makes enrolment slightly favourable. It is the LFW
  analogue of enrolling the neutral frontal shot;
  `01_build_split.py --gallery first` reruns everything with the unbiased
  `_0001` rule as a control.
* **Identity imbalance.** LFW identities have very different image counts, so
  plain rank-1 is dominated by the largest classes. `rank-1 per person` (macro
  accuracy) is exported alongside it in `findings/report/T2_single_systems.csv`.
* **Occlusion anchors.** LFW is funnel-aligned, so the band anchors differ from
  Kinect/LFFD (`lfw_id/patch.py`, `LFW_OCCLUSION`). They keep the upper band on
  the eyes and the lower band on the mouth, never both.
* **Gallery size differs across benchmarks.** Kinect enrols 52 identities, LFFD
  100 and LFW roughly 140-160, so absolute rank-1 is not comparable across the
  three; compare the gain over the best single branch instead, which is what
  `R8_cross_gain` plots.

## Outputs

```
artifacts/lfw_id/    split.csv, split_validation.csv, clean_pass.npz,
                     templates.npz, quality_calibrator.json, composition.csv
results/lfw_id/      baseline/, agent_blur/, agent_lighting/, agent_occlusion/,
                     singles.csv, complementarity.csv, fusion_summary.csv,
                     fusion_gains.csv, fusion_significance.csv, cmc.csv,
                     stress_validation/
figures/report/      R1..R10 (PNG; add --pdf for vector)
findings/report/     T1..T4 CSV + tables.tex
```

## Re-running

Each step caches. `01` and `03` take `--force`; `02` reuses cached degraded
passes in `artifacts/lfw_id/stress_validation/runs/`, so deleting that folder is
what forces a fresh sweep. Changing a severity means re-running `03` with
`--force`, because the quality calibrator is fitted on the branch profiles.
