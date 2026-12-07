# SunCheck: Label-Free Auditing of Monocular Depth with Sun Shadows

Code and results for the paper **"Where Is the Depth Wrong? Explainable and Anytime-Valid Auditing of Monocular
Depth with Sun Shadows"** (R. Noor; manuscript in preparation).

## What this research does

Self-driving cars and roadside cameras increasingly estimate **depth from a single image** (monocular depth).
In the field there is usually no laser scanner to tell whether that depth is right. This project asks whether
**the sun can serve as a free reference**:

1. The car's **GPS position and the time** give the exact direction of the sun.
2. If the predicted depth map is correct, rebuilding the scene in 3D and **lighting it with that sun** should
   cast shadows on the road **where the camera actually sees shadows**.
3. Comparing the rendered and observed shadows therefore checks the depth map **without any labels**.

<p align="center">
  <img src="figures/teaser.png" width="520" alt="Sun direction from GPS and time, observed shadow, and shadows rendered from depth">
</p>

The work has four parts:

- **Theory: what shadows can and cannot see.** Shadows never reveal the overall scale of a depth map, a focal
  length error looks exactly like a sun direction error, and a driving camera's narrow view hides the objects
  (trees, buildings) that cast most road shadows. A naive overlap score is therefore misleading.
- **SunCheck: a test built on that theory.** Each road pixel is rendered as *shadow*, *lit* or *undetermined*
  (when the object casting the shadow is out of view), and agreement is scored only where the answer is known.
  On 600 KITTI and 664 PandaSet frames, SunCheck ranks four modern depth models in the same order as a laser
  scanner, using no ground truth at all.
- **SunCheck-X: where is the depth wrong?** Every road pixel is traced to the surface that decides its shadow,
  and the score is split *exactly* over the image (the pixel contributions add up to the score, from one
  rendering). A per-caster score ranks the objects the sun contradicts, and a counterfactual says whether a
  blamed object should move nearer or farther.
- **An alarm you can trust.** A conformal test martingale turns the weak per-frame evidence into an alarm whose
  false-alarm probability stays below a chosen level however long a camera is watched, provided the evidence is
  pooled per drive.

<p align="center">
  <img src="figures/qualitative.png" width="900" alt="KITTI frames where SunCheck agrees best and worst with the observed shadow">
  <br><sub>KITTI frames where SunCheck agrees best (top) and worst (bottom) with the observed shadow.
  Red = rendered shadow, yellow = lit, grey = undetermined. Images: KITTI raw data, CC BY-NC-SA 3.0.</sub>
</p>

## Key results

| Question | Answer |
|---|---|
| Can shadows see metric scale? | **No.** Scale is invisible to a sun at infinity (Prop. 1, verified pixel for pixel on KITTI depth maps). |
| Can one frame see a 20–40 % focal or depth-compression error? | **No.** Such errors equal a sun error of a few degrees; the true value is best in about 10 % of frames (chance 20 %). |
| Does a naive overlap (IoU) check work? | **No.** IoU is won by the larger rendered shadow and never reproduces the laser ranking of depth models. |
| Is there a signal with SunCheck? | **Yes.** AUC 0.71 on 600 KITTI frames with no shadow detector (chance 0.5). |
| Does it rank depth models like a laser scanner? | **Yes, by shape.** Same order as the LiDAR shape error in 98 % of drive bootstrap resamples (KITTI) and 100 % (PandaSet, high sun). |
| Does a better shadow detector help? | It raises agreement (AUC 0.75 KITTI, 0.86 PandaSet day) but **not** the ranking; plain road darkness stays the best observation. |
| Does it work at a low sun? | Only weakly: learned detectors degrade (0.51–0.60), road darkness gives 0.67, and the test is rarely defined. |
| Can it calibrate the camera? | Coarsely: pooling 160 frames estimates the effective focal factor to about 21 %, with a bias that depends on the sun regime. |
| Does SunCheck-X find an object whose depth is wrong? | **About half the time** on random streets (46 % top-1 among ~4 casters, chance 29 %), as often as a perturbation baseline that needs one rendering per object. |
| Does it point at real depth errors on KITTI? | **Weakly.** Blamed pixels have a larger laser error than credited ones, but depth-edge and distance priors localise errors better and the sun adds nothing to them. |
| Does the monitor's false-alarm bound hold on real data? | **Per drive, yes; per frame, no.** Frames of one drive are not exchangeable, and treating them as such multiplies false alarms several times. |
| What does the monitor detect? | A silent depth-model swap and depth compression on PandaSet; a 30 % focal error hardly at all, as the theory predicts. |

Every number in the paper is generated from the result files in `outputs/study/`.

## Figures

All result figures are in [`figures/`](figures): PNG copies of the PDF figures written by step 5 below.

<table>
<tr>
<td width="50%"><img src="figures/kitti_coverage.png" alt="SunCheck AUC by road coverage on KITTI"><br>
<sub><b>KITTI:</b> SunCheck agrees with the observed shadow (AUC above the 0.5 chance line) for every
shadow observation and every amount of road coverage.</sub></td>
<td width="50%"><img src="figures/panda_coverage.png" alt="SunCheck AUC by road coverage on PandaSet"><br>
<sub><b>PandaSet:</b> the same test on another country, camera and season, with parameters unchanged.</sub></td>
</tr>
<tr>
<td><img src="figures/kitti_calib_n.png" alt="Focal calibration error versus number of frames"><br>
<sub><b>Calibration:</b> pooling more frames lowers the error of the estimated focal factor (about 21 % at 160 frames).</sub></td>
<td><img src="figures/bias.png" alt="Pooled focal estimate for each score"><br>
<sub><b>Scores compared:</b> the pooled focal estimate of IoU flips with the side of the sun (0.6 vs 1.7); SunCheck removes most of that gap.</sub></td>
</tr>
</table>

| Figure | Shows |
|---|---|
| [`teaser.png`](figures/teaser.png) | The idea: observed shadow and shadows rendered from depth under the GPS sun |
| [`qualitative.png`](figures/qualitative.png) | KITTI frames where SunCheck agrees best and worst |
| [`explain.png`](figures/explain.png) | SunCheck-X on KITTI: rendering, pixel contributions and caster blame, with the laser error for reference |
| [`synthetic.png`](figures/synthetic.png) | Synthetic street with exact depth and shadows; overlap scores peak at the wrong depth |
| [`coverage.png`](figures/coverage.png) | Why overlap scores fail: compressed depth casts more shadow, and a depth error acts like a sun error |
| [`bench.png`](figures/bench.png) | Random-street benchmark: how often each score finds the true geometry |
| [`kitti_study.png`](figures/kitti_study.png) | Pilot KITTI study: overlap scores for four depth models under each corruption |
| [`kitti_v2.png`](figures/kitti_v2.png) | KITTI: score change under scale, shape, focal and sun errors |
| [`kitti_coverage.png`](figures/kitti_coverage.png), [`panda_coverage.png`](figures/panda_coverage.png) | SunCheck AUC by road coverage (KITTI, PandaSet) |
| [`calib.png`](figures/calib.png) | Per-drive focal estimates, IoU versus SunCheck |
| [`kitti_calib_n.png`](figures/kitti_calib_n.png), [`panda_calib_n.png`](figures/panda_calib_n.png) | Calibration error versus the number of frames pooled |
| [`bias.png`](figures/bias.png) | Pooled focal estimate of each score, sun ahead versus behind |

## Repository layout

```
sun-shadow-3d/
├── src/                     library code (importable after `sys.path.insert(0, "src")`)
│   ├── suncheck.py          public API: check, compare, calibrate_focal, sun_in_camera_frame
│   ├── explain.py           SunCheck-X: ray-to-caster tracing, exact AUC decomposition, blame, counterfactual
│   ├── monitor.py           conformal p-values, mixture test martingale, Shiryaev-Roberts e-detector
│   ├── observability.py     three-state amodal renderer, AUC score, coverage, observation fusion
│   ├── shadows.py           screen-space shadow rendering from a depth map
│   ├── sun.py               sun position (pvlib) and its direction in the camera frame
│   ├── corruptions.py       scale / shape / focal / sun corruptions and the focal grid
│   ├── synthetic.py         exact synthetic street scenes (ray-cast depth and shadows)
│   ├── kitti.py, pandaset.py  dataset readers (poses, calibration, LiDAR depth)
│   ├── depth_models.py      Depth Anything V2 S/L, Depth Pro, MoGe-2-L behind one predict()
│   ├── scene.py             road segmentation and shadow observations
│   └── shadow_net.py        SegFormer shadow detectors (v1: ISTD; v2: SBU+ISTD, low-sun augmentation)
├── scripts/                 experiment pipeline (see "Reproducing the paper")
├── tests/                   pytest suite (no dataset download or GPU needed)
├── notebooks/               pilot study 01–06 with outputs (sun direction, rendered shadows, corruptions,
│                            synthetic identifiability, KITTI study, coverage bias)
├── kaggle/                  Kaggle kernel template used by the build scripts
├── outputs/study/           result tables (CSV) behind every number in the paper
└── figures/                 result figures (PNG), also used in this README
```

## Installation

Python 3.12. Everything except the depth models and detector training runs on a CPU.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest          # 53 tests
.venv/bin/ruff check src scripts tests
```

## Quick start

SunCheck needs a depth map, the camera intrinsics `K`, a road (receiver) mask, an observed shadow score and
the sun in the camera frame (or GPS, UTC time and the camera heading). Read the AUC (0.5 = no agreement
beyond chance) together with the coverage.

```python
import sys; sys.path.insert(0, "src")
import suncheck

s = suncheck.sun_in_camera_frame(lat, lon, "2011-09-26 09:02:25", heading_deg=12.0)
r = suncheck.check(depth, K, s, road_mask, suncheck.darkness_score(image, road_mask))
print(r.auc, r.coverage)             # r.state: 1 shadow, 0 lit, -1 undetermined

# compare depth models on the pixels that all of them determine
suncheck.compare({"model A": (depth_a, K, s), "model B": (depth_b, K, s)}, road_mask, score)

# coarse effective focal factor, pooled over many frames
k_hat, curve = suncheck.calibrate_focal(frames, bias=0.79)
```

Command line:

```bash
python scripts/suncheck_cli.py --depth depth.npy --road road.png --image image.png \
    --K 721.5 721.5 609.6 172.9 --lat 49.011 --lon 8.416 --time "2011-09-26 09:02:25" --heading 12 --png states.png
```

## Reproducing the paper

Heavy steps (depth models, detector training, the 600 + 664 frame evaluations) run on Kaggle kernels; the
`kaggle_*.py` scripts build each kernel. `<user>` is your Kaggle username.

**1. Cache frames, masks and depth** (GPU)

```bash
python scripts/kaggle_cache.py <user>        && kaggle kernels push -p kaggle/build/sun-shadow-cache        # KITTI (cache_kitti.py)
python scripts/kaggle_cache_panda.py <user>  && kaggle kernels push -p kaggle/build/sun-shadow-cache-panda  # PandaSet (cache_pandaset.py)
```

**2. Shadow detector v2** (GPU; trained on SBU + ISTD, design fixed on their test sets only)

```bash
python scripts/kaggle_detector.py <user> && kaggle kernels push -p kaggle/build/sun-shadow-detector-v2
# runs train_detector.py (weights + balanced error rates) and reprob.py (v2 probabilities for every cached frame)
```

**3. Evaluate SunCheck** (CPU, sharded over Kaggle kernels or run locally)

```bash
python scripts/kaggle_eval_shards.py <user> 5 0 1 2 3 4 --v2                 # KITTI
python scripts/kaggle_eval_shards.py <user> 4 0 1 2 3 --data=panda --v2      # PandaSet
python scripts/shadow_eval.py --cache outputs/cache --prob2 outputs/v2/prob2_kitti --out outputs/study/kitti_eval_h20.csv
python scripts/pixel_metrics.py --prob2 outputs/v2/prob2_kitti                # pixel-level agreement
python scripts/synthetic_benchmark.py --scenes 400 --tag _h20                 # random streets
python scripts/kaggle_synthetic_h.py <user>                                   # caster-height ablation
```

**4. LiDAR reference and theory checks**

```bash
python scripts/lidar_reference.py            # KITTI
python scripts/lidar_panda.py --cache outputs/cache_panda --out outputs/study/panda_lidar.csv
python scripts/verify_theory.py              # propositions on real depth maps
```

**5. Explanations and monitoring** (CPU)

```bash
python scripts/explain_benchmark.py --scenes 240              # planted culprits on random streets
python scripts/lidar_maps.py                                  # laser depth per cached KITTI frame
python scripts/explain_kitti.py                               # SunCheck-X against the laser
python scripts/monitor_study.py --data kitti --evals "outputs/kaggle_eval_s*/kitti_eval_shard.csv"
python scripts/monitor_study.py --data panda --evals "outputs/kaggle_evalp_s*/kitti_eval_shard.csv"
python scripts/make_explain_figure.py --out figures/explain.pdf
```

The monitor reads the per-frame evaluations of step 3 (the outputs of the `sun-shadow-eval-*` kernels).

**6. Tables and figures**

```bash
python scripts/make_paper_numbers.py         # pilot numbers
python scripts/make_v2_results.py outputs/study/kitti_eval_v1only_h20.csv   # benchmark and KITTI
python scripts/make_paper_figures.py && python scripts/make_qualitative.py
```

The generators write LaTeX tables and PDF figures to `paper_tits/gen` and `paper_tits/fig`; the manuscript
itself is not part of this repository.

`make_v2_results.py` reads the KITTI evaluation with the original observations only (Net and Dark), i.e. the
output of `shadow_eval.py` run without `--prob2`, saved as `kitti_eval_v1only_h20.csv`. With the full
`kitti_eval_h20.csv` (which also holds Net-v2 and Fused) a few bootstrap bounds move in the third decimal.

The pilot study (`notebooks/`, `scripts/shadow_study.py`, `scripts/kaggle_build.py`) shows why a naive
overlap check fails on KITTI; it motivated SunCheck and supplies the pilot numbers of the paper.

## Data and licenses

| Dataset | Use | License |
|---|---|---|
| [KITTI raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) | 600 frames, 40 drives | CC BY-NC-SA 3.0 |
| [PandaSet](https://pandaset.org) | 664 frames, independent validation | CC BY 4.0 |
| ISTD | shadow detector training | research use |
| SBU Shadow | shadow detector v2 training | non-commercial research use |

No dataset, cached frame or model weight is stored in this repository; the scripts download or read them.
The example images in `figures/` show KITTI frames (CC BY-NC-SA 3.0).

The code is released under the [MIT License](LICENSE). The datasets keep their own licenses above
(KITTI and SBU allow non-commercial use only).

## Citation

```bibtex
@misc{noor2026suncheck,
  title   = {Where Is the Depth Wrong? Explainable and Anytime-Valid Auditing of Monocular Depth with Sun Shadows},
  author  = {Noor, Rabeya},
  note    = {manuscript in preparation},
  year    = {2026}
}
```
