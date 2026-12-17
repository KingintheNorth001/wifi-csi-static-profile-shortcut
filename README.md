# The recording, not the activity: a static-profile shortcut in WiFi-CSI activity recognition

Code for the paper by Raihan Chowdhury Showrov (Department of EEE, BUET). It audits WiFi-CSI
activity-recognition benchmarks for a static-profile shortcut (the per-subcarrier mean amplitude, which
fingerprints a recording) and removes it with per-subcarrier temporal standardisation (`sc_z`).

## The fix in one line

```python
# x: [batch, antennas, subcarriers, time]; eps = 1e-2 (0.1 for CNN_w8_robust)
x_scz = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + eps)
```

## Repository layout

| Folder | What it holds |
|---|---|
| `csibench/` | CSI-Bench pool builder and training scripts (`c03`, `c06`, `c17`, `c19`, `c21`), one Kaggle cell each |
| `kaggle/` | Self-contained Kaggle cells `k01`–`k12` that produce the CSI-Bench results |
| `mmfi/` | MM-Fi cache builder, data layer, experiment queue, experiments and analyses |
| `analysis/` | Statistics and the paper figures |
| `results/` | Result tables behind the paper (`kaggle/` = CSI-Bench, `mmfi/` = MM-Fi), enough to redraw the figures |
| `figures/` | The paper figures (`python analysis/paper_figures.py` redraws them; Fig. 1 also needs the MM-Fi cache) |

## Requirements

Python 3.10+ and `pip install -r requirements.txt`. Training uses a GPU; `kaggle/k10_edge_benchmark.py` needs only a CPU.

## CSI-Bench (Kaggle)

1. Attach the Kaggle dataset `guozhenjennzhu/csi-bench` (HAR task) to a GPU notebook.
   The paper uses the current release with the `Multitask/HumanActivityRecognition` layout (accessed December 2026)
   and its official split files. Check that `csibench/c03_build_pool.py` / `kaggle/k01_split_check.py` report these counts:

   | train_id | val_id | test_id | test_cross_device | test_cross_env | test_cross_user | distinct windows |
   |---|---|---|---|---|---|---|
   | 21,473 | 4,601 | 4,602 | 9,631 | 6,650 | 12,109 | 55,684 (42,019 × 56 subcarriers, 13,665 × 232) |

   Other releases (e.g. the 39,221-window splits used by some 2026 papers) give different numbers.
2. Run `csibench/c03_build_pool.py` once to build the normalised pool with the official splits, then the
   training cells `c06`, `c17`, `c19` as needed.
3. Paste a `kaggle/k*.py` file into a cell and run it. Each one finds the pool under `/kaggle/working` or `/kaggle/input`.

## MM-Fi (local)

```bash
python mmfi/build_mmfi_cache.py /path/to/MMFi          # csi.npy + meta.npz in data/mmfi_cache (~4.4 GB); extract the zip first
python mmfi/mmfi_data.py build                         # split index for s1, s2, s3 (official) and t1 (diagnostic)
python mmfi/run_queue.py --settings s1 s2 s3 t1        # c06, c17, c19, c22; resumable
python mmfi/analysis/eval_sequence_level.py            # window- and sequence-level scores of every checkpoint
python mmfi/analysis/journal_summary_mmfi.py           # MM-Fi tables
```

Folders can be moved with the environment variables `MMFI_CACHE`, `MMFI_INDEX` and `MMFI_RUNS`.

## Script for each part of the paper

| Paper section | Script |
|---|---|
| 3.1 Static-profile-only control | `kaggle/k06_input_ablation.py` (CSI-Bench); `mmfi/experiments/c19_dg_baselines.py`, input `static_only` (MM-Fi) |
| 3.2 Profile-swap test | `kaggle/k08_shortcut_causal.py`; `mmfi/analysis/profile_swap_mmfi.py` |
| 3.3–3.5 Held-out conditions, variance decomposition, leaderboard | `kaggle/k09_profile_leaderboard.py`; `mmfi/analysis/profile_variance.py` |
| 3.3 Recording key, 10-window block and recording-disjoint splits | `kaggle/k11_recording_split.py` (first run `results/kaggle/recording_k11`: window, block, condition splits; current settings = k11b, `results/kaggle/recording_k11b`: whole recordings held out) |
| 6.1 Comparison with published results | `kaggle/k01_split_check.py`, `kaggle/k02_rescore_metrics.py` |
| 6.2 sc_z on ResNet-18, ViT, Transformer | `kaggle/k03_scz_strong_baselines.py` |
| 6.2 Per-class F1 and confusion matrices (CSI-Bench) | `analysis/per_class_csibench.py` (reads the k05/k06 `preds/` folders; set `KAGGLE_RESULTS`), output `results/kaggle/per_class` |
| 6.3 sc_z inside the official CSI-Bench code | `kaggle/k05_official_pipeline_scz.py` |
| 7 Input ablation and debiasing | `kaggle/k06_input_ablation.py`, `kaggle/k07_sp_debias.py` |
| 8 MM-Fi replication | `mmfi/run_queue.py`, `mmfi/analysis/*` |
| 8 MM-Fi per-class F1, confusions and left/right mirror errors | `mmfi/analysis/per_class_mmfi.py`, output `results/mmfi/per_class` |
| 9 Efficiency | `kaggle/k10_edge_benchmark.py` |
| Statistics and figures | `kaggle/k12_cluster_bootstrap.py` (the tests in the paper: bootstrap over recording conditions); `analysis/significance_csibench.py` (older, window-level, superseded); `analysis/paper_figures.py` |
| Cluster bootstrap over recordings, conditions and contexts (CPU, saved predictions) | `kaggle/k12_cluster_bootstrap.py`; attach the k05/k06/k07 `preds/` folders and the pool |

Seeds 42, 43 and 44 are used unless the paper says otherwise.

## Citation

Details will be added on publication.

## License

MIT License, see [LICENSE](LICENSE). The datasets keep their own licenses: CSI-Bench and MM-Fi are not redistributed here.
