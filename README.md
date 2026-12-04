# Efficient Cross-Modal Ship Re-Identification

This project studies the accuracy and cost of matching ship crops across optical and synthetic aperture radar (SAR) imagery on a CPU. It uses the published HOSS ReID benchmark as a retrospective, offline evaluation.

## Trained models on HOSS

**Which scores can be compared with the original study?** Use results measured on the official HOSS queries and galleries, matching the search direction and metric. On that split, the pair-pretrained ResNet-18 refitted for 36 epochs scored **30.89% optical → SAR mAP** and **17.48% SAR → optical mAP**. Our evaluation of the published TransOSS checkpoint scored **48.88%** and **38.78%**, respectively. The table below also records the earlier ResNet-18 training recipe. [Official ResNet-18 runner](scripts/run_official_resnet_baseline.py)

Use the five-fold scores for comparisons **within the same folds**. The earlier experiments pooled all 537 ships and built a new query set and gallery in each fold. The raw-versus-denoised SAR experiment uses a different set of five folds drawn solely from the 361 official training ships, reserving the 176 official test ships. Its scores measure development performance. [SAR preprocessing comparison](scripts/compare_training_sar.py)

Experiment 15 completed 24 training runs. Each model was trained once on the official split and once per fold in five-fold cross-validation. ResNet-18 had the highest cross-sensor mAP of the four trained models in both protocols below. The published TransOSS checkpoint led on the official benchmark.

| Model | Official optical → SAR mAP | Official SAR → optical mAP | Five-fold optical → SAR mAP | Five-fold SAR → optical mAP |
| --- | ---: | ---: | ---: | ---: |
| Published TransOSS | **48.88%** | **38.78%** | — | — |
| ResNet-18 | 23.13% | 18.67% | **34.07%** | **31.06%** |
| DINOv3-Small | 18.66% | 15.57% | 23.41% | 20.10% |
| ViT-Base | 10.23% | 10.87% | 16.83% | 14.40% |
| DEEN | 21.29% | 14.10% | 20.87% | 21.43% |

The official runs reserved all 176 benchmark test ships for evaluation. Cross-validation pooled the original train and test ships, trained a fresh model for each fold, and evaluated each ship once in its held-out fold. The two evaluations use different galleries. Use the official columns for comparisons with published TransOSS. [Experiment tracker and split details](EXPERIMENT_TRACKER.md) · [Training notebook](notebooks/experiments/15_hoss_four_model_training.ipynb)

### Sensor-specific ResNet-18 stems on five official-training folds

Both variants used the same five validation folds drawn from the 361 official training ships. Values are unweighted fold means in percent. Direction columns show mAP / Rank-1. Cross-sensor mAP averages the two cross-sensor directions equally.

| Stem variant | Epoch | Cross-sensor mAP | Optical → SAR | SAR → optical | SAR → SAR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native geometry | 60 | 46.86 | 47.11 / 35.18 | 46.60 / 39.92 | 62.24 / 50.40 |
| Native geometry | 120 | **49.35** | 49.56 / 36.81 | 49.14 / 43.81 | 63.56 / 51.32 |
| SAR denoising | 60 | 46.19 | 46.51 / 34.08 | 45.88 / 37.94 | 57.28 / 42.72 |
| SAR denoising | 120 | 46.56 | 46.06 / 32.58 | 47.05 / 40.68 | 57.21 / 42.05 |

Extending training from 60 to 120 epochs improved geometry cross-sensor mAP on all five folds (+2.49 points on average). At 60 epochs the raw-image stem alone scored 46.97%. Its five-fold 120-epoch control and the official 176-ship test scores for both combinations are still pending. The additional same-sensor SAR search excluded self-matches. Eligible/total SAR queries were 74/101, 70/97, 84/104, 64/94 and 60/92, with respective gallery sizes of 101, 97, 104, 94 and 92. [Five-fold controls](scripts/run_resnet_variants_five_fold.py) · [Stem combinations](scripts/run_resnet_stem_combinations.py)

### Optical/SAR pretraining and ResNet-18 fine-tuning on pooled folds

Each ResNet-18 started from ImageNet weights and completed one contrastive epoch over 55,654 optical/SAR pairs. We compared pretraining batches of 8 and 16 pairs on the same five held-out HOSS folds. Within each fold, both runs used the same learning rate and tested fine-tuning batches of 4 and 8 ships for up to 60 epochs. Inner validation selected the batch and checkpoint by mean mAP across the two cross-sensor directions, with early stopping after 10 epochs without improvement.

Scores are query-weighted percentages. Each cell gives **mAP / Rank-1**.

| Model | All-to-all (1,668 queries) | Optical to SAR (815) | SAR to optical (449) |
| --- | ---: | ---: | ---: |
| ResNet-18, 8 pairs per pretraining batch | 49.22 / 56.18 | 40.41 / 28.96 | 36.27 / 28.06 |
| ResNet-18, 16 pairs per pretraining batch | 45.81 / 53.06 | 37.57 / 25.28 | 33.94 / 27.39 |
| TransOSS, same five folds | 54.15 / 65.65 | 43.66 / 32.52 | 41.46 / 33.41 |

The 8-pair model led the 16-pair model in four of five folds in each cross-sensor direction. Its aggregate mAP lead was 2.84 percentage points for optical to SAR and 2.34 for SAR to optical. The selected epochs in fold order were 47, 48, 27, 29 and 40 for 8 pairs, and 25, 29, 21, 28 and 38 for 16 pairs. Doubling the pretraining batch roughly halved the number of weight updates in the one-epoch budget. [Fine-tuning experiment](scripts/run_pairs16_finetuning.py) · [Eight-pair comparison](scripts/run_resnet_tuning.py)

**CPU training speed.** We timed one epoch in each of two folds, including validation and checkpoint writes. A single four-thread worker took 64.0 seconds. Caching resized, normalized HOSS tensors in RAM reduced that time to 56.7 seconds. An eight-thread worker with the cache took 42.1 seconds. Two concurrent four-thread workers with a cache per worker finished in 36.5 seconds, a 43% reduction in elapsed time for this pilot workload. Random horizontal flips still ran during training. The 16-pair fine-tuning experiment used this last configuration.

### ResNet-18 pretraining duration on pooled folds

We trained two encoders from ImageNet weights on the same 55,654 optical/SAR pairs. We saved the 8-pair encoder after epochs 1, 2 and 3 and the 16-pair encoder after epochs 1 and 2. Each of the five snapshots was fine-tuned independently on all five HOSS folds. Within each fold we reused the learning rate and ship batch size from the earlier 8-pair experiment for every snapshot. This also explains why the 16-pair, one-epoch scores differ from the preceding experiment, which selected the ship batch size separately for that encoder. The 25 fine-tuning runs and both pretraining runs took 10 h 8 min in total. [Experiment script](scripts/run_pair_epoch_study.py)

Each cell gives test **mAP (%)**, weighted by the number of scored queries per fold.

| Pairs per pretraining batch | Pretraining epochs | All-to-all (1,668 queries) | Optical to SAR (815) | SAR to optical (449) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 49.22 | 40.41 | 36.27 |
| 8 | 2 | 50.46 | 40.41 | 36.33 |
| 8 | 3 | 47.51 | 39.45 | 36.21 |
| 16 | 1 | 46.76 | 37.71 | 33.34 |
| 16 | 2 | 47.61 | 37.67 | 35.04 |

With 8 pairs per batch, a second epoch raised all-to-all mAP by 1.25 percentage points. Cross-sensor mAP changed by less than 0.01 points for optical to SAR and by 0.06 points for SAR to optical. The third epoch scored lower than the second in all three protocols. At nearly equal update counts (6,957 vs. 6,958), 8 pairs for one epoch led 16 pairs for two epochs by 2.74 points for optical to SAR and 1.24 points for SAR to optical.

## CPU results

At **256 × 128**, dynamic INT8 made complete queries **2.44–2.56× faster**, with mAP drops of **0.62 percentage points** for optical → SAR and **2.04 points** for SAR → optical. Both methods used the same query and gallery splits, with gallery embeddings cached in RAM.

| Protocol | Model | Median query latency | Rank‑1 | mAP |
| --- | --- | ---: | ---: | ---: |
| Optical → SAR | FP32 | 195.6 ms | 33.85% | 48.88% |
| Optical → SAR | Dynamic INT8 | 80.2 ms | 32.31% | 48.26% |
| SAR → Optical | FP32 | 228.4 ms | 29.85% | 38.78% |
| SAR → Optical | Dynamic INT8 | 89.3 ms | 25.37% | 36.73% |

Measured on an Intel Core Ultra 7 255H using four PyTorch intra-op threads and oneDNN for INT8. Query latency includes reading the TIFF, preprocessing, encoding, scoring, and sorting. [INT8 experiment notebook](notebooks/experiments/04_int8_transoss_quantization.ipynb)

### Embedding compression with PCA

PCA fitted on 1,062 valid HOSS training crops cut gallery vector storage in half at 384 dimensions and kept mAP within one percentage point on all three official test protocols. Storage counts the float32 vectors, excluding the shared PCA projection matrix.

| Embedding | Bytes per vector | All-to-all mAP | Optical → SAR mAP | SAR → Optical mAP |
| --- | ---: | ---: | ---: | ---: |
| Original 768 | 3,072 | 57.38% | 48.88% | 38.78% |
| PCA 384 | 1,536 | 56.83% | 49.83% | 38.29% |

After encoding, projecting and ranking at 384 dimensions took **0.181–0.222 ms** per query across the protocols, versus **0.083–0.186 ms** for ranking the original vectors. The projection made the post-encoding step slower in each protocol at every size tested. PCA is a storage trade-off on these galleries. [PCA experiment notebook](notebooks/experiments/05_pca_embedding_dimensions.ipynb)

## Windows setup

Use 64-bit Windows, Git, and [uv](https://docs.astral.sh/uv/getting-started/installation/). Open PowerShell in the repository root and run the following commands. `uv` creates `.venv` with Python 3.12 and installs the versions in `uv.lock`, including the CPU builds of PyTorch and Torchvision.

```powershell
uv sync --locked --python 3.12
uv run --locked python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); assert torch.version.cuda is None"
```

### Local data and model

In a fresh clone, download the HOSS archive and fine-tuned checkpoint and check out the authors' model code at the revision used for the baseline. The notebooks read the archive directly. [HOSS ReID dataset](https://zenodo.org/records/15860212) · [TransOSS checkpoint](https://huggingface.co/Alioth2000/TransOSS/blob/main/HOSS_TransOSS.pth)

```powershell
New-Item -ItemType Directory -Path .local -Force | Out-Null
curl.exe -fL "https://zenodo.org/records/15860212/files/HOSS.zip?download=1" -o .local/HOSS.zip
curl.exe -fL "https://huggingface.co/Alioth2000/TransOSS/resolve/main/HOSS_TransOSS.pth" -o .local/HOSS_TransOSS.pth
git clone --no-tags https://github.com/Alioth2000/Hoss-ReID.git .local/hoss-reid-upstream
git -C .local/hoss-reid-upstream checkout --detach bd9b9028e8690c0929ada06beead500acde19aca
```

### Reproduce the ResNet-18 Optuna study and official refit

Install the locked training dependencies and download both volumes from the authors' [HOSS ReID record](https://zenodo.org/records/15860212). Install 7-Zip and put `7z.exe` on PATH, or set `SEVEN_ZIP` to its full path. The earlier setup command downloads `HOSS.zip`.

```powershell
uv sync --locked --group training --python 3.12
curl.exe -fL "https://zenodo.org/records/15860212/files/pretrain_data.zip?download=1" -o .local/pretrain_data.zip
curl.exe -fL "https://zenodo.org/records/15860212/files/pretrain_data.z01?download=1" -o .local/pretrain_data.z01
uv run --locked --group training python scripts/prepare_resnet_encoder.py
uv run --locked --group training python scripts/run_optuna_screening.py check
uv run --locked --group training python scripts/run_official_trial33.py --check-only
```

The two pretraining volumes total about 7.3 GB and require additional extraction space. The preparation script verifies their checksums, extracts the paired crops, and trains one contrastive epoch from ImageNet ResNet-18 weights. It saves the encoder and its checksum under `.local/`. An existing historical encoder at the original path is also accepted after checksum verification. A regenerated encoder's bytes and scores can vary with the hardware and numerical libraries.

The screening runner recreates its development split from the verified HOSS archive. Run `uv run --locked --group training python scripts/run_optuna_screening.py screen` for the 40-trial study, then use `confirm` in place of `screen` if you want five-fold confirmation. Run `uv run --locked --group training python scripts/run_official_trial33.py` to reproduce the frozen trial 33 recipe on the official test. The older five-fold Optuna runner (`run_raw_optuna.py`) reads historical baseline results and is retained for that experiment. [Experiment details](EXPERIMENT_TRACKER.md)

### Run the baseline in VS Code

Install the VS Code **Python** and **Jupyter** extensions. In the notebook kernel picker, select **Python Environments** and choose `.venv\Scripts\python.exe`. To make the project environment available as a named kernel, run the following command and select **ShipReID (project .venv, CPU)** under **Jupyter Kernels**. [VS Code kernel selection](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management)

```powershell
uv run --locked python -m ipykernel install --user --name shipreid-project --display-name "ShipReID (project .venv, CPU)"
```

Run [EDA](notebooks/01_hoss_eda.ipynb) to inspect sample crops, then the [CPU smoke test](notebooks/02_transoss_cpu_smoke_test.ipynb) to verify that the two example crops produce valid 768-value embeddings. Run the [HOSS baseline](notebooks/03_hoss_baseline.ipynb) from top to bottom for Rank‑1, Rank‑5, and mAP on all three official protocols. The final cell saves the scores for the [results summary](notebooks/results_summary.ipynb).

## Notebooks and results

- [EDA](notebooks/01_hoss_eda.ipynb), [CPU smoke test](notebooks/02_transoss_cpu_smoke_test.ipynb), and [HOSS baseline](notebooks/03_hoss_baseline.ipynb) are the starting notebooks.
- [Experiments](notebooks/experiments/) cover input resolution, reranking, complete-query latency with a cached gallery, INT8 quantization, and PCA embedding compression. Shared retrieval code lives in `src/shipreid/`.
- The benchmark notebooks save JSON records in `.local/results/`. Use **Save this run** when present. The [results summary](notebooks/results_summary.ipynb) reads the records and compares accuracy and recorded timings.

## References

- Wang et al., [Cross-modal Ship Re-Identification via Optical and SAR Imagery: A Novel Dataset and Method](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_Cross-modal_Ship_Re-Identification_via_Optical_and_SAR_Imagery_A_Novel_ICCV_2025_paper.html), ICCV 2025.
- [Official HOSS ReID and TransOSS implementation](https://github.com/Alioth2000/Hoss-ReID).
