# Ship re-identification from radar and optical satellite images

Given a radar image of a ship, can a model find the same vessel in a gallery of satellite images? This Python and PyTorch project compares two searches: radar images against other radar images, and radar images against a gallery containing both optical and synthetic aperture radar (SAR) imagery.

**[View the project notebook](notebooks/ship_retrieval_showcase.ipynb)** for a successful search and a missed match, shown side by side with the model’s predictions. The figures and results are visible without running code. [One-page summary](RESEARCH_SUMMARY.txt) · [Research plan](RESEARCH_PLAN.md)

## Official HOSS test results

Each cell shows mean average precision (mAP) / first-match accuracy (Rank-1), in percent. Higher values are better. Both searches use the official test split of 176 ships.

| Model | SAR → SAR | SAR → mixed gallery |
| --- | ---: | ---: |
| ResNet-18, optical + SAR fine-tuning, 120 epochs | 59.40 / 48.48 | **22.65** / 18.18 |
| ResNet-18, SAR-only fine-tuning, 60 epochs | **63.60 / 54.55** | 16.09 / **20.45** |
| ResNet-18, SAR-only fine-tuning, 120 epochs | 59.13 / 48.48 | 14.88 / 18.18 |
| Frozen DINOv3-Small | 55.12 / 48.48 | 13.01 / 18.18 |

**Gallery composition mattered.** In the additional same-sensor SAR search, 33 of 88 queries had another image of the same ship in the 190-image gallery. The best first-match count was 18/33. In the 593-image mixed gallery, all 88 queries had a match. The jointly fine-tuned model ranked the correct ship first for 16/88 queries overall, but only 1/55 when all correct matches were optical.

In the separate cross-sensor searches, the joint model scored 38.60 / 29.23 for optical → SAR and 20.58 / 11.94 for SAR → optical. Its mean mAP across those two directions was 29.59%. [Official evaluation code](scripts/run_official_sar_retrieval.py)

## Method and engineering

- **Feature engineering.** A ResNet-18 encoder pretrained on 55,654 optical/SAR image pairs combines visual features with sensor-adjusted crop width, height and aspect ratio. Optical and SAR images use separate first convolutional layers.
- **Evaluation design.** Five development folds keep each of the 361 official training ships in a single fold. The final ResNet recipes are refit on the applicable training data and scored separately on the official test. Joint and SAR-only fine-tuning used different numbers of training ships and optimizer updates. [Five-fold study](scripts/run_sar_retrieval_study.py)
- **CPU performance.** Independent folds run in parallel with cached image tensors and per-epoch checkpoints. In a separate TransOSS inference benchmark with cached gallery embeddings, dynamic INT8 reduced median optical → SAR query latency from 195.6 ms to 80.2 ms, with a 0.62 percentage-point drop in mAP. [Benchmark notebook](notebooks/experiments/04_int8_transoss_quantization.ipynb)

## Run locally

On 64-bit Windows, install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root, install the locked Python 3.12 environment:

```powershell
uv sync --locked --group training --python 3.12
```

<details>
<summary>Download HOSS and run the published TransOSS baseline</summary>

```powershell
New-Item -ItemType Directory -Path .local -Force | Out-Null
curl.exe -fL "https://zenodo.org/records/15860212/files/HOSS.zip?download=1" -o .local/HOSS.zip
curl.exe -fL "https://huggingface.co/Alioth2000/TransOSS/resolve/main/HOSS_TransOSS.pth" -o .local/HOSS_TransOSS.pth
git clone --no-tags https://github.com/Alioth2000/Hoss-ReID.git .local/hoss-reid-upstream
git -C .local/hoss-reid-upstream checkout --detach bd9b9028e8690c0929ada06beead500acde19aca
```

Open the [baseline notebook](notebooks/03_hoss_baseline.ipynb) in VS Code and select the project’s `.venv` as its Python kernel.

</details>

<details>
<summary>Prepare the ResNet encoder and reproduce the retrieval study</summary>

Download the HOSS archive using the commands above. Install 7-Zip and put `7z.exe` on PATH (or set `SEVEN_ZIP` to its full path). The two pretraining volumes require about 7.3 GB plus space for extraction.

```powershell
curl.exe -fL "https://zenodo.org/records/15860212/files/pretrain_data.zip?download=1" -o .local/pretrain_data.zip
curl.exe -fL "https://zenodo.org/records/15860212/files/pretrain_data.z01?download=1" -o .local/pretrain_data.z01
uv run --locked --group training python scripts/prepare_resnet_encoder.py
```

The showcase comparison also requires the timm DINOv3-Small LVD-1689M checkpoint at `.local/dinov3-small/model.safetensors`. The [DINOv3 comparison notebook](notebooks/experiments/13_sar_open_set_encoder_comparison.ipynb) includes the download code. Verify inputs before starting the official refits:

```powershell
uv run --locked --group training python scripts/run_official_sar_retrieval.py --check-only
uv run --locked --group training python scripts/run_official_sar_retrieval.py
```

Results are written under `.local/official_sar_retrieval/`. Earlier Optuna studies, pooled-fold experiments and model comparisons are documented in the [experiment tracker](EXPERIMENT_TRACKER.md).

</details>

## Data and reference

[HOSS dataset](https://zenodo.org/records/15860212) · [Wang et al., ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_Cross-modal_Ship_Re-Identification_via_Optical_and_SAR_Imagery_A_Novel_ICCV_2025_paper.html) · [Original TransOSS implementation](https://github.com/Alioth2000/Hoss-ReID)
