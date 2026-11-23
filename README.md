# Efficient Cross-Modal Ship Re-Identification

This project studies the accuracy and cost of matching ship crops across optical and synthetic aperture radar (SAR) imagery on a CPU. It uses the published HOSS ReID benchmark as a retrospective, offline evaluation.

## CPU results

At **256 × 128**, dynamic INT8 made complete queries **2.44–2.56× faster**, with mAP drops of **0.62 percentage points** for optical → SAR and **2.04 points** for SAR → optical. Both methods used the same query and gallery splits, with gallery embeddings cached in RAM.

| Protocol | Model | Median query latency | Rank‑1 | mAP |
| --- | --- | ---: | ---: | ---: |
| Optical → SAR | FP32 | 195.6 ms | 33.85% | 48.88% |
| Optical → SAR | Dynamic INT8 | 80.2 ms | 32.31% | 48.26% |
| SAR → Optical | FP32 | 228.4 ms | 29.85% | 38.78% |
| SAR → Optical | Dynamic INT8 | 89.3 ms | 25.37% | 36.73% |

Measured on an Intel Core Ultra 7 255H using four PyTorch intra-op threads and oneDNN for INT8. Query latency includes reading the TIFF, preprocessing, encoding, scoring, and sorting. [INT8 experiment notebook](notebooks/experiments/04_int8_transoss_quantization.ipynb)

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

### Run the baseline in VS Code

Install the VS Code **Python** and **Jupyter** extensions. In the notebook kernel picker, select **Python Environments** and choose `.venv\Scripts\python.exe`. To make the project environment available as a named kernel, run the following command and select **ShipReID (project .venv, CPU)** under **Jupyter Kernels**. [VS Code kernel selection](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management)

```powershell
uv run --locked python -m ipykernel install --user --name shipreid-project --display-name "ShipReID (project .venv, CPU)"
```

Run [EDA](notebooks/01_hoss_eda.ipynb) to inspect sample crops, then the [CPU smoke test](notebooks/02_transoss_cpu_smoke_test.ipynb) to verify that the two example crops produce valid 768-value embeddings. Run the [HOSS baseline](notebooks/03_hoss_baseline.ipynb) from top to bottom for Rank‑1, Rank‑5, and mAP on all three official protocols. The final cell saves the scores for the [results summary](notebooks/results_summary.ipynb).

## Notebooks and results

- [EDA](notebooks/01_hoss_eda.ipynb), [CPU smoke test](notebooks/02_transoss_cpu_smoke_test.ipynb), and [HOSS baseline](notebooks/03_hoss_baseline.ipynb) are the starting notebooks.
- [Experiments](notebooks/experiments/) cover input resolution, reranking, complete-query latency with a cached gallery, and INT8 quantization. Shared retrieval code lives in `src/shipreid/`.
- The benchmark notebooks save JSON records in `.local/results/`. Use **Save this run** when present. The [results summary](notebooks/results_summary.ipynb) reads the records and compares accuracy and recorded timings.

## References

- Wang et al., [Cross-modal Ship Re-Identification via Optical and SAR Imagery: A Novel Dataset and Method](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_Cross-modal_Ship_Re-Identification_via_Optical_and_SAR_Imagery_A_Novel_ICCV_2025_paper.html), ICCV 2025.
- [Official HOSS ReID and TransOSS implementation](https://github.com/Alioth2000/Hoss-ReID).
