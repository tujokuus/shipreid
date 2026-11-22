# Efficient Cross-Modal Ship Re-Identification

This project studies the accuracy and cost of matching ship crops across optical and synthetic aperture radar (SAR) imagery on a CPU. It uses the published HOSS ReID benchmark as a retrospective, offline evaluation.

## Phase 1

1. Run the fine-tuned TransOSS checkpoint on Windows with CPU-only PyTorch. Start with one optical crop and one SAR crop at the official 256 × 128 input size.
2. Preserve the official preprocessing, train/query/gallery splits, and gallery distractors. Compare Rank-1, Rank-5, and mean average precision for all-to-all, optical-to-SAR, and SAR-to-optical retrieval.
3. Measure embedding latency, batch throughput, and peak process memory where available. Time cached gallery search separately and record the CPU, thread count, batch size, and software versions.

Phase 1 is planned. This repository does not yet contain an inference pipeline or measured results.

## Data and model

- The [HOSS ReID dataset](https://zenodo.org/records/15860212) lists `HOSS.zip` as the evaluation archive. Extract it locally under `data/` when setting up the baseline.
- The [TransOSS model repository](https://huggingface.co/Alioth2000/TransOSS) hosts the fine-tuned `HOSS_TransOSS.pth` checkpoint. Store it locally under `weights/`.
- The authors' multi-gigabyte pretraining dataset is outside the scope of Phase 1.

After reproducing the baseline, the first planned experiment is a single smaller input size, provided the checkpoint's positional embeddings can be adapted. The comparison will report CPU latency and cross-modal retrieval accuracy together.

## References

- Wang et al., [Cross-modal Ship Re-Identification via Optical and SAR Imagery: A Novel Dataset and Method](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_Cross-modal_Ship_Re-Identification_via_Optical_and_SAR_Imagery_A_Novel_ICCV_2025_paper.html), ICCV 2025.
- [Official HOSS ReID and TransOSS implementation](https://github.com/Alioth2000/Hoss-ReID).
