# Efficient Cross-Modal Ship Re-Identification

This project studies the accuracy and cost of matching ship crops across optical and synthetic aperture radar (SAR) imagery on a CPU. It uses the published HOSS ReID benchmark as a retrospective, offline evaluation.

## Data and model

- The [HOSS ReID dataset](https://zenodo.org/records/15860212) lists `HOSS.zip` as the evaluation archive. Extract it locally under `data/` when setting up the baseline.
- The [TransOSS model repository](https://huggingface.co/Alioth2000/TransOSS) hosts the fine-tuned `HOSS_TransOSS.pth` checkpoint. Store it locally under `weights/`.

## References

- Wang et al., [Cross-modal Ship Re-Identification via Optical and SAR Imagery: A Novel Dataset and Method](https://openaccess.thecvf.com/content/ICCV2025/html/Wang_Cross-modal_Ship_Re-Identification_via_Optical_and_SAR_Imagery_A_Novel_ICCV_2025_paper.html), ICCV 2025.
- [Official HOSS ReID and TransOSS implementation](https://github.com/Alioth2000/Hoss-ReID).
