# Experiment tracker

## Trial 33 official HOSS evaluation

Trial 33 was frozen before evaluation on 1 December 2026. Its screening mean cross-sensor mAP was 46.01% on the 74-ship development split. The official run starts from the original optical/SAR pretrained encoder and refits for 60 epochs on all 361 official training ships with eight ships per batch, seed 42, constant learning rate 0.0068978713 for the encoder and head, momentum 0.8930283530 and weight decay 0.0001879587. The 176 official test ships are reserved for the final evaluation. The additional SAR → SAR protocol has 33 eligible queries out of 88 and a gallery of 190 SAR images. The refit uses one four-thread worker with an in-memory tensor cache and checkpoints after every epoch. [Official evaluation runner](scripts/run_official_trial33.py)

## ResNet-18 Optuna screening and confirmation

Prepared for a future launch. The runner screens 40 recipes, including the unpruned original control. It searches 4, 8 or 16 ships per batch, a head learning rate of 0.002–0.025 on a log scale, an encoder learning rate of 0.1×, 0.3× or 1× the head rate, SGD momentum of 0.80–0.95, weight decay of 0.00001–0.001 on a log scale, and constant or cosine learning-rate scheduling. Cosine decay spans all 60 epochs and its state is saved at every checkpoint. The original control uses constant learning rate, momentum 0.90 and weight decay 0.0001. Three workers use four PyTorch threads each and cache their preprocessed inputs in RAM.

Run `python scripts/run_optuna_screening.py check` to verify the split without training. The `screen` command uses only the 287/74 development split and saves validation scores at epochs 20, 40 and 60. Median pruning starts once three completed trials provide a reference at the same milestone. The `confirm` command compares the top two full-length challengers and the control across all five development folds, reusing their 60-epoch fit on the screening fold. Confirmation is used for recipe selection. The official test remains reserved for final evaluation. Fold metrics include SAR → SAR, while ranking uses mean cross-sensor mAP.

Both training commands can resume from saved epoch checkpoints and results in `.local/raw_optuna_screening/`. The training environment needs Optuna 4.5.0. [Runner](scripts/run_optuna_screening.py)

## Raw SAR ResNet-18 fine-tuning with Optuna

Started 30 November 2026. The study reuses the five raw baseline fold scores (mean cross-sensor mAP 41.7586%) and trains nine new SGD recipes. Each recipe uses the same five folds drawn from the 361 official training identities, the same one-epoch eight-pair encoder, eight ships per batch, seed 42 and 36 epochs. Optuna searches learning rate (0.002–0.025, log scale), weight decay (0.00001–0.001, log scale) and momentum (0.80–0.95). Selection maximizes the unweighted mean across both directions and five folds. The 176 official test ships are reserved.

Three trial processes run concurrently with four PyTorch threads each and a per-process normalized tensor cache. The earlier six-job CPU pilot took 104 seconds with this configuration versus 115 seconds with two workers. Each trial checkpoints after every epoch. To resume, run `.local/eda-venv/Scripts/python.exe scripts/run_raw_optuna.py` with Optuna 4.5.0 installed. Trial logs, per-fold models, the Optuna database, leaderboard and final selected recipe live in `.local/raw_finetuning_optuna/`. [Study runner](scripts/run_raw_optuna.py)

## ResNet-18 pretraining duration study

Run `python scripts/run_pair_epoch_study.py benchmark` to compare two and three four-thread CPU workers on six identical fold-epoch workloads (folds 1, 2 and 3 twice per configuration). The pilot times the span from the first job's start to the last job's completion. Each worker caches preprocessed HOSS inputs in RAM. The result in `.local/pair_epoch_study/benchmark.json` determines the worker count for fine-tuning.

Run `python scripts/run_pair_epoch_study.py run` to train one continuous three-epoch trajectory with eight pairs per batch and one two-epoch trajectory with sixteen. Each epoch saves encoder weights and a full SGD checkpoint with momentum. Both start from ImageNet to capture momentum from the first update. Compare eight pairs for one epoch (6,957 updates) with sixteen pairs for two (6,958). All five snapshots use the same five HOSS folds and each fold's previously validation-selected eight-pair learning rate and ship batch size. Fine-tuning uses a 60-epoch cap and patience of ten. The report includes five prespecified recipes and a sixth row per protocol for the recipe selected on inner validation in each fold. Test scores are query-weighted.

## To do

- [ ] After the ResNet experiments below, consider an Optuna study of learning rate, batch size and epoch budget. Use a fixed trial budget per initialization and select trials on inner validation mean cross-sensor mAP within each fold.

- [ ] Measure ResNet-18 and TransOSS retrieval latency on the same CPU using the same queries, cached gallery, thread count and precision. Report median and 95th-percentile end-to-end latency per query alongside cross-sensor Rank-1.

## ResNet-18 learning rate and batch size

The staged [experiment runner](scripts/run_resnet_tuning.py) uses the five existing ship-ID folds and seed 42. First compare fine-tuning learning rates 0.001, 0.003 and 0.01 separately for ImageNet and pair-pretrained weights, reusing 30-epoch references with matching training source. The historical ImageNet reference has a different source hash, so its five 0.01 folds are recomputed. Select the rate by inner validation within each fold. Then compare four versus eight ships per fine-tuning batch at that rate. Run each batch size once for up to 60 epochs, stopping after ten consecutive epochs without a strictly higher mean cross-sensor validation mAP. Restore the best epoch. Finally test 16 versus eight pairs per contrastive pretraining batch, holding the one-epoch pretraining budget and downstream four-ship batch fixed. Compare the 16-pair result with the learning-rate-stage eight-pair result at the same fold-specific rate. The test folds have been inspected in earlier experiments, so these are exploratory comparisons. Outputs live under `.local/resnet_tuning`.

## ResNet-18 optical/SAR pair pretraining

Data download started on 25 November 2026. The run starts from the same ImageNet initialization as the ResNet-18 baseline, adds one contrastive epoch on the authors' external optical/SAR pairs, then fine-tunes for 30 epochs per HOSS fold. All five folds use the recorded fit and validation identities and held-out retrieval protocols. Each fold saves independently. The final `pair_comparison.csv` reports query-weighted mAP, Rank-1 and Rank-5 and percentage-point differences from the baseline ResNet-18 and TransOSS in each retrieval direction. [Experiment script](scripts/run_resnet_pair_comparison.py)

## 15 · Four-model HOSS training comparison · 25 November 2026

**Complete.** All four models finished the official run and all five cross-validation folds. ResNet-18 trained for 30 epochs per run. DINOv3-Small, ViT-Base and DEEN trained for 10. The optional optical/SAR pair-pretraining stage was disabled. Each trained model used the checkpoint with the highest mean validation mAP across the two cross-sensor directions. [Training notebook](notebooks/experiments/15_hoss_four_model_training.ipynb) · [Earlier experiment notes](notebooks/results_summary.ipynb)

### Official HOSS benchmark

Each cell gives **mAP / Rank-1**, both in percent. The three protocols scored 176, 65 and 67 queries, respectively.

| Model | All-to-all | Optical → SAR | SAR → optical | Selected epoch |
| --- | ---: | ---: | ---: | ---: |
| Published TransOSS | **57.38 / 65.91** | **48.88 / 33.85** | **38.78 / 29.85** | Published checkpoint |
| ResNet-18 | 37.47 / 44.32 | 23.13 / 13.85 | 18.67 / 13.43 | 27 |
| DINOv3-Small | 37.44 / 48.86 | 18.66 / 9.23 | 15.57 / 10.45 | 9 |
| ViT-Base | 28.03 / 36.93 | 10.23 / 3.08 | 10.87 / 10.45 | 10 |
| DEEN | 36.54 / 50.00 | 21.29 / 12.31 | 14.10 / 7.46 | 10 |

The official training pool contained 1,062 usable crops from 361 ships. The run configurations assigned 287 ships to fitting and 74 to validation. DEEN sampled training pairs from ships observed by both sensors. The 176 identified test ships were disjoint from both groups. The official test used 176 query images and 593 gallery images, including 163 distractors.

### Full-dataset five-fold cross-validation

Each cell gives **mAP / Rank-1** in percent, weighted by the number of scored queries in each fold. The three protocols scored 1,668, 815 and 449 queries, respectively.

| Model | All-to-all | Optical → SAR | SAR → optical |
| --- | ---: | ---: | ---: |
| ResNet-18 | **42.38** / 47.66 | **34.07 / 21.84** | **31.06 / 23.16** |
| DINOv3-Small | 39.92 / **52.76** | 23.41 / 14.60 | 20.10 / 12.92 |
| ViT-Base | 33.12 / 44.48 | 16.83 / 8.10 | 14.40 / 9.80 |
| DEEN | 31.96 / 41.79 | 20.87 / 11.17 | 21.43 / 15.59 |

Cross-validation pooled the 361 original training ships and 176 original test ships. Each of the 537 ships belonged to one outer test fold. A fresh model was fitted and validated using ships from the other four folds. All 163 distractors appeared in each test gallery. One unusable SAR crop was excluded.

For example, the 606 target images from the original test set had three roles in fold 1. The fitting pool contained 367 images from 107 original test ships, validation contained 89 images from 25, and the held-out fold contained 150 images from the remaining 44. The fold-1 model was evaluated on those 44 ships and on the original training ships assigned to that fold. A comparison with the published checkpoint uses the separate official run above.

ResNet-18 led optical-to-SAR mAP in all five folds and SAR-to-optical mAP in four. DEEN led the remaining SAR-to-optical fold. DINOv3-Small had the highest all-to-all Rank-1. These rankings reflect the training budgets used in this experiment.
