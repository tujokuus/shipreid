# CPU training

## Project writing

Use neutral English for technical documentation. First-person singular is appropriate in the portfolio when describing the author's own work. Avoid first-person plural for this individual project.

## Retrieval reporting

Unless the user specifies otherwise, include an official HOSS test evaluation for each completed ship retrieval training experiment. Reserve all 176 official test identities throughout development. Select recipes and checkpoints using only official training identities, then refit the fixed recipes on the applicable official training data and evaluate the published query/gallery splits. For cross-validation or hyperparameter searches, perform this final evaluation after development and report it separately from validation.

Include **SAR → SAR** alongside optical → SAR and SAR → optical when reporting retrieval results. Label SAR → SAR as an additional same-sensor protocol and identify the split. Use SAR queries and a SAR-only gallery, exclude the query image itself, and score queries that have another SAR image of the same ship in the gallery. Report mAP, Rank-1, eligible queries out of total SAR queries, and gallery size. If zero queries qualify, report the counts and mark the metrics unavailable. Keep the cross-sensor mean defined as the equally weighted mean of optical → SAR and SAR → optical. For completed runs, use saved model weights to compute any missing SAR → SAR metrics.

## Training efficiency

Before launching a multi-run experiment, inspect the actual training entry point and its settings. Report the number of independent jobs, how many will run concurrently, the CPU threads per worker, the input cache or prefetch settings, and the checkpoint interval. Check the existing measurements in `README.md`, `EXPERIMENT_TRACKER.md`, `TODO/training_efficiency.txt`, and the local benchmark outputs when available.

- **Parallel jobs.** Check whether folds, preprocessing conditions, seeds or Optuna trials can run independently. For multi-job CPU runs, consider the existing work queue so a free worker can take the next job. Epochs within one training trajectory run in sequence. Account for dependencies such as a final refit that needs a selected epoch count.
- **Workers and threads.** Start from measurements for the closest workload. The six-job fold pilot in `.local/pair_epoch_study/benchmark.json` took about 104 seconds with three four-thread workers and 115 seconds with two four-thread workers. When workload or hardware changes, compare plausible worker and thread counts on identical short jobs. Include startup, evaluation and checkpoint writes. Compare total wall time, completed jobs per hour and combined peak RAM.
- **Input processing.** Check whether repeated deterministic decoding, resizing and normalization can be cached in RAM. Budget for a cache per process and keep stochastic augmentation active per batch. For streamed image pairs, assess bounded prefetching and measure pairs per second. Verify that caching and prefetch preserve image values, pair order, preprocessing condition and sampling seeds.
- **Reproducibility and recovery.** Keep identities, hyperparameters and evaluation protocols fixed during speed comparisons. Give each job its own checkpoints and results directory. Save progress atomically at epoch boundaries, including the optimizer and any state needed to resume. Verify restart behavior and let a single writer aggregate completed results. Use separate output directories for pilots.
- **Timing and reporting.** Record timestamps for job starts, completed epochs and evaluations so an ETA can be based on observed throughput. Include completed, active and queued jobs in the estimate. Record the chosen configuration and its benchmark in the experiment tracker. For an active run, report possible speedups before interrupting or changing its execution.
