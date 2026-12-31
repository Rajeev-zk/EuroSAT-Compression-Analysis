# EuroSAT | Which layers need precision?

**Recommendation for 128 KiB** — store convolution weights at 8, 8, 4 and 4 bits in order, and the classifier at 8 bits. All three checkpoints occupy 94,206 bytes each. This saves 85.80% of the original storage. The worst mean validation class decline was 4.00 percentage points for Pasture. Both quality limits were met.

| Method | Bytes | Validation accuracy | Test accuracy |
|---|---:|---:|---:|
| FP32 | 663,256 | 96.27% | 95.83% |
| Prune 20% | 552,346 | 65.38% | — |
| Uniform 8-bit | 170,239 | 96.38% | — |
| Uniform 4-bit | 88,056 | 51.57% | 51.65% |
| Mixed 8/8/4/4/8 | 94,206 | 95.77% | 95.30% |

All entries average three seeds. Dashes indicate untested configurations on the test split. The initial grid found no useful model under budget. The 4-bit fallback in test.csv and selected_*.bin documents that first pass. The follow-up in mixed.csv and mixed_*.bin supersedes it. It uses the same split after the initial test was seen, so this is exploratory evidence. Independent geographic testing would strengthen the conclusion.

## Why performance collapsed

The pruning cliff falls somewhere between zero and 20% on this grid. Pruning the first convolution alone cost 30.59 points compared with 30.89 for the entire network. Each other isolated layer changed accuracy by less than 0.12 points at 20%. Forest lost 88 points while Industrial lost 2.40. The grid cannot resolve the exact onset.

Quantization crossed the cliff between 8 and 4 bits. At 4 bits the first layer alone cost 43.01 points, versus 44.70 for the whole network. The second cost 1.56 points and the last two convolutions each cost less than half a point in isolation. Forest lost 92.89 points under uniform 4-bit quantization compared with 7.07 for Highway.

The first filters mix RGB channels, so even small changes can alter the features every subsequent stage receives. Fixed batch normalization statistics may amplify this shift. The measurements isolate layer sensitivity but do not prove the precise mechanism. Preserving early filters and the small classifier cost only 6,150 extra bytes over 4-bit and recovered 44.20 validation points. This supports prioritizing precision where perturbations propagate furthest.

![Initial sweep](results/frontier.png)

![Layer and class losses](results/sensitivity.png)

![Training curves](results/training.png)

[W&B original sweep](https://forge.coreweave.com/wandb/rajeevkz-vellore-institute-of-technology/eurosat-compression/runs/ljs0hn88) · [Mixed precision](https://forge.coreweave.com/wandb/rajeevkz-vellore-institute-of-technology/eurosat-compression/runs/i7gotkca)

## Start in Google Colab
Upload notebook.ipynb to https://colab.research.google.com/ and choose a GPU runtime. Run the cells in order. All source modules are embedded. The experiment downloads the [specified Kaggle dataset](https://www.kaggle.com/datasets/apollo2506/eurosat-dataset). If access fails, download and extract the RGB data manually and set EUROSAT_DIR to the extracted folder in the notebook. Use a fresh output directory for each run.

The study saves EuroSAT_results.zip before W&B authentication. Download it before closing the session. Sign in through the W&B prompt, never put an API key in code, and run the logging cell. The final notebook cells generate EuroSAT_final.zip. The original sweep and follow-up are logged separately.

## Local alternative
Use Python 3.11 on a little-endian machine. Run these commands in the extracted folder.

    python -m pip install -r requirements.txt
    python checks.py
    python study.py
    python mixed.py
    python -c "from study import upload; upload()"

## Experimental design
Remove exact RGB duplicates. Shuffle within each class with fixed seed 2026 and reserve 10% each for validation and test, rounded down. Use the rest for training. Save SHA-256 split identifiers. This image-level split can contain geographically similar scenes. Training uses random right-angle rotations and horizontal flips. The CNN has four convolution stages (24, 48, 96 and 128 filters), batch normalization, ReLU, pooling and a global average classifier. Seeds 17, 43 and 91 vary initialization, minibatch order and augmentation. Each runs 18 epochs of AdamW with cosine decay and selects minimum validation loss. Do not tune on test data.

Compare each treatment to its own seed's untouched checkpoint. No fine-tuning or combined techniques. For each layer independently remove the smallest absolute weights at 20, 40, 60, 70, 80, 85, 90, 95, 98 and 99 percent. Quantize each tensor symmetrically at 8, 4 and 2 bits. The respective signed ranges have 255, 15 and 3 usable levels. Run every setting across all layers and again on just one layer at a time. Keys 0, 4, 8 and 12 identify successive convolutions and 18 is the classifier. Normalization state and biases stay intact.

The same binary container includes tensor names, shapes, types, masks or packed values, scales and all unmodified state. Each mask costs one bit per weight plus 32 bits per retained value. Each size is measured with stat after writing. Predictions use the recovered file in FP32. This evaluates storage, not integer acceleration. Each baseline and selected checkpoint can be loaded with model().load_state_dict(read(path)) using study.py. Transient trial files are overwritten after evaluation.

## Decision rules chosen before training
Use 128 KiB as a fixed checkpoint budget, roughly one fifth of this CNN's FP32 weights. A useful candidate loses at most 3 percentage points of mean validation accuracy and 10 points in any class versus paired baselines. The first bound preserves overall performance and the second guards against one class collapsing unnoticed. These are project design choices. Prefer the highest validation accuracy within both bounds, then smaller size. If none qualifies report that explicitly. Evaluate only the selected setting or marked diagnostic fallback against the baseline on the test set.

A cliff is the first adjacent 5-point mean accuracy loss, a change larger than the acceptable overall loss. A coarse grid can hide its exact location. Inspect individual seeds and SD before treating a drop as robust. The frontier contains points for which no smaller or equal-size alternative improves accuracy without a trade-off.

## Reading the evidence
- runs.csv contains 237 validation rows (79 per seed). Accuracy is a fraction. Drop columns use percentage points. Loss is cross-entropy.
- summary.csv gives means and sample SD for key metrics. frontier.csv filters dominated whole-model configurations.
- training.png, frontier.png and sensitivity.png show learning curves, trade-offs, layer and class differences.
- REPORT.md covers the initial sweep only. See this README for the final recommendation. Compare isolated layer losses with the joint loss. A large joint loss with small isolated losses suggests interacting errors. Check which classes decline early and whether all seeds support that conclusion. Avoid claiming causes based on class labels alone.
- test.csv records held-out results when a budget candidate exists. split.csv and config.json document the run.
