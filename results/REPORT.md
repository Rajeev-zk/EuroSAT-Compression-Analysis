# EuroSAT compression results

FP32 averaged 96.27% validation accuracy and 0.1046 cross-entropy at 663,256 bytes.

A cliff is the first adjacent decrease of at least five percentage points. Its location depends on the tested grid. Positive drops indicate worse performance.

## prune

First cliff from FP32 to 20 (96.27% to 65.38%).

At 20, the largest isolated layer drop was 0.weight (30.59 pp). Class drops ranged from Industrial (2.40 pp) to Forest (88.00 pp).

Pruning removes low-magnitude connections. At high sparsity even moderately sized connections disappear.

Isolated drops identify vulnerable layers. Their effects may interact, so they cannot be added to establish causality.

First setting with ≥5 pp class loss vs baseline — AnnualCrop 20, Forest 20, HerbaceousVegetation 20, Highway 20, Industrial 40, Pasture 20, PermanentCrop 20, Residential 60, River 20, SeaLake 20

## bits

First cliff from 8 to 4 (96.38% to 51.57%).

At 4, the largest isolated layer drop was 0.weight (43.01 pp). Class drops ranged from Highway (7.07 pp) to Forest (92.89 pp).

Fewer bits widen rounding intervals. A single large weight can set the scale for a whole tensor and round small values to zero.

Isolated drops identify vulnerable layers. Their effects may interact, so they cannot be added to establish causality.

First setting with ≥5 pp class loss vs baseline — AnnualCrop 4, Forest 4, HerbaceousVegetation 4, Highway 4, Industrial 4, Pasture 4, PermanentCrop 4, Residential 4, River 4, SeaLake 4

## 128 KiB decision

No configuration satisfies the budget and both quality constraints.

The following is a diagnostic fallback only.

bits 4 at 88,056 bytes, validation accuracy 51.57% ± 7.93% SD and mean loss 3.4136.

Held-out mean accuracy — baseline 95.83%, selected 51.65%

Random image splits can share geographic context. These results do not establish performance in new regions. Three seeds provide limited precision.