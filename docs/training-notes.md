# Training notes

Things I burned time on and want to remember.

## Starting weights
Always start from `yolov5s.pt` (or `yolov5m.pt`). Random init is worse on this
small dataset by a wide margin.

## Image size
Going from 640 to 832 helped no_helmet (small box) recall by ~3 points, but
training took 1.6x longer and inference latency on T4 went 11 -> 17 ms. Keep at
640 for prod, optionally 832 for an offline batch run.

## Mosaic + mixup
Mosaic on, mixup 0.1. Higher mixup (0.2) hurt vest precision a bit.

## Class imbalance
no_vest is the smallest class. Two paths I tried:
1. weighted sampler in dataloader (oversample no_vest images) -> +2 mAP@0.5
2. focal loss (`fl_gamma 1.5`) -> -1 mAP@0.5, didn't help here
Stuck with weighted sampler.

## Small boxes
Helmets in wide shots are tiny. Recompute anchors with `src/anchors.py` and
pass them via `--cfg yolov5s_custom.yaml`. Or just keep the autoanchor result;
it agreed with k-means within ~5%.

## Eval split contamination
Roboflow split has some near-duplicate frames between train and val. Used
imagededup + phash to dedupe; lost ~120 images, didn't move metrics
meaningfully.
