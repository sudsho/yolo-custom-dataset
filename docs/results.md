# Training results

Tracking each run here so I can diff hyperparams later. Deeper plots live in
mlflow (`make mlflow-ui`) and per-step curves in tensorboard (`bash scripts/tb.sh`).

## run 0 (yolov5s, 50 epochs, img 640, b 16, lr0 0.005)
- final mAP@0.5     : 0.71
- final mAP@0.5:0.95: 0.43
- training time     : ~2h on Colab T4
- notes             : decent helmet recall but no_vest is weak (only 200 boxes in val)

## run 1 (lr0 0.0032, lrf 0.12)
- mAP@0.5      : 0.74
- mAP@0.5:0.95 : 0.45
- slightly slower convergence in epoch 0-10 but better tail

next: try yolov5m, see if it's worth the extra latency.

## run 2 (yolov5m, lr0 0.0032, 50 epochs)
- mAP@0.5      : 0.79
- mAP@0.5:0.95 : 0.50
- training time: ~3.5h on Colab T4 (vs 2h for s)
- latency      : 22ms vs 11ms on the same T4
- helmet recall improved a lot, no_vest still weak
- tensorboard logs live in runs/train/ppe-exp3 (`bash scripts/tb.sh`)

## run 3 (yolov5s, 100 epochs, mosaic 1.0, mixup 0.1)
- mAP@0.5      : 0.78
- mAP@0.5:0.95 : 0.49
- mixup helped no_vest a touch (0.34 -> 0.41 class mAP@0.5)
- close to yolov5m perf with half the inference cost. going with this.

## final picks (production model)
- yolov5s + 100 epochs + mosaic + mixup 0.1 + lr0 0.0032
- mAP@0.5 = 0.78, mAP@0.5:0.95 = 0.49
- ~12ms / 640px frame on T4

## per-class mAP@0.5 (test split)

| class      | precision | recall | mAP@0.5 |
|------------|-----------|--------|---------|
| helmet     | 0.86      | 0.81   | 0.88    |
| no_helmet  | 0.79      | 0.72   | 0.78    |
| vest       | 0.81      | 0.74   | 0.81    |
| no_vest    | 0.69      | 0.55   | 0.62    |
| person     | 0.84      | 0.83   | 0.86    |
| **avg**    | 0.80      | 0.73   | 0.78    |

no_vest is the bottleneck (only ~200 train boxes). worth trying class-weighted loss
or sourcing more no_vest data next.


