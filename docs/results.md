# Training results

Tracking each run here so I can diff hyperparams later.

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

