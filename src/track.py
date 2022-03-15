"""Pull yolov5 results.csv into mlflow.

yolov5 v6.x writes its own results.csv in runs/train/<name>/results.csv. We
parse it after training and log to mlflow so I can compare runs in one place.
"""
import argparse
from pathlib import Path

import pandas as pd


def log_run(run_dir, experiment="ppe-detection", weights=None, mlflow_uri=None):
    import mlflow
    if mlflow_uri:
        mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(experiment)

    run_dir = Path(run_dir)
    csv = run_dir / "results.csv"
    if not csv.exists():
        raise FileNotFoundError(csv)

    df = pd.read_csv(csv)
    # yolov5 v6.1 column names have leading spaces, e.g. "         epoch"
    df.columns = [c.strip() for c in df.columns]

    with mlflow.start_run(run_name=run_dir.name):
        # log every epoch as a step
        for _, row in df.iterrows():
            step = int(row["epoch"])
            for col in ["metrics/precision", "metrics/recall", "metrics/mAP_0.5",
                        "metrics/mAP_0.5:0.95", "train/box_loss", "train/obj_loss",
                        "train/cls_loss", "val/box_loss", "val/obj_loss", "val/cls_loss"]:
                if col in df.columns:
                    mlflow.log_metric(col, float(row[col]), step=step)

        # final metrics as summary
        last = df.iloc[-1]
        for col in ["metrics/precision", "metrics/recall",
                    "metrics/mAP_0.5", "metrics/mAP_0.5:0.95"]:
            if col in df.columns:
                mlflow.log_metric(f"final_{col.split('/')[-1]}", float(last[col]))

        # weights as artifact
        if weights:
            mlflow.log_artifact(weights)
        # also stash the hyp + opt yaml
        for f in ["hyp.yaml", "opt.yaml"]:
            p = run_dir / f
            if p.exists():
                mlflow.log_artifact(str(p))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--weights", default=None)
    p.add_argument("--experiment", default="ppe-detection")
    p.add_argument("--mlflow-uri", default=None)
    a = p.parse_args()
    log_run(a.run_dir, a.experiment, a.weights, a.mlflow_uri)
