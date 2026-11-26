"""Run the held-out-season Zenodo experiment without replacing prior results."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from config.settings import paths
from evaluation.evaluator import Evaluator
from utils.zenodo_tomato_loader import ZenodoTomatoDataset


def main():
    parser = argparse.ArgumentParser(description="Retrain and evaluate on the Zenodo tomato dataset")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for this experiment")
    parser.add_argument("--sequence-length", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.sequence_length <= 0 or args.epochs <= 0 or args.batch_size <= 0:
        parser.error("sequence length, epochs, and batch size must be positive")
    if args.output_dir.exists():
        parser.error("output directory already exists; choose a new directory")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    loader = ZenodoTomatoDataset(paths.raw_data_dir)
    dataset = loader.load_dataset()
    if dataset is None or dataset.empty:
        raise RuntimeError("Unable to load the Zenodo dataset")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    evaluator = Evaluator(
        results_dir=args.output_dir,
        models_dir=args.output_dir / "models",
        figures_dir=args.output_dir / "figures",
        random_seed=args.seed,
    )
    results = evaluator.run_experiments(
        dataset, sequence_length=args.sequence_length,
        epochs=args.epochs, batch_size=args.batch_size,
    )
    joblib.dump(results["preprocessor"], args.output_dir / "models" / "preprocessor.joblib")
    metadata = {
        "dataset_doi": "10.5281/zenodo.17217565",
        "processed_csv_sha256": hashlib.sha256(loader.processed_csv_path.read_bytes()).hexdigest(),
        "dataset_rows": len(dataset),
        "feature_columns": results["preprocessor"].feature_cols,
        "target": "plant_height",
        "target_horizon": "next observed plant measurement; intervals vary",
        "split": results["split_info"],
        "sequence_length": args.sequence_length,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "random_forest": results["random_forest_model"].get_params(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": sklearn.__version__,
        "torch_version": str(torch.__version__),
    }
    (args.output_dir / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(results["comparison_table"].to_string(index=False))
    print(f"Experiment output: {args.output_dir}")


if __name__ == "__main__":
    main()