"""Generate one patient-grouped K-fold assignment CSV."""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Any

from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from data.data_utils import fold_csv_path, read_rows
from utils.font import green_bold
from utils.utils import load_config, resolve_path

_LOGGER = logging.getLogger(__name__)


def generate_folds(config: dict[str, Any], *, input_path: str | Path | None = None,
                   folds: int | None = None, overwrite: bool = False) -> list[dict[str, int]]:
    """Write one CSV with a 1-based validation-fold assignment per sample."""
    data = config.get("data", {})
    source_value = input_path or data.get("csv")
    if not source_value:
        raise ValueError("provide --input or set data.csv in the config")
    source = resolve_path(config, source_value)
    id_column = str(data.get("id_column", "patient_id"))
    fold_column = str(data.get("fold_column", "fold"))
    stratify_column = data.get("stratify_column")
    required = {id_column}
    if stratify_column:
        required.add(str(stratify_column))
    rows = read_rows(source, required)
    count = int(folds if folds is not None else data.get("folds", 5))
    seed = int(config.get("training", {}).get("seed", 42))
    strategy = str(data.get("splitter", "groupkfold")).strip().lower().replace("-", "_")
    if strategy in {"sgkf", "stratifiedgroupkfold"}:
        strategy = "stratified_groupkfold"
    if strategy not in {"groupkfold", "stratified_groupkfold"}:
        raise ValueError("data.splitter must be 'groupkfold' or 'sgkf'")
    if strategy == "stratified_groupkfold" and not stratify_column:
        raise ValueError("data.stratify_column is required for stratified_groupkfold")
    if count < 2:
        raise ValueError("fold count must be at least 2")
    groups = [row[id_column].strip() for row in rows]
    if any(not group for group in groups):
        raise ValueError(f"{id_column} contains empty values")
    if len(set(groups)) < count:
        raise ValueError(f"{len(set(groups))} unique groups cannot form {count} folds")
    if strategy == "stratified_groupkfold":
        labels = [row[str(stratify_column)] for row in rows]
        splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
        splits = splitter.split(rows, labels, groups)
    else:
        splitter = GroupKFold(n_splits=count)
        splits = splitter.split(rows, groups=groups)

    assignments = [0] * len(rows)
    summaries: list[dict[str, int]] = []
    for fold, (train_indices, valid_indices) in enumerate(splits, start=1):
        for index in valid_indices:
            assignments[int(index)] = fold
        train_ids = {groups[int(index)] for index in train_indices}
        valid_ids = {groups[int(index)] for index in valid_indices}
        overlap = train_ids & valid_ids
        if overlap:
            raise RuntimeError(f"fold {fold} has {len(overlap)} leaked patient IDs")
        summary = {"fold": fold, "train_rows": len(train_indices),
                   "valid_rows": len(valid_indices), "train_groups": len(train_ids),
                   "valid_groups": len(valid_ids), "overlap_groups": 0}
        summaries.append(summary)
        _LOGGER.info("fold=%s summary=%s", fold, summary)
    if any(fold == 0 for fold in assignments):
        raise RuntimeError("some rows were not assigned to a validation fold")

    destination = fold_csv_path(config, 1, "valid")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"fold CSV already exists; pass --overwrite to replace: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [name for name in rows[0] if name != fold_column] + [fold_column]
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row, fold in zip(rows, assignments, strict=True):
            output_row = {key: value for key, value in row.items() if key != fold_column}
            output_row[fold_column] = fold
            writer.writerow(output_row)
    _LOGGER.info("fold assignment CSV=%s strategy=%s", destination, strategy)
    _LOGGER.info("%s", green_bold(f"Successfully generated {count} folds"))
    return summaries


def main() -> None:
    """Parse CLI options and write the configured fold assignment CSV."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--input", default=None)
    parser.add_argument("--folds", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    config = load_config(args.config)
    summaries = generate_folds(config, input_path=args.input, folds=args.folds, overwrite=args.overwrite)
    _LOGGER.info("fold summaries=%s", summaries)


if __name__ == "__main__":
    main()
