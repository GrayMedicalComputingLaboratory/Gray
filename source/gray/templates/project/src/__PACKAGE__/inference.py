"""Batch prediction with a submission-style CSV output."""
import csv

import torch
from torch.utils.data import DataLoader

from gray.core.config import resolve_path
from gray.experiment import artifact_dir
from gray.runtime import resolve_device

from .data import ImageClassificationDataset, read_rows
from .model import create_model


def load_model(config):
    checkpoint = artifact_dir(config, "train") / config["train"]["checkpoint_name"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}. Run gray train first.")
    device = resolve_device(config["train"]["device"])
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    if payload["config"]["model"] != config["model"]:
        raise ValueError("model configuration differs from the training checkpoint")
    model = create_model(config).to(device)
    model.load_state_dict(payload["model"])
    return model.eval(), device, checkpoint


def local_infer(config: dict) -> dict:
    model, device, checkpoint = load_model(config)
    data = config["data"]
    rows = read_rows(resolve_path(config, data["predict_csv"]), {data["image_column"]})
    dataset = ImageClassificationDataset(
        rows, resolve_path(config, data["image_root"]),
        data["image_column"], config["model"]["image_size"],
    )
    loader = DataLoader(dataset, batch_size=config["train"]["batch_size"], num_workers=data["num_workers"])
    output = artifact_dir(config, "local_infer", create=True) / "submission.csv"
    with torch.inference_mode(), output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", data["target_column"]])
        for batch in loader:
            labels = model(batch["image"].to(device)).argmax(1).tolist()
            writer.writerows(zip(batch["sample_id"], labels))
    return {"checkpoint": str(checkpoint), "submission": str(output), "samples": len(dataset)}


predict = local_infer


