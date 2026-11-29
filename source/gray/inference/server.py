"""Independent TorchScript image inference utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from gray.utils.io import read_json


def _load_manifest(path: str | Path) -> dict[str, Any]:
    payload = read_json(path)
    if payload.get("format") != "gray.server.v1":
        raise ValueError("unsupported server model manifest format")
    if payload.get("backend") != "torchscript":
        raise ValueError("server manifest backend must be torchscript")
    input_spec = payload.get("input")
    if not isinstance(input_spec, dict) or input_spec.get("type") != "image" or input_spec.get("channels") != 3:
        raise ValueError("server manifest must define an RGB image input")
    image_size = input_spec.get("size")
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1:
        raise ValueError("server manifest input.size must be a positive integer")
    output_spec = payload.get("output")
    if not isinstance(output_spec, dict) or output_spec.get("type") != "classification":
        raise ValueError("server manifest must define a classification output")
    num_classes = output_spec.get("num_classes")
    if type(num_classes) is not int or num_classes < 1:
        raise ValueError("server manifest output.num_classes must be a positive integer")
    return payload


def infer_image(
    model: str | Path,
    image: str | Path,
    manifest: str | Path,
) -> dict[str, Any]:
    """Run one independent TorchScript image inference.

    The function only reads the exported model, the server manifest and the
    supplied image. It does not import the training project or its config.
    """
    manifest_payload = _load_manifest(manifest)
    try:
        import numpy as np
        import torch
        from PIL import Image
    except ModuleNotFoundError as error:
        raise RuntimeError("server inference requires torch, numpy and pillow") from error

    model_path = Path(model).expanduser().resolve()
    image_path = Path(image).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"TorchScript model not found: {model_path}")
    if not image_path.is_file():
        raise FileNotFoundError(f"input image not found: {image_path}")

    size = manifest_payload["input"]["size"]
    with Image.open(image_path) as source:
        image_array = np.array(source.convert("RGB").resize((size, size), Image.Resampling.BILINEAR), copy=True)
    tensor = torch.from_numpy(image_array).permute(2, 0, 1).float().div(255).unsqueeze(0)
    session = torch.jit.load(str(model_path), map_location="cpu").eval()
    with torch.inference_mode():
        logits = session(tensor)
        expected_shape = (1, manifest_payload["output"]["num_classes"])
        if not isinstance(logits, torch.Tensor) or logits.shape != expected_shape:
            raise ValueError(f"exported model must return logits shaped {expected_shape}")
        probabilities = torch.softmax(logits, dim=1)[0]
    class_id = int(probabilities.argmax().item())
    return {
        "model": str(model_path),
        "input": str(image_path),
        "class_id": class_id,
        "probabilities": [float(value) for value in probabilities.tolist()],
    }


__all__ = ["infer_image"]
