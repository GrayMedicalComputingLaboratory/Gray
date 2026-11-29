"""Independent inference that only loads the exported model artifact."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main() -> None:
    """Run independent inference using model.pt and command-line preprocessing."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--channels", type=int, default=3)
    args = parser.parse_args()
    if args.channels != 3:
        raise ValueError("the default image loader supports three channels")
    model = torch.jit.load(str(Path(args.model)), map_location="cpu").eval()
    with Image.open(args.input) as source:
        array = np.array(
            source.convert("RGB").resize(
                (args.image_size, args.image_size),
                Image.Resampling.BILINEAR,
            ),
            copy=True,
        )
    tensor = torch.from_numpy(array).permute(2, 0, 1).float().div(255).unsqueeze(0)
    with torch.inference_mode():
        output = model(tensor)
    if torch.is_tensor(output):
        result = output.cpu().tolist()
    elif isinstance(output, dict):
        result = {
            key: value.cpu().tolist() if torch.is_tensor(value) else value
            for key, value in output.items()
        }
    else:
        result = output
    logging.basicConfig(level=logging.INFO)
    logging.getLogger(__name__).info(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
