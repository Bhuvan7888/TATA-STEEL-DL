"""Production-style steel defect prediction.

Outputs JSON with:
- full-image classification
- patch/tile inference for micro-defects
- Grad-CAM heatmap as base64 PNG
- attention-derived bounding box
- inference timing and threshold decision
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torchvision import models, transforms

CLASS_LABELS = {
    "crack": "Crazing / crack",
    "inclusion": "Inclusion",
    "patches": "Patches",
    "pitted_surface": "Pitted surface",
    "rolled_scale": "Rolled-in scale",
    "scratch": "Scratch",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("outputs/models/steel_crack_cnn.pt"))
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=70.0)
    parser.add_argument("--tile-grid", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(args.model, map_location=device)
    classes = checkpoint["classes"]
    backbone = checkpoint.get("backbone", "mobilenet_v3_small")
    model = build_model(len(classes), backbone)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    image = Image.open(args.image).convert("RGB")
    full_result = classify_image(model, image, classes, device)
    tiles = classify_tiles(model, image, classes, device, args.tile_grid)
    best_tile = max(tiles, key=lambda item: item["confidence"]) if tiles else None

    top_class = full_result["label"]
    top_confidence = full_result["confidence"]
    source = "full_frame"
    if best_tile and best_tile["confidence"] > top_confidence + 2:
        top_class = best_tile["label"]
        top_confidence = best_tile["confidence"]
        source = "patch_scan"

    heatmap, bbox = gradcam_overlay(model, image, classes.index(top_class), device)
    decision = production_decision(top_confidence, args.threshold)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

    payload = {
        "label": top_class,
        "displayLabel": CLASS_LABELS.get(top_class, top_class),
        "confidence": round(top_confidence, 2),
        "classes": full_result["classes"],
        "tiles": tiles,
        "bestTile": best_tile,
        "source": source,
        "backbone": backbone,
        "device": device,
        "inferenceMs": elapsed_ms,
        "realTimeReady": elapsed_ms < 100,
        "decision": decision,
        "threshold": args.threshold,
        "bbox": bbox,
        "heatmap": heatmap,
    }
    print(json.dumps(payload))


def build_model(num_classes: int, backbone: str) -> nn.Module:
    if backbone == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def preprocess_image(image: Image.Image) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return transform(image).unsqueeze(0)


@torch.no_grad()
def classify_image(model: nn.Module, image: Image.Image, classes: list[str], device: str) -> dict:
    tensor = preprocess_image(image).to(device)
    probs = torch.softmax(model(tensor), dim=1)[0].cpu()
    index = int(probs.argmax().item())
    return {
        "label": classes[index],
        "confidence": float(probs[index].item() * 100),
        "classes": [
            {"label": class_name, "score": round(float(score) * 100, 2)}
            for class_name, score in zip(classes, probs)
        ],
    }


def classify_tiles(model: nn.Module, image: Image.Image, classes: list[str], device: str, grid: int) -> list[dict]:
    width, height = image.size
    tiles = []
    for row in range(grid):
        for col in range(grid):
            left = int(col * width / grid)
            top = int(row * height / grid)
            right = int((col + 1) * width / grid)
            bottom = int((row + 1) * height / grid)
            crop = image.crop((left, top, right, bottom))
            result = classify_image(model, crop, classes, device)
            tiles.append(
                {
                    "row": row,
                    "col": col,
                    "box": {
                        "x": round(left / width, 4),
                        "y": round(top / height, 4),
                        "w": round((right - left) / width, 4),
                        "h": round((bottom - top) / height, 4),
                    },
                    "label": result["label"],
                    "confidence": round(result["confidence"], 2),
                }
            )
    return tiles


def gradcam_overlay(model: nn.Module, image: Image.Image, class_index: int, device: str) -> tuple[str, dict]:
    activations = []
    gradients = []
    target_layer = model.features[-1]

    def forward_hook(_module, _input, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    handle_f = target_layer.register_forward_hook(forward_hook)
    handle_b = target_layer.register_full_backward_hook(backward_hook)

    tensor = preprocess_image(image).to(device)
    model.zero_grad(set_to_none=True)
    logits = model(tensor)
    logits[0, class_index].backward()

    weights = gradients[0].mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations[0]).sum(dim=1).squeeze()
    cam = torch.relu(cam)
    cam = cam / (cam.max() + 1e-8)
    cam_np = cam.cpu().numpy()
    handle_f.remove()
    handle_b.remove()

    cam_image = Image.fromarray(np.uint8(cam_np * 255)).resize(image.size, Image.Resampling.BICUBIC)
    cam_array = np.array(cam_image)
    bbox = attention_bbox(cam_array)
    overlay = make_heatmap_overlay(image, cam_array, bbox)
    return image_to_data_url(overlay), bbox


def attention_bbox(cam_array: np.ndarray) -> dict:
    threshold = max(120, int(cam_array.max() * 0.55))
    ys, xs = np.where(cam_array >= threshold)
    if len(xs) == 0 or len(ys) == 0:
        return {"x": 0.0, "y": 0.0, "w": 1.0, "h": 1.0}
    height, width = cam_array.shape
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    pad_x = int(width * 0.03)
    pad_y = int(height * 0.03)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width - 1, x2 + pad_x)
    y2 = min(height - 1, y2 + pad_y)
    return {
        "x": round(x1 / width, 4),
        "y": round(y1 / height, 4),
        "w": round((x2 - x1) / width, 4),
        "h": round((y2 - y1) / height, 4),
    }


def make_heatmap_overlay(image: Image.Image, cam_array: np.ndarray, bbox: dict) -> Image.Image:
    base = image.resize((512, 512)).convert("RGBA")
    heat = Image.new("RGBA", base.size, (0, 0, 0, 0))
    heat_pixels = heat.load()
    cam_resized = Image.fromarray(cam_array).resize(base.size, Image.Resampling.BICUBIC)
    cam = np.array(cam_resized)
    for y in range(base.height):
        for x in range(base.width):
            value = int(cam[y, x])
            if value > 35:
                heat_pixels[x, y] = (255, min(210, value), 0, min(190, value))

    overlay = Image.alpha_composite(base, heat)
    draw = ImageDraw.Draw(overlay)
    x = int(bbox["x"] * overlay.width)
    y = int(bbox["y"] * overlay.height)
    w = int(bbox["w"] * overlay.width)
    h = int(bbox["h"] * overlay.height)
    draw.rectangle((x, y, x + w, y + h), outline=(141, 247, 176, 255), width=4)
    return overlay


def image_to_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def production_decision(confidence: float, threshold: float) -> dict:
    if confidence >= threshold:
        return {
            "status": "REJECT / HOLD",
            "action": "Send plate to manual review or rework lane",
            "severity": "critical" if confidence >= 90 else "warning",
        }
    return {
        "status": "LOW CONFIDENCE REVIEW",
        "action": "Flag image for supervisor validation and model retraining queue",
        "severity": "warning",
    }


if __name__ == "__main__":
    main()
