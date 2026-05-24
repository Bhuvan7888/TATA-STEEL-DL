"""Run inference and optionally create a Grad-CAM overlay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("outputs/models/steel_crack_cnn.pt"))
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--gradcam", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("outputs/gradcam"))
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.model, map_location=device)
    classes = checkpoint["classes"]
    backbone = checkpoint.get("backbone", "efficientnet_b0")
    model = build_model(len(classes), backbone)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    image_tensor = preprocess(args.image).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(image_tensor), dim=1)[0]
    index = int(probs.argmax().item())
    payload = {
        "label": classes[index],
        "confidence": round(probs[index].item() * 100, 2),
        "classes": [
            {"label": class_name, "score": round(float(score) * 100, 2)}
            for class_name, score in zip(classes, probs.cpu())
        ],
        "backbone": backbone,
    }
    if args.json:
        print(json.dumps(payload))
    else:
        print(f"Prediction: {payload['label']} ({payload['confidence']:.2f}%)")

    if args.gradcam:
        args.out.mkdir(parents=True, exist_ok=True)
        out_path = args.out / f"{args.image.stem}_gradcam.jpg"
        create_gradcam(model, image_tensor, args.image, out_path, index, device)
        print(f"Grad-CAM saved: {out_path.resolve()}")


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


def preprocess(path: Path) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    image = Image.open(path).convert("RGB")
    return transform(image).unsqueeze(0)


def create_gradcam(
    model: nn.Module,
    image_tensor: torch.Tensor,
    image_path: Path,
    output_path: Path,
    class_index: int,
    device: str,
) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("Install opencv-python to generate Grad-CAM overlays.") from exc

    activations = []
    gradients = []
    target_layer = model.features[-1]

    def forward_hook(_module, _input, output):
        activations.append(output.detach())

    def backward_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    handle_f = target_layer.register_forward_hook(forward_hook)
    handle_b = target_layer.register_full_backward_hook(backward_hook)

    model.zero_grad(set_to_none=True)
    logits = model(image_tensor)
    logits[0, class_index].backward()

    weights = gradients[0].mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations[0]).sum(dim=1).squeeze()
    cam = torch.relu(cam)
    cam = cam / (cam.max() + 1e-8)
    cam_np = cam.cpu().numpy()

    original = cv2.imread(str(image_path))
    original = cv2.resize(original, (224, 224))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_np), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original, 0.58, heatmap, 0.42, 0)
    cv2.imwrite(str(output_path), overlay)

    handle_f.remove()
    handle_b.remove()


if __name__ == "__main__":
    main()
