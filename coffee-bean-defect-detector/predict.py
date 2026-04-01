"""
Core inference module shared by app.py and the CLI.

CLI usage:
    python predict.py path/to/bean.jpg
    python predict.py path/to/bean.jpg --model output/bean_model.pth
"""

import argparse
import os

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

# Classes that indicate a defective bean (everything except "normal")
DEFECT_CLASSES = {"burnt", "frag", "quaker", "insect", "mold", "under"}

# Human-readable description for each class
CLASS_DESCRIPTIONS = {
    "normal":  "The bean appears to be defect-free.",
    "burnt":   "The bean is overroasted (burnt) — much darker with an oily surface.",
    "frag":    "The bean is fragmented — chipped or broken into pieces.",
    "quaker":  "The bean is underdeveloped (quaker) — pale with a scorched surface.",
    "insect":  "The bean has insect damage — small holes or surface marks from insects.",
    "mold":    "The bean has mold damage — visible marks or discolouration on the surface.",
    "under":   "The bean is underroasted — much paler or yellow-green in colour.",
    # Legacy binary labels (for models trained on old good/defect data)
    "good":    "The bean appears to be defect-free.",
    "defect":  "The bean appears to be defective.",
}

_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "output", "bean_model.pth")


def load_model(model_path: str = DEFAULT_MODEL_PATH):
    """Load the trained model from a .pth checkpoint."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at '{model_path}'. "
            "Run train.py first to generate a model checkpoint."
        )
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    classes = checkpoint.get("classes", [])
    if not classes:
        raise ValueError(
            f"Checkpoint '{model_path}' has an empty or missing 'classes' list. "
            "The file may be corrupt or was saved by an older version of train.py."
        )

    # RPi4 deployment tip: replace this eager model with an ONNX Runtime session or
    # apply torch.quantization.quantize_dynamic for faster, lower-memory inference.
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, len(classes)),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, classes


@torch.no_grad()
def predict(image: Image.Image, model: nn.Module, classes: list) -> dict:
    """
    Run inference on a PIL image.

    Returns:
        {
            "label":       "burnt" | "frag" | "normal" | ...
            "is_defect":   True | False,
            "confidence":  0.0–1.0,
            "description": "The bean is fragmented — chipped or broken into pieces.",
            "scores":      {"burnt": float, "normal": float, ...}
        }
    """
    if image.mode != "RGB":
        image = image.convert("RGB")

    tensor = _transform(image).unsqueeze(0)   # (1, 3, H, W)
    logits = model(tensor)                     # (1, num_classes)
    probs  = torch.softmax(logits, dim=1)[0]   # (num_classes,)

    pred_idx   = probs.argmax().item()
    label      = classes[pred_idx]
    confidence = probs[pred_idx].item()
    scores     = {cls: probs[i].item() for i, cls in enumerate(classes)}

    # A label is a defect if it's in DEFECT_CLASSES, or if it's the legacy "defect" label
    is_defect = label in DEFECT_CLASSES or label == "defect"
    description = CLASS_DESCRIPTIONS.get(label, f"Classified as '{label}'.")

    return {
        "label":       label,
        "is_defect":   is_defect,
        "confidence":  confidence,
        "description": description,
        "scores":      scores,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict coffee bean defect from an image")
    parser.add_argument("image", help="Path to the coffee bean image")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH,
                        help="Path to trained model checkpoint (.pth)")
    args = parser.parse_args()

    model, classes = load_model(args.model)
    image = Image.open(args.image)
    result = predict(image, model, classes)

    status = "DEFECT" if result["is_defect"] else "GOOD"
    conf   = result["confidence"] * 100
    print(f"\nResult     : {status} ({result['label']})")
    print(f"Confidence : {conf:.1f}%")
    print(f"Details    : {result['description']}")
    print("\nScores:")
    for cls, score in result["scores"].items():
        bar = "█" * int(score * 30)
        print(f"  {cls:8s}  {score*100:5.1f}%  {bar}")


if __name__ == "__main__":
    main()
