"""
Quick single-image test for TreescapeFullModel.
Usage: python test_single_image.py
       python test_single_image.py --rgb path/to/rgb.jpg --thermal path/to/thermal.jpg
"""

import os
import argparse
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from src.config import DEVICE, BEST_MODEL_PATH, NUM_SPECIES, NUM_HEALTH
from src.models import TreescapeFullModel

# -------------------------------------------------------------------
# Label maps — edit these to match your actual dataset labels
# -------------------------------------------------------------------
SPECIES_NAMES = {
    0: "Mango",
    1: "Palm",
    2: "Rubber Tree",
    3: "Trunk"
}
HEALTH_NAMES = {
    0: "Healthy",
    1: "Stressed",
    2: "Diseased"
}

# -------------------------------------------------------------------
# Default test image (a real Mango RGB from your dataset)
# -------------------------------------------------------------------
DEFAULT_RGB     = "Treescape_Project/Mango_Thermal/2019-02-03/RGB/1.jpg"
DEFAULT_THERMAL = None  # No paired thermal → will use blank thermal


def load_rgb(path, size=(224, 224)):
    img = Image.open(path).convert("RGB")
    img = TF.resize(img, size)
    tensor = TF.to_tensor(img)
    tensor = TF.normalize(tensor,
                          mean=[0.485, 0.456, 0.406],
                          std=[0.229, 0.224, 0.225])
    return tensor.unsqueeze(0)  # [1, 3, 224, 224]


def load_thermal(path, size=(112, 112)):
    """Load a real thermal image, or return a zero tensor if no path given."""
    if path and os.path.exists(path):
        img = Image.open(path).convert("L")
        img = TF.resize(img, size)
        tensor = TF.to_tensor(img)
        return tensor.unsqueeze(0)  # [1, 1, 112, 112]
    else:
        print("  ⚠️  No thermal image provided — using blank (zero) thermal.")
        return torch.zeros(1, 1, 112, 112)


def predict(model, rgb_tensor, thermal_tensor, device):
    model.eval()
    rgb_tensor     = rgb_tensor.to(device)
    thermal_tensor = thermal_tensor.to(device)

    with torch.no_grad():
        spec_logits, heal_logits = model(rgb_tensor, thermal_tensor)

    spec_probs = torch.softmax(spec_logits, dim=1)[0]
    heal_probs = torch.softmax(heal_logits, dim=1)[0]

    return spec_probs.cpu(), heal_probs.cpu()


def print_bar(label, prob, width=30):
    filled = int(prob * width)
    bar = "█" * filled + "░" * (width - filled)
    print(f"  {label:<12} [{bar}]  {prob:.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb",     default=DEFAULT_RGB,     help="Path to RGB image")
    parser.add_argument("--thermal", default=DEFAULT_THERMAL, help="Path to Thermal image (optional)")
    parser.add_argument("--model",   default=BEST_MODEL_PATH, help="Path to .pth checkpoint")
    args = parser.parse_args()

    print("\n" + "="*55)
    print("   🌳  Treescape Model — Single Image Test")
    print("="*55)

    # --- Load Model ---
    print(f"\n📦 Loading model from: {args.model}")
    model = TreescapeFullModel(num_species=NUM_SPECIES, num_health=NUM_HEALTH).to(DEVICE)
    if os.path.exists(args.model):
        missing, unexpected = model.load_state_dict(
            torch.load(args.model, map_location=DEVICE), strict=False
        )
        if missing:
            print(f"   ⚠️  New layers (random init): {missing}")
        if unexpected:
            print(f"   ⚠️  Unused keys in checkpoint: {unexpected}")
        print(f"   ✅ Weights loaded (strict=False — retrain to fully use new architecture).")
    else:
        print(f"   ⚠️  No trained weights found at {args.model}.")
        print(f"   ⚠️  Running with RANDOM weights — results will be meaningless!")

    # --- Load Images ---
    print(f"\n🖼️  RGB Image:     {args.rgb}")
    print(f"🌡️  Thermal Image: {args.thermal or 'None (using blank)'}")

    rgb_tensor     = load_rgb(args.rgb)
    thermal_tensor = load_thermal(args.thermal)

    print(f"\n   RGB tensor shape:     {rgb_tensor.shape}")
    print(f"   Thermal tensor shape: {thermal_tensor.shape}")

    # --- Run Inference ---
    print(f"\n🔍 Running inference on: {DEVICE}...")
    spec_probs, heal_probs = predict(model, rgb_tensor, thermal_tensor, DEVICE)

    # --- Display Results ---
    pred_species = torch.argmax(spec_probs).item()
    pred_health  = torch.argmax(heal_probs).item()

    print("\n" + "-"*55)
    print("  📊 SPECIES PREDICTION")
    print("-"*55)
    for idx, prob in enumerate(spec_probs):
        name = SPECIES_NAMES.get(idx, f"Species {idx}")
        marker = " ← PREDICTED" if idx == pred_species else ""
        print_bar(name, prob.item())
        if marker:
            print(f"             {marker}")

    print("\n" + "-"*55)
    print("  💊 HEALTH PREDICTION")
    print("-"*55)
    for idx, prob in enumerate(heal_probs):
        name = HEALTH_NAMES.get(idx, f"Health {idx}")
        marker = " ← PREDICTED" if idx == pred_health else ""
        print_bar(name, prob.item())
        if marker:
            print(f"             {marker}")

    print("\n" + "="*55)
    print(f"  FINAL RESULT:")
    print(f"  🌳 Species : {SPECIES_NAMES.get(pred_species, pred_species)}"
          f"  ({spec_probs[pred_species]:.1%} confidence)")
    print(f"  💊 Health  : {HEALTH_NAMES.get(pred_health, pred_health)}"
          f"  ({heal_probs[pred_health]:.1%} confidence)")
    print("="*55 + "\n")


if __name__ == "__main__":
    main()
