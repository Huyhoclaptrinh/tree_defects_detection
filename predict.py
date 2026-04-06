import torch
import matplotlib.pyplot as plt
from src.config import VAL_CSV, DATA_DIR, DEVICE, BEST_MODEL_PATH, NUM_SPECIES, NUM_HEALTH
from src.models import TreescapeFullModel
from src.data import get_dataloader
from src.utils import analyze_errors

def run_inference():
    # 1. Setup Data
    val_loader = get_dataloader(VAL_CSV, DATA_DIR, batch_size=16, is_train=False, shuffle=False)

    # 2. Load Model
    model = TreescapeFullModel(num_species=NUM_SPECIES, num_health=NUM_HEALTH).to(DEVICE)
    if os.path.exists(BEST_MODEL_PATH):
        model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
        print(f"Loaded weights from {BEST_MODEL_PATH}")
    else:
        print(f"Warning: {BEST_MODEL_PATH} not found. Running with random weights.")

    # 3. Analyze Errors
    print("Analyzing misclassified samples...")
    errors = analyze_errors(model, val_loader, DEVICE)
    print(f"Total misclassified unique batches found: {len(errors)}")

    if len(errors) > 0:
        print("Tip: You can now access error details in the 'errors' list for visualization.")
        # Example visualization of the first error image
        # plt.imshow(errors[0]['rgb'][0].permute(1, 2, 0))
        # plt.title(f"Pred: {errors[0]['pred_spec'][0]}, GT: {errors[0]['gt_spec'][0]}")
        # plt.show()

if __name__ == "__main__":
    import os
    run_inference()
