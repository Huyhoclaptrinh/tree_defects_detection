import os
import torch
import matplotlib.pyplot as plt
import numpy as np
from src.config import VAL_CSV, DATA_DIR, DEVICE, BEST_MODEL_PATH, NUM_SPECIES, NUM_HEALTH
from src.models import TreescapeFullModel
from src.data import get_dataloader
from src.utils import analyze_errors

def unnormalize(tensor):
    """Un-normalize an RGB tensor to show it properly."""
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(tensor.device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(tensor.device)
    tensor = tensor * std + mean
    return torch.clamp(tensor, 0, 1)

def run_inference():
    # 1. Setup Data
    val_loader = get_dataloader(VAL_CSV, DATA_DIR, batch_size=16, is_train=False, shuffle=False)

    # 2. Load Model
    model = TreescapeFullModel(num_species=NUM_SPECIES, num_health=NUM_HEALTH).to(DEVICE)
    if os.path.exists(BEST_MODEL_PATH):
        # strict=False so an older checkpoint still loads when the architecture
        # has since gained layers (those are left randomly initialized).
        missing, unexpected = model.load_state_dict(
            torch.load(BEST_MODEL_PATH, map_location=DEVICE), strict=False
        )
        print(f"Loaded weights from {BEST_MODEL_PATH}")
        if missing:
            print(f"  ⚠️  Randomly-initialized (not in checkpoint): {missing}")
        if unexpected:
            print(f"  ⚠️  Ignored unexpected keys: {unexpected}")
    else:
        print(f"Warning: {BEST_MODEL_PATH} not found. Running with random weights.")

    # 3. Analyze Errors
    print("Analyzing misclassified samples...")
    errors = analyze_errors(model, val_loader, DEVICE)
    print(f"Total misclassified unique batches found: {len(errors)}")

    if len(errors) > 0:
        print("Generating visualization for a sample of errors...")
        # Collect up to 8 individual images
        sample_imgs = []
        sample_titles = []
        
        for batch_error in errors:
            num_errors_in_batch = batch_error['rgb'].size(0)
            for i in range(num_errors_in_batch):
                if len(sample_imgs) >= 8:
                    break
                
                rgb_tensor = batch_error['rgb'][i]
                p_s = batch_error['pred_spec'][i].item()
                g_s = batch_error['gt_spec'][i].item()
                p_h = batch_error['pred_heal'][i].item()
                g_h = batch_error['gt_heal'][i].item()
                
                rgb_clean = unnormalize(rgb_tensor).cpu()
                img_np = rgb_clean.permute(1, 2, 0).numpy()
                
                sample_imgs.append(img_np)
                # Keep titles short
                sample_titles.append(f"Spec:{p_s}(T={g_s})\nHeal:{p_h}(T={g_h})")
                
            if len(sample_imgs) >= 8:
                break
                
        # Plotting
        num_imgs = len(sample_imgs)
        cols = 4
        rows = (num_imgs + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
        if rows == 1:
            axes = [axes]
        else:
            axes = [ax for row in axes for ax in row]
            
        for idx, ax in enumerate(axes):
            if idx < num_imgs:
                ax.imshow(sample_imgs[idx])
                ax.set_title(sample_titles[idx], fontsize=10)
                ax.axis('off')
            else:
                ax.axis('off')
                
        plt.tight_layout()
        save_path = "error_analysis.png"
        plt.savefig(save_path, facecolor='white', transparent=False)
        print(f"Successfully saved error visualization to {save_path}")

if __name__ == "__main__":
    run_inference()

