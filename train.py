import os
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import pandas as pd
from tqdm import tqdm
from src.config import (
    TRAIN_CSV, VAL_CSV, DATA_DIR, DEVICE, BATCH_SIZE, 
    LEARNING_RATE, WEIGHT_DECAY, EPOCHS, BEST_MODEL_PATH,
    NUM_SPECIES, NUM_HEALTH, PRETRAINED_LEAF_MODEL_PATH,
    LEAF_TRAIN_CSV, LEAF_VAL_CSV
)
from src.models import TreescapeFullModel
from src.data import get_dataloader, TreescapeDataset
from src.utils import calculate_accuracy, validate
from src.preprocess import run_preprocessing

def train_one_epoch(model, train_loader, optimizer, criterion_species, criterion_health, device, epoch, total_epochs):
    model.train()
    epoch_loss, epoch_spec_acc, epoch_heal_acc = 0, 0, 0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{total_epochs}", unit="batch")
    for i, (rgb, thermal, spec_labels, heal_labels) in enumerate(pbar):
        rgb, thermal = rgb.to(device), thermal.to(device)
        spec_labels, heal_labels = spec_labels.to(device), heal_labels.to(device)

        optimizer.zero_grad()
        spec_logits, heal_logits = model(rgb, thermal)

        # Species loss (only if targets are within bounds [0, NUM_SPECIES-1])
        mask_spec = (spec_labels >= 0) & (spec_labels < NUM_SPECIES)
        if mask_spec.any():
            loss_s = criterion_species(spec_logits[mask_spec], spec_labels[mask_spec])
        else:
            loss_s = torch.tensor(0.0, device=device, requires_grad=True)

        loss_h = criterion_health(heal_logits, heal_labels)
        total_loss = loss_s + loss_h

        total_loss.backward()
        optimizer.step()

        batch_loss = total_loss.item()
        epoch_loss += batch_loss
        
        batch_spec_acc = calculate_accuracy(spec_logits[mask_spec], spec_labels[mask_spec]).item() if mask_spec.any() else 0
        epoch_spec_acc += batch_spec_acc
        
        batch_heal_acc = calculate_accuracy(heal_logits, heal_labels).item()
        epoch_heal_acc += batch_heal_acc

        # Update progress bar
        pbar.set_postfix({
            'loss': f"{batch_loss:.3f}",
            'spec': f"{batch_spec_acc:.1%}",
            'heal': f"{batch_heal_acc:.1%}"
        })

    avg_count = len(train_loader) if len(train_loader) > 0 else 1
    return epoch_loss / avg_count, epoch_spec_acc / avg_count, epoch_heal_acc / avg_count

def main():
    parser = argparse.ArgumentParser(description="Treescape Project Training Script")
    parser.add_argument("--mode", type=str, choices=["joint", "pretrain"], default="joint",
                        help="Train mode: 'joint' for Leaf+Tree, 'pretrain' for Leaf only.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of epochs to train.")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size for training.")
    parser.add_argument("--subsample", type=float, default=None, 
                        help="Fraction of dataset to use (e.g. 0.1 for 10%). Useful for fast pre-training.")
    args = parser.parse_args()

    # 0. Preprocessing (Setup data and splits)
    run_preprocessing()

    # 1. Setup Data Paths based on mode
    if args.mode == "pretrain":
        print("--- RUNNING PRE-TRAIN MODE (LEAF ONLY) ---")
        train_csv, val_csv = LEAF_TRAIN_CSV, LEAF_VAL_CSV
        output_path = PRETRAINED_LEAF_MODEL_PATH
    else:
        print("--- RUNNING JOINT TRAINING MODE ---")
        train_csv, val_csv = TRAIN_CSV, VAL_CSV
        output_path = BEST_MODEL_PATH

    # 2. Subsampling Logic
    if args.subsample and args.subsample > 0 and args.subsample < 1.0:
        print(f"Subsampling dataset to {args.subsample:.1%}...")
        # We manually load and slice to control size
        for target_csv in [train_csv, val_csv]:
            df = pd.read_csv(target_csv)
            df = df.sample(frac=args.subsample, random_state=42)
            temp_csv = target_csv.replace(".csv", "_subsampled.csv")
            df.to_csv(temp_csv, index=False)
            if target_csv == train_csv: train_csv = temp_csv
            else: val_csv = temp_csv

    # 3. Setup Data Loaders
    print(f"Loading data from {train_csv}...")
    train_loader = get_dataloader(train_csv, DATA_DIR, batch_size=args.batch_size, is_train=True, use_sampler=(args.mode == "joint"))
    val_loader = get_dataloader(val_csv, DATA_DIR, batch_size=args.batch_size, is_train=False, shuffle=False)

    # 4. Initialize Model
    print(f"Initializing model on {DEVICE}...")
    model = TreescapeFullModel(num_species=NUM_SPECIES, num_health=NUM_HEALTH).to(DEVICE)

    # 5. Load leaf-pretrainer if in joint mode
    if args.mode == "joint" and os.path.exists(PRETRAINED_LEAF_MODEL_PATH):
        print(f"✨ Found Leaf Pre-trainer at {PRETRAINED_LEAF_MODEL_PATH}. Loading weights...")
        try:
            model.load_state_dict(torch.load(PRETRAINED_LEAF_MODEL_PATH, map_location=DEVICE), strict=False)
            print("Successfully loaded leaf pathology weights!")
        except Exception as e:
            print(f"Warning: Could not load pre-trained weights: {e}")

    # 6. Setup Optimizer, Loss, and Scheduler
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    # Cosine decay: large steps early, tiny steps at the end to fine-tune
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    criterion_species = nn.CrossEntropyLoss()
    # Plain CrossEntropyLoss — balanced by the WeightedRandomSampler in the dataloader
    criterion_health = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    print(f"Starting training on {args.mode} for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        # Training Phase
        t_loss, t_spec_acc, t_heal_acc = train_one_epoch(
            model, train_loader, optimizer, criterion_species, criterion_health, DEVICE, epoch, args.epochs
        )

        # Validation Phase
        v_loss, v_spec, v_heal = validate(
            model, val_loader, criterion_species, criterion_health, DEVICE
        )

        print(f"VALID -> Loss: {v_loss:.4f} | Spec: {v_spec:.2%} | Heal: {v_heal:.2%}")

        # Save Checkpoint (Priority: Health accuracy for trees)
        current_metric = v_heal
        if current_metric > best_val_acc:
            best_val_acc = current_metric
            torch.save(model.state_dict(), output_path)
            print(f"🌟 Saved New Best Model to {output_path}")

        # Step cosine scheduler at end of each epoch
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch+1} finished. Current LR: {current_lr:.6f}\n")


    print(f"Training finished. Best Model saved at {output_path}")

if __name__ == "__main__":
    main()
