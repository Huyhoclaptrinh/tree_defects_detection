import os
import random
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import torchvision.transforms.functional as TF

class TreescapeDataset(Dataset):
    def __init__(self, csv_file, root_dir, is_train=True, rgb_size=(224, 224), thermal_size=(112, 112)):
        self.data_info = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.is_train = is_train
        self.rgb_size = rgb_size
        self.th_size = thermal_size
        
        # Fixed normalization for RGB
        self.normalize_rgb = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        # RGB-only augmentations (color doesn't affect thermal)
        self.rgb_jitter = transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1)
        self.random_erasing = transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3))

    def __len__(self):
        return len(self.data_info)

    def apply_sync_transform(self, rgb_img, th_img):
        """Applies the same geometric transforms to both images.
        Refined for agricultural context: Perspective is subtle, 
        and we avoid upside-down flips which confuse the species head.
        """
        # 1. Random Horizontal Flip (Safe and effective)
        if random.random() > 0.5:
            rgb_img = TF.hflip(rgb_img)
            th_img = TF.hflip(th_img)

        # 2. Random Rotation (Moderate)
        angle = random.uniform(-15, 15)
        rgb_img = TF.rotate(rgb_img, angle)
        th_img = TF.rotate(th_img, angle)

        # 3. Random Perspective (Subtle - simulates slight camera tilt)
        if random.random() > 0.3:
            distortion = random.uniform(0.05, 0.15)
            start_points, end_points = transforms.RandomPerspective.get_params(
                rgb_img.width, rgb_img.height, distortion
            )
            rgb_img = TF.perspective(rgb_img, start_points, end_points)
            th_img = TF.perspective(th_img, start_points, end_points)

        # 4. Random Affine with Shear (Simulates camera roll – very subtle)
        if random.random() > 0.3:
            shear_x = random.uniform(-5, 5)
            rgb_img = TF.affine(rgb_img, angle=0, translate=[0, 0], scale=1.0, shear=[shear_x, 0])
            th_img = TF.affine(th_img, angle=0, translate=[0, 0], scale=1.0, shear=[shear_x, 0])

        # 5. Random Resized Crop (Maintain focus on tree regions)
        i, j, h, w = transforms.RandomResizedCrop.get_params(
            rgb_img, scale=(0.85, 1.0), ratio=(0.95, 1.05)
        )
        rgb_img = TF.resized_crop(rgb_img, i, j, h, w, self.rgb_size)
        th_img = TF.resized_crop(th_img, i, j, h, w, self.th_size)

        return rgb_img, th_img



    def __getitem__(self, idx):
        rgb_rel = str(self.data_info.iloc[idx]['rgb_path']) if pd.notna(self.data_info.iloc[idx]['rgb_path']) else ""
        th_rel = str(self.data_info.iloc[idx]['thermal_path']) if pd.notna(self.data_info.iloc[idx]['thermal_path']) else ""
        
        rgb_path = os.path.join(self.root_dir, rgb_rel) if rgb_rel else ""
        th_path = os.path.join(self.root_dir, th_rel) if th_rel else ""

        # --- LOAD IMAGES ---
        # Note: We Load as PIL first to apply functional transforms easily
        try:
            if rgb_path and os.path.exists(rgb_path) and not rgb_path.endswith('.pt'):
                rgb_img = Image.open(rgb_path).convert('RGB')
            else:
                rgb_img = Image.new('RGB', self.rgb_size, (0, 0, 0))
        except Exception as e:
            print(f"[data] WARNING: failed to load RGB '{rgb_path}' ({e}) — substituting black image")
            rgb_img = Image.new('RGB', self.rgb_size, (0, 0, 0))

        try:
            if th_path and os.path.exists(th_path) and not th_path.endswith('.pt') and not os.path.isdir(th_path):
                th_img = Image.open(th_path).convert('L')
            else:
                th_img = Image.new('L', self.th_size, 0)
        except Exception as e:
            print(f"[data] WARNING: failed to load thermal '{th_path}' ({e}) — substituting blank thermal")
            th_img = Image.new('L', self.th_size, 0)

        # --- APPLY TRANSFORMATIONS ---
        if self.is_train:
            # Synchronized geometric transforms
            rgb_img, th_img = self.apply_sync_transform(rgb_img, th_img)
            
            # Modality-specific transforms
            rgb_img = self.rgb_jitter(rgb_img)
            rgb_tensor = TF.to_tensor(rgb_img)
            rgb_tensor = self.normalize_rgb(rgb_tensor)
            rgb_tensor = self.random_erasing(rgb_tensor) # Help with missing features
            
            th_tensor = TF.to_tensor(th_img)
            # Add subtle Gaussian Noise to Thermal (simulates sensor noise)
            if random.random() > 0.5:
                noise = torch.randn(th_tensor.size()) * 0.02
                th_tensor = torch.clamp(th_tensor + noise, 0, 1)
        else:
            # Validation: Simple resize and normalize
            rgb_img = TF.resize(rgb_img, self.rgb_size)
            th_img = TF.resize(th_img, self.th_size)
            rgb_tensor = TF.to_tensor(rgb_img)
            rgb_tensor = self.normalize_rgb(rgb_tensor)
            th_tensor = TF.to_tensor(th_img)

        # Handle .pt files (Rare in joint mode, but kept for robustness)
        # Note: Functional transforms above handle PIL. If we had .pt, we'd skip augmentation for them or convert.
        # Given current pipeline, images are preferred for augmentation.

        species_label = int(self.data_info.iloc[idx]['species_idx'])
        health_label = int(self.data_info.iloc[idx]['health_idx'])

        return rgb_tensor, th_tensor, species_label, health_label

def get_dataloader(csv_file, root_dir, batch_size=16, is_train=True, shuffle=True, use_sampler=False):
    from src.config import NUM_WORKERS
    dataset = TreescapeDataset(csv_file, root_dir, is_train=is_train)

    # pin_memory only helps CUDA host->device copies; on MPS/CPU it just warns
    pin = torch.cuda.is_available()
    loader_kwargs = dict(
        num_workers=NUM_WORKERS,
        pin_memory=pin,
        persistent_workers=NUM_WORKERS > 0,
    )

    if is_train and use_sampler:
        # --- Weighted Random Sampler ---
        # Computes per-sample weights based on inverse health class frequency.
        # This oversamples minority classes (diseased/stressed trees) so the model
        # sees each health class equally often, without duplicating raw files.
        health_labels = dataset.data_info['health_idx'].values
        class_counts = pd.Series(health_labels).value_counts().sort_index()
        # sqrt dampens the overcorrection — still oversample minorities
        # but don't flood batches with Stressed samples at the expense of everything else
        # Keyed by label value (labels may be sparse, e.g. include -1 for
        # "health unknown" species-only samples) — positional indexing would
        # silently pair labels with the wrong weights.
        weight_by_label = {
            label: 1.0 / (count ** 0.5)
            for label, count in class_counts.items()
        }
        sample_weights = torch.tensor(
            [weight_by_label[label] for label in health_labels], dtype=torch.float32
        )
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        print(f"[Sampler] Health class counts: {class_counts.to_dict()}")
        print(f"[Sampler] Class weights: { {k: round(v, 4) for k, v in weight_by_label.items()} }")
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler, **loader_kwargs)

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, **loader_kwargs)
