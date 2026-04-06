import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class TreescapeDataset(Dataset):
    def __init__(self, csv_file, root_dir, is_train=True, rgb_size=(224, 224), thermal_size=(112, 112)):
        self.data_info = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.is_train = is_train
        
        # Base transforms for RGB
        if is_train:
            self.transform_rgb = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomRotation(30),
                transforms.RandomResizedCrop(rgb_size[0], scale=(0.8, 1.0)),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform_rgb = transforms.Compose([
                transforms.Resize(rgb_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
        # Basic transforms for Thermal (always resize and covert to tensor)
        self.transform_th = transforms.Compose([
            transforms.Resize(thermal_size),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.data_info)

    def __getitem__(self, idx):
        # Construct full paths (ensure they are strings to avoid NaN/float errors)
        rgb_rel = str(self.data_info.iloc[idx]['rgb_path']) if pd.notna(self.data_info.iloc[idx]['rgb_path']) else ""
        th_rel = str(self.data_info.iloc[idx]['thermal_path']) if pd.notna(self.data_info.iloc[idx]['thermal_path']) else ""
        
        rgb_path = os.path.join(self.root_dir, rgb_rel) if rgb_rel else ""
        th_path = os.path.join(self.root_dir, th_rel) if th_rel else ""

        # 1. Load RGB
        try:
            if not rgb_path or not os.path.exists(rgb_path):
                rgb_tensor = torch.zeros(3, 224, 224)
            elif rgb_path.endswith('.pt'):
                rgb_tensor = torch.load(rgb_path, map_location='cpu')
                if rgb_tensor.ndim == 2: rgb_tensor = rgb_tensor.unsqueeze(0)
                if rgb_tensor.shape[0] == 1: rgb_tensor = rgb_tensor.repeat(3, 1, 1)
                # Resize if needed (unlikely for .pt)
                if rgb_tensor.shape[1:] != (224, 224):
                    rgb_tensor = torch.nn.functional.interpolate(rgb_tensor.unsqueeze(0), size=(224, 224)).squeeze(0)
            else:
                with Image.open(rgb_path) as im:
                    rgb_tensor = self.transform_rgb(im.convert('RGB'))
        except Exception as e:
            print(f"Error loading RGB {rgb_path}: {e}")
            rgb_tensor = torch.zeros(3, 224, 224)

        # 2. Load Thermal
        try:
            if not th_path or not os.path.exists(th_path) or os.path.isdir(th_path):
                th_tensor = torch.zeros(1, 112, 112)
            elif th_path.endswith('.pt'):
                th_tensor = torch.load(th_path, map_location='cpu')
                if th_tensor.ndim == 2: th_tensor = th_tensor.unsqueeze(0)
                if th_tensor.shape[0] != 1: th_tensor = th_tensor[0:1]
                # Resize if needed
                if th_tensor.shape[1:] != (112, 112):
                    th_tensor = torch.nn.functional.interpolate(th_tensor.unsqueeze(0), size=(112, 112)).squeeze(0)
            else:
                with Image.open(th_path) as im:
                    th_tensor = self.transform_th(im.convert('L'))
        except Exception as e:
            # For leaves, it's normal to miss thermal, so we don't spam if it's empty
            if th_path and not th_path.endswith('/'):
                print(f"Error loading Thermal {th_path}: {e}")
            th_tensor = torch.zeros(1, 112, 112)

        # Get labels
        species_label = int(self.data_info.iloc[idx]['species_idx'])
        health_label = int(self.data_info.iloc[idx]['health_idx'])

        return rgb_tensor, th_tensor, species_label, health_label

def get_dataloader(csv_file, root_dir, batch_size=16, is_train=True, shuffle=True):
    dataset = TreescapeDataset(csv_file, root_dir, is_train=is_train)
    # Using multiple workers to speed up data loading (MacBook Air M4 can handle 4-8 workers easily)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4, pin_memory=True)
