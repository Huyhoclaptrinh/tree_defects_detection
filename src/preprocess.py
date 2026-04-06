import os
import pandas as pd
import re
import zipfile
from sklearn.model_selection import train_test_split
from .config import (
    ZIP_FILE, DATA_DIR, MASTER_CSV, TRAIN_CSV, VAL_CSV, BASE_DIR,
    LEAF_MASTER_CSV, LEAF_TRAIN_CSV, LEAF_VAL_CSV
)

def extract_data():
    # 1. Top-level extraction
    if not os.path.exists(DATA_DIR):
        print(f"Extracting {ZIP_FILE}...")
        with zipfile.ZipFile(ZIP_FILE, 'r') as zip_ref:
            zip_ref.extractall(BASE_DIR)
        print("Extraction complete.")
    
    # 2. Extract leaf_final_dataset_224 (it contains the .pt tensors)
    leaf_zip = os.path.join(DATA_DIR, "leaf_final_dataset_224.zip")
    if os.path.exists(leaf_zip):
        leaf_marker = os.path.join(DATA_DIR, "leaf_final_dataset_224/.extracted")
        if not os.path.exists(leaf_marker):
            print(f"Extracting leaf tensors from {leaf_zip}...")
            with zipfile.ZipFile(leaf_zip, 'r') as zip_ref:
                zip_ref.extractall(DATA_DIR)
            os.remove(leaf_zip) # SAVE STORAGE
            os.makedirs(os.path.dirname(leaf_marker), exist_ok=True)
            with open(leaf_marker, 'w') as f: f.write("done")

    # 3. Dedicated extraction for sub-directories (RGB.zip, Thermal.zip)
    # We only do this for folders that NEED them (Rt-trees, etc.)
    sub_dirs = [
        "Rt-trees/2024-01-04",
        "Mango_Thermal/2019-02-03",
        "Pakistan_Date_Palm_Tree/2025-04-10",
        "ForTrunkDetV2/2022-10-11"
    ]
    for rel_path in sub_dirs:
        dir_path = os.path.join(DATA_DIR, rel_path)
        if not os.path.exists(dir_path): continue
        
        for zip_name in ["RGB.zip", "Thermal.zip"]:
            zip_path = os.path.join(dir_path, zip_name)
            if os.path.exists(zip_path):
                # Use a specific marker per file to avoid double-extraction
                marker = zip_path + ".extracted"
                if not os.path.exists(marker):
                    print(f"Extracting {zip_path}...")
                    try:
                        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                            # Extract to the rel_path folder (parent of RGB/Thermal)
                            zip_ref.extractall(dir_path)
                        os.remove(zip_path) # SAVE STORAGE
                        with open(marker, 'w') as f: f.write("done")
                    except Exception as e:
                        print(f"Failed to extract {zip_path}: {e}")


def convert_to_tif_if_pattern_matches(path):
    if 'Rt-trees' in path and path.endswith('.png'):
        base_name_without_ext = os.path.splitext(os.path.basename(path))[0]
        if re.match(r'0830_\d{3}$', base_name_without_ext):
            return path.replace('.png', '.tif')
    return path

def run_preprocessing():
    # 0. Extraction (with marker)
    marker_file = os.path.join(DATA_DIR, ".extracted_marker")
    if not os.path.exists(marker_file):
        extract_data()
        with open(marker_file, 'w') as f:
            f.write("done")
    else:
        print("Data already extracted (marker found).")

    if not os.path.exists(MASTER_CSV):
        print(f"Error: {MASTER_CSV} not found!")
        return

    print("Cleaning master index...")
    df = pd.read_csv(MASTER_CSV)

    # 1. Correct RT-Trees path + date + folder
    df['rgb_path'] = df['rgb_path'].str.replace(r'RT-Trees/(RGB/)?', 'Rt-trees/2024-01-04/RGB/', regex=True)
    df['thermal_path'] = df['thermal_path'].str.replace(r'RT-Trees/(Thermal/)?', 'Rt-trees/2024-01-04/Thermal/', regex=True)
    df['thermal_path'] = df['thermal_path'].str.replace('Thermal/Thermal/', 'Thermal/', regex=False)

    # 2. ForTrunkDetV2 correction
    df['rgb_path'] = df['rgb_path'].str.replace(r'ForTrunkDetV2/2022-10-11/(RGB/)?', 'ForTrunkDetV2/2022-10-11/RGB/', regex=True)
    df['thermal_path'] = df['thermal_path'].str.replace(r'ForTrunkDetV2/2022-10-11/(Thermal/)?', 'ForTrunkDetV2/2022-10-11/Thermal/', regex=True)

    # 3. Palm correction (pointing to Pakistan_Date_Palm_Tree)
    df['rgb_path'] = df['rgb_path'].str.replace(r'Palm/(RGB/)?', 'Pakistan_Date_Palm_Tree/2025-04-10/RGB/', regex=True)
    df['thermal_path'] = df['thermal_path'].str.replace(r'Palm/(Thermal/)?', 'Pakistan_Date_Palm_Tree/2025-04-10/Thermal/', regex=True)

    # 4. Mango correction
    # If it's a .pt file, it's likely in leaf_final_dataset_224
    mask_pt = df['rgb_path'].str.contains('.pt', na=False)
    # For .pt files: Mango/ -> leaf_final_dataset_224/
    df.loc[mask_pt, 'rgb_path'] = df.loc[mask_pt, 'rgb_path'].str.replace(r'Mango/(RGB/)?', 'leaf_final_dataset_224/RGB/', regex=True)
    df.loc[mask_pt, 'thermal_path'] = df.loc[mask_pt, 'thermal_path'].str.replace(r'Mango/(Thermal/)?', 'leaf_final_dataset_224/Thermal/', regex=True)
    # For non-.pt files: Mango/ -> Mango_Thermal/2019-02-03/
    df.loc[~mask_pt, 'rgb_path'] = df.loc[~mask_pt, 'rgb_path'].str.replace(r'Mango/(RGB/)?', 'Mango_Thermal/2019-02-03/RGB/', regex=True)
    df.loc[~mask_pt, 'thermal_path'] = df.loc[~mask_pt, 'thermal_path'].str.replace(r'Mango/(Thermal/)?', 'Mango_Thermal/2019-02-03/Thermal/', regex=True)

    # 5. Correct file extensions in Rt-trees
    mask_rt = df['thermal_path'].str.contains('Rt-trees', na=False)
    mask_jpg = mask_rt & df['thermal_path'].str.endswith('.jpg', na=False)
    df.loc[mask_jpg, 'thermal_path'] = df.loc[mask_jpg, 'thermal_path'].str.replace('.jpg', '.png', regex=False)
    df.loc[mask_rt, 'thermal_path'] = df.loc[mask_rt, 'thermal_path'].apply(convert_to_tif_if_pattern_matches)

    # 5. If using .pt files, Dataset class needs to use torch.load instead of Image.open
    # Let's handle this in TreescapeDataset class in data.py later.

    # 6. Split data (Both main and leaf indices if they exist)
    job_list = [
        (df, TRAIN_CSV, VAL_CSV),
        (LEAF_MASTER_CSV, LEAF_TRAIN_CSV, LEAF_VAL_CSV)
    ]
    
    for master, train, val in job_list:
        if isinstance(master, str):
            if not os.path.exists(master): continue
            m_df = pd.read_csv(master)
            
            # Handle different column names in master_leaf_index.csv
            if 'image_path' in m_df.columns:
                m_df.rename(columns={'image_path': 'rgb_path'}, inplace=True)
            if 'thermal_path' not in m_df.columns:
                m_df['thermal_path'] = "" # Dummy empty thermal path
            
            # The leaf index might already contain 'Leaf/' or nothing
            m_df['rgb_path'] = m_df['rgb_path'].str.replace('Leaf/', 'leaf_final_dataset_224/RGB/', regex=False)
            m_df['thermal_path'] = m_df['thermal_path'].str.replace('Leaf/', 'leaf_final_dataset_224/Thermal/', regex=False)

            # Ensure leaf paths include the parent directory if missing
            def ensure_prefix(p):
                if not isinstance(p, str): return p
                if 'leaf_final_dataset_224' not in p and any(cat in p for cat in ['Med_Plant', 'Rubber', 'Olive']):
                    return 'leaf_final_dataset_224/' + p
                return p
            m_df['rgb_path'] = m_df['rgb_path'].apply(ensure_prefix)
            m_df['thermal_path'] = m_df['thermal_path'].apply(ensure_prefix)
        else:
            m_df = master # Already processed main df
        
        print(f"Splitting data for {train}...")
        train_set, val_set = train_test_split(
            m_df, test_size=0.2, random_state=42, stratify=m_df['species_idx']
        )
        train_set.to_csv(train, index=False)
        val_set.to_csv(val, index=False)
        print(f"Saved splits to {train} and {val}")

if __name__ == "__main__":
    run_preprocessing()
