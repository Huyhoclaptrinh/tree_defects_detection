import os
import pandas as pd
import re
import zipfile
from sklearn.model_selection import train_test_split
from .config import (
    ZIP_FILE, DATA_DIR, MASTER_CSV, TRAIN_CSV, VAL_CSV, BASE_DIR,
    LEAF_MASTER_CSV, LEAF_TRAIN_CSV, LEAF_VAL_CSV, SEED, IGNORE_LABEL,
    FAW_DIR, FAW_TRAIN_CSV, FAW_VAL_CSV, FAW_HEALTH_IDX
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


def extract_tree_id(rgb_path):
    """Identify the physical tree a photo belongs to, so all views of the
    same tree land on the same side of the train/val split.
    Palm files look like Infected_TR011_TR011-1.jpg (TR011 = tree id);
    Rt-trees files look like 0830_397_1.jpg (0830_397 = tree id)."""
    name = os.path.basename(str(rgb_path))
    m = re.search(r'TR(\d+)', name)
    if m:
        return f"palm_TR{m.group(1)}"
    m = re.search(r'(\d{4}_\d{3})', name)
    if m:
        return f"rt_{m.group(1)}"
    return name


def group_split(df, test_size=0.2, seed=SEED):
    """80/20 split that keeps every photo of the same tree in one split,
    done per dataset source so both species stay represented in val."""
    df = df.copy()
    df['_group'] = df['rgb_path'].map(extract_tree_id)
    df['_src'] = df['rgb_path'].astype(str).str.split('/').str[0]
    train_parts, val_parts = [], []
    rng_offset = 0
    for src, part in df.groupby('_src'):
        groups = part['_group'].unique()
        g_train, g_val = train_test_split(
            groups, test_size=test_size, random_state=seed + rng_offset
        )
        train_parts.append(part[part['_group'].isin(set(g_train))])
        val_parts.append(part[part['_group'].isin(set(g_val))])
        rng_offset += 1
    train_set = pd.concat(train_parts).drop(columns=['_group', '_src'])
    val_set = pd.concat(val_parts).drop(columns=['_group', '_src'])
    return train_set, val_set


def build_extra_species_index():
    """Index the Mango and Trunk imagery that ships with the dataset but is
    absent from master_index.csv. These have no thermal pair and no health
    annotation, so they train the species head only (health = IGNORE_LABEL).
    Both are photo/frame sequences, so we split by position in the sorted
    sequence (first 80% train, last 20% val) instead of randomly — adjacent
    frames are near-duplicates and a random split would leak."""
    rows = []

    mango_dir = os.path.join(DATA_DIR, "Mango_Thermal/2019-02-03/RGB")
    if os.path.isdir(mango_dir):
        files = sorted(f for f in os.listdir(mango_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png')))
        for i, f in enumerate(files):
            rows.append({
                'rgb_path': f"Mango_Thermal/2019-02-03/RGB/{f}",
                'thermal_path': "", 'species_idx': 0,
                'health_idx': IGNORE_LABEL,
                '_split': 'val' if i >= int(len(files) * 0.8) else 'train'
            })

    trunk_dir = os.path.join(DATA_DIR, "ForTrunkDetV2/2022-10-11/RGB")
    if os.path.isdir(trunk_dir):
        # Raw video frames only (img_*.jpg): the folder also holds
        # pre-augmented copies (flip_, angle15_, ...) we don't want, and we
        # stride the sequence to cap trunk data near the other species' size.
        files = sorted(f for f in os.listdir(trunk_dir) if f.startswith('img_'))
        stride = max(1, len(files) // 500)
        files = files[::stride]
        for i, f in enumerate(files):
            rows.append({
                'rgb_path': f"ForTrunkDetV2/2022-10-11/RGB/{f}",
                'thermal_path': "", 'species_idx': 3,
                'health_idx': IGNORE_LABEL,
                '_split': 'val' if i >= int(len(files) * 0.8) else 'train'
            })

    if not rows:
        return None, None
    extra = pd.DataFrame(rows)
    extra['pair_id'] = -1
    train = extra[extra['_split'] == 'train'].drop(columns='_split')
    val = extra[extra['_split'] == 'val'].drop(columns='_split')
    print(f"Extra species-only samples: {len(train)} train / {len(val)} val "
          f"(Mango + Trunk, health unlabeled)")
    return train, val


def build_faw_index():
    """Index the FAW maize dataset (Figshare 28388018) as health-labeled
    samples. The FLIR RGB and thermal images use unrelated naming schemes and
    ship without a pairing manifest, so we do NOT fabricate RGB-thermal pairs.
    Instead each image is a single-modality sample (the loader fills the
    missing modality with a blank), species left unknown:
      - thermal images  -> thermal + blank RGB   (trains SR/projection/thermal)
      - RGB images      -> RGB + blank thermal    (augments the health head)
    Split by filename order per (class, modality) so near-duplicate shots don't
    straddle the train/val boundary. Returns (train_df, val_df) or (None, None)
    if the dataset isn't present."""
    if not os.path.isdir(FAW_DIR):
        return None, None

    specs = [
        # (subdir, modality-column, health_idx)
        ("IFR/Healthy (FLIR)", "thermal_path", 0),
        ("IFR/FAW (FLIR)",     "thermal_path", FAW_HEALTH_IDX),
        ("RGB/Healthy (FLIR)", "rgb_path",     0),
        ("RGB/FAW (FLIR)",     "rgb_path",     FAW_HEALTH_IDX),
    ]
    rel_root = os.path.relpath(FAW_DIR, DATA_DIR)  # "FAW_Maize"
    train_rows, val_rows = [], []
    for subdir, modality_col, health_idx in specs:
        abs_dir = os.path.join(FAW_DIR, subdir)
        if not os.path.isdir(abs_dir):
            continue
        files = sorted(f for f in os.listdir(abs_dir)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png')))
        cut = int(len(files) * 0.8)
        for i, f in enumerate(files):
            rel = f"{rel_root}/{subdir}/{f}"
            row = {'rgb_path': "", 'thermal_path': "",
                   'species_idx': IGNORE_LABEL, 'health_idx': health_idx,
                   'pair_id': -1}
            row[modality_col] = rel
            (val_rows if i >= cut else train_rows).append(row)

    if not train_rows:
        return None, None
    train_df = pd.DataFrame(train_rows)
    val_df = pd.DataFrame(val_rows)
    print(f"FAW maize samples: {len(train_df)} train / {len(val_df)} val "
          f"(thermal + RGB, health-labeled, species unknown)")
    return train_df, val_df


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

    # 6. Split the tree data, grouped by physical tree to prevent leakage
    print(f"Splitting tree data for {TRAIN_CSV} (grouped by tree id)...")
    train_set, val_set = group_split(df)

    # 6b. Add Mango + Trunk species-only samples missing from the master index
    extra_train, extra_val = build_extra_species_index()
    if extra_train is not None:
        train_set = pd.concat([train_set, extra_train], ignore_index=True)
        val_set = pd.concat([val_set, extra_val], ignore_index=True)

    train_set.to_csv(TRAIN_CSV, index=False)
    val_set.to_csv(VAL_CSV, index=False)
    print(f"Saved splits: {len(train_set)} train / {len(val_set)} val")

    # 7. Split the leaf data
    if os.path.exists(LEAF_MASTER_CSV):
        m_df = pd.read_csv(LEAF_MASTER_CSV)

        # Handle different column names in master_leaf_index.csv
        if 'image_path' in m_df.columns:
            m_df.rename(columns={'image_path': 'rgb_path'}, inplace=True)
        if 'thermal_path' not in m_df.columns:
            m_df['thermal_path'] = ""  # Dummy empty thermal path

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

        # Leaf species ids (Med_Plant sub-folders, Rubber, Olive) live in a
        # different label space than the tree species head — training on them
        # would corrupt it. Mask them out; leaf pre-training is health-only.
        m_df['species_idx'] = IGNORE_LABEL

        print(f"Splitting leaf data for {LEAF_TRAIN_CSV} (stratified by health)...")
        leaf_train, leaf_val = train_test_split(
            m_df, test_size=0.2, random_state=SEED, stratify=m_df['health_idx']
        )

        # 7b. FAW maize thermal+RGB health data. Written as its own index and
        # also folded into the leaf pretraining split, so `--mode pretrain`
        # gives the thermal branch real thermal signal (leaf data is RGB-only).
        faw_train, faw_val = build_faw_index()
        if faw_train is not None:
            faw_train.to_csv(FAW_TRAIN_CSV, index=False)
            faw_val.to_csv(FAW_VAL_CSV, index=False)
            print(f"Saved FAW splits: {len(faw_train)} train / {len(faw_val)} val")
            leaf_train = pd.concat([leaf_train, faw_train], ignore_index=True)
            leaf_val = pd.concat([leaf_val, faw_val], ignore_index=True)

        leaf_train.to_csv(LEAF_TRAIN_CSV, index=False)
        leaf_val.to_csv(LEAF_VAL_CSV, index=False)
        print(f"Saved pretrain (leaf+FAW) splits: {len(leaf_train)} train / {len(leaf_val)} val")

if __name__ == "__main__":
    run_preprocessing()
