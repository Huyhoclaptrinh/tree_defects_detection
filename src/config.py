import os

# Base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data paths
DATA_DIR = os.path.join(BASE_DIR, "Treescape_Project")
ZIP_FILE = os.path.join(BASE_DIR, "Treescape_Project.zip")
MASTER_CSV = os.path.join(DATA_DIR, "master_index.csv")
LEAF_MASTER_CSV = os.path.join(DATA_DIR, "master_leaf_index.csv")
TRAIN_CSV = os.path.join(BASE_DIR, "train_index.csv")
VAL_CSV = os.path.join(BASE_DIR, "val_index.csv")
LEAF_TRAIN_CSV = os.path.join(BASE_DIR, "train_leaf_index.csv")
LEAF_VAL_CSV = os.path.join(BASE_DIR, "val_leaf_index.csv")

# FAW maize thermal+RGB dataset (Figshare 10.6084/m9.figshare.28388018, CC BY 4.0).
# Real thermal imagery with a Healthy/FAW-infested health label — used to
# strengthen the thermal→health pathway that the tree data barely covers.
FAW_DIR = os.path.join(DATA_DIR, "FAW_Maize")
FAW_TRAIN_CSV = os.path.join(BASE_DIR, "train_faw_index.csv")
FAW_VAL_CSV = os.path.join(BASE_DIR, "val_faw_index.csv")

# Model checkpoints
BEST_MODEL_PATH = os.path.join(BASE_DIR, "treescape_best_model.pth")
PRETRAINED_LEAF_MODEL_PATH = os.path.join(BASE_DIR, "leaf_health_pretrainer_best_model.pth")

# Hyperparameters
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 20
SEED = 42
NUM_WORKERS = 4

# Labels below this value are treated as "unknown" and excluded from the loss.
# Used for species/health annotations we don't have (e.g. Trunk frames with no
# health assessment, leaf photos whose species ids don't map to tree species).
IGNORE_LABEL = -1

# Health index (see HEALTH_NAMES: 0 Healthy, 1 Stressed, 2 Diseased) assigned to
# FAW-infested maize. Pest infestation is biotic damage, mapped to Diseased — it
# also happens to be the tree data's most under-represented health class.
FAW_HEALTH_IDX = 2

# Model architecture
NUM_SPECIES = 4
NUM_HEALTH = 3
RGB_SIZE = (224, 224)
THERMAL_SIZE = (112, 112)
SR_SCALE_FACTOR = 2

# Device selection
import torch
if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
elif torch.backends.mps.is_available():
    DEVICE = torch.device('mps')
else:
    DEVICE = torch.device('cpu')

