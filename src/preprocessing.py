"""Data preprocessing for the face mask dataset.

Extracted from Notebook 02 (inventory, duplicate detection, stratified split, normalization
statistics, transforms, DataLoader settings). The ``FaceMaskDataset`` class and ``load_split``
come from the "approved" versions used identically in Notebooks 03, 04 and 05.

All locations are configurable: set the environment variables below, or pass the command-line
options of ``main()``. Nothing here depends on Google Drive or Colab.

    FACEMASK_DATASET_ROOT   folder holding with_mask/, without_mask/, mask_weared_incorrect/
    FACEMASK_SPLITS_DIR     folder holding train.csv, validation.csv, test.csv
    FACEMASK_MODEL_DIR      folder holding best_model.pth (default: <project root>/model_weights)
"""

import argparse
import hashlib
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = os.environ.get("FACEMASK_DATASET_ROOT", str(PROJECT_ROOT / "dataset"))
SPLITS_DIR = os.environ.get("FACEMASK_SPLITS_DIR", str(PROJECT_ROOT / "splits"))
MODEL_DIR = os.environ.get("FACEMASK_MODEL_DIR", str(PROJECT_ROOT / "model_weights"))
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")

SEED = 42
BATCH_SIZE = 32
NUM_WORKERS = 2
IMAGE_SIZE = (128, 128)
EXPECTED_PER_CLASS = 2994          # PNG files per class folder (Notebook 02)

CLASS_TO_IDX = {"with_mask": 0, "without_mask": 1, "mask_weared_incorrect": 2}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}
NUM_CLASSES = len(CLASS_TO_IDX)

# Training-set RGB statistics computed in Notebook 02 (hard-coded as in Notebooks 03, 04, 05)
NORM_MEAN = [0.485696, 0.411746, 0.378135]
NORM_STD = [0.271880, 0.246902, 0.245319]

SPLIT_NAMES = ["train", "validation", "test"]
COLUMNS = ["image_path", "class_name", "label"]

# Approved split sizes (guards against accidental changes to the CSV files; Notebooks 03/04)
EXPECTED_SPLIT_SIZES = {"train": 7177, "validation": 902, "test": 903}


def split_paths(splits_dir):
    return {name: os.path.join(splits_dir, f"{name}.csv") for name in SPLIT_NAMES}


def set_seed(seed=SEED, deterministic=False):
    """Seeds Python, NumPy and PyTorch.

    ``deterministic=False`` is the Notebook 02 version. ``deterministic=True`` is the Notebook
    03/04 version used for training (also requests deterministic GPU behaviour).
    """
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # needed for deterministic CUDA ops
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


# --------------------------------------------------------------------------------------
# Inventory, duplicates and splits (Notebook 02)
# --------------------------------------------------------------------------------------
def class_dirs_for(dataset_root):
    return {name: os.path.join(dataset_root, name) for name in CLASS_TO_IDX}


def build_inventory(class_dirs):
    """One row per PNG file in every class folder. Non-PNG files are ignored and returned."""
    rows, ignored = [], []
    for class_name, class_dir in class_dirs.items():
        for folder, _, files in os.walk(class_dir):
            for file_name in files:
                path = os.path.join(folder, file_name)
                if file_name.lower().endswith(".png"):
                    rows.append((path, class_name, CLASS_TO_IDX[class_name]))
                else:
                    ignored.append(path)
    df = pd.DataFrame(rows, columns=["image_path", "class_name", "label"])
    return df.sort_values("image_path").reset_index(drop=True), ignored


def pixel_hash(path):
    with Image.open(path) as img:
        return hashlib.md5(img.convert("RGB").tobytes()).hexdigest()


def add_duplicate_groups(data_df):
    """Adds a ``group`` column (MD5 of the RGB pixels). Identical images share a group.

    Raises ValueError if identical images carry different class labels.
    """
    with ThreadPoolExecutor(max_workers=8) as pool:
        image_hashes = list(pool.map(pixel_hash, data_df["image_path"]))

    hashed_df = data_df.assign(group=image_hashes)
    group_sizes = hashed_df["group"].value_counts()
    print("Unique images:", len(group_sizes))
    print("Redundant duplicate files:", len(hashed_df) - len(group_sizes))

    labels_per_group = hashed_df.groupby("group")["label"].nunique()
    conflict_hashes = labels_per_group[labels_per_group > 1].index
    conflicts = hashed_df[hashed_df["group"].isin(conflict_hashes)]

    if not conflicts.empty:
        print("Identical images with different class labels:")
        for row in conflicts.sort_values(["group", "class_name", "image_path"]).itertuples():
            print(f"{row.group} | {row.class_name} | {row.image_path}")
        raise ValueError(
            f"{len(conflict_hashes)} image hash(es) have conflicting class labels "
            f"({len(conflicts)} files). Resolve the labeling problem before splitting."
        )
    print("No conflicting labels.")
    return hashed_df


def make_splits(df):
    """Stratified 80 / 10 / 10 split, done on duplicate groups so identical images never leak."""
    groups = df.groupby("group", as_index=False)["label"].first()

    # 80% Training, 20% temporary (Validation + Test)
    train_g, temp_g = train_test_split(
        groups,
        test_size=0.20,
        stratify=groups["label"],
        random_state=SEED
    )

    # Split the remaining 20% equally: 10% Validation, 10% Test
    val_g, test_g = train_test_split(
        temp_g,
        test_size=0.50,
        stratify=temp_g["label"],
        random_state=SEED
    )

    parts = dict(zip(SPLIT_NAMES, [train_g, val_g, test_g]))

    return {
        name: df[df["group"].isin(g["group"])][COLUMNS].reset_index(drop=True)
        for name, g in parts.items()
    }


def remap_image_paths(df, dataset_root):
    """Points ``image_path`` at ``dataset_root/<class_name>/<file name>``.

    The split CSVs created in Colab store absolute Google Drive paths. Rebuilding the path from
    the class name and file name lets the same CSVs work on any machine.
    """
    df = df.copy()
    file_names = df["image_path"].map(lambda p: str(p).replace("\\", "/").rsplit("/", 1)[-1])
    df["image_path"] = [os.path.join(dataset_root, c, f) for c, f in zip(df["class_name"], file_names)]
    return df


def prepare_splits(dataset_root, splits_dir, regenerate=False, expected_per_class=EXPECTED_PER_CLASS):
    """Inventory, duplicate check, then create or load the split CSVs, then verify them.

    Existing split files are kept unless ``regenerate`` is True, so the test set stays fixed.
    Returns (splits dict, data_df).
    """
    dataset_root = os.path.abspath(dataset_root)
    class_dirs = class_dirs_for(dataset_root)
    for path in [dataset_root, *class_dirs.values()]:
        if not os.path.isdir(path):
            raise FileNotFoundError(
                f"Folder not found: {path}\n"
                "Set FACEMASK_DATASET_ROOT or pass --dataset-root to the folder holding the class folders."
            )

    data_df, ignored_files = build_inventory(class_dirs)
    counts = data_df["class_name"].value_counts().reindex(CLASS_TO_IDX, fill_value=0)
    print(counts)
    print("Total:", len(data_df))
    print("Ignored non-PNG files:", ignored_files)
    if expected_per_class is not None:
        assert (counts == expected_per_class).all(), "Image counts differ from the EDA results."

    data_df = add_duplicate_groups(data_df)

    paths = split_paths(splits_dir)
    existing = [os.path.isfile(p) for p in paths.values()]

    if all(existing) and not regenerate:
        splits = {s: remap_image_paths(pd.read_csv(p), dataset_root) for s, p in paths.items()}
        print("Loaded existing split files.")
    elif any(existing) and not regenerate:
        raise RuntimeError(
            "Only some split files exist. Inspect the folder, "
            "then pass --regenerate if appropriate."
        )
    else:
        splits = make_splits(data_df)
        os.makedirs(splits_dir, exist_ok=True)
        for name, df in splits.items():
            df.to_csv(paths[name], index=False)
        print("Saved new split files to", splits_dir)

    verify_splits(splits, data_df)
    return splits, data_df


def verify_splits(splits, data_df):
    """Notebook 02 split verification: columns, paths, labels, no overlap or leakage."""
    all_rows = pd.concat(splits.values(), ignore_index=True)

    for name, df in splits.items():
        assert list(df.columns) == COLUMNS, f"{name}: wrong columns"
        assert df["image_path"].map(os.path.isabs).all(), f"{name}: relative path found"
        assert (df["class_name"].map(CLASS_TO_IDX) == df["label"]).all(), f"{name}: label mismatch"

    assert not all_rows["image_path"].duplicated().any(), "A path appears more than once."
    assert set(all_rows["image_path"]) == set(data_df["image_path"]), \
        "Split files do not match the dataset."

    hash_of = dict(zip(data_df["image_path"], data_df["group"]))
    hashes = {s: set(df["image_path"].map(hash_of)) for s, df in splits.items()}
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        assert not (hashes[a] & hashes[b]), f"Leakage between {a} and {b}"

    table = pd.DataFrame({s: df["class_name"].value_counts() for s, df in splits.items()})
    table = table.reindex(CLASS_TO_IDX)
    table.loc["TOTAL"] = table.sum()
    print(table)
    print((table / len(data_df) * 100).loc[["TOTAL"]].round(2))
    print("No overlap between splits. Labels and paths are consistent.")


# --------------------------------------------------------------------------------------
# Loading existing splits (Notebooks 03 / 04 / 05)
# --------------------------------------------------------------------------------------
def load_split(name, csv_path, dataset_root=None):
    """Reads one split CSV and checks columns, labels, folders and size.

    If ``dataset_root`` is given, image paths are re-pointed at that folder (see ``remap_image_paths``).
    """
    df = pd.read_csv(csv_path)
    missing = set(COLUMNS) - set(df.columns)
    assert not missing, f"{name}: missing columns {missing}"
    assert not df[COLUMNS].isna().any().any(), f"{name}: missing values"
    assert set(df["class_name"]) <= set(CLASS_TO_IDX), f"{name}: unknown class name"
    assert (df["class_name"].map(CLASS_TO_IDX) == df["label"]).all(), \
        f"{name}: class_name and label disagree"
    folders = df["image_path"].map(lambda p: os.path.basename(os.path.dirname(str(p).replace("\\", "/"))))
    assert (folders == df["class_name"]).all(), f"{name}: class_name and image folder disagree"
    assert len(df) == EXPECTED_SPLIT_SIZES[name], \
        f"{name}: expected {EXPECTED_SPLIT_SIZES[name]} rows, found {len(df)}"
    if dataset_root is not None:
        df = remap_image_paths(df, os.path.abspath(dataset_root))
    return df


def verify_images_exist(splits, dataset_root):
    """Every image listed in the splits exists, and every class is present in every split."""
    existing = set()
    for class_name in CLASS_TO_IDX:
        class_dir = os.path.join(dataset_root, class_name)
        assert os.path.isdir(class_dir), f"Class folder not found: {class_dir}"
        existing.update(os.path.join(class_dir, f) for f in os.listdir(class_dir))

    for name, df in splits.items():
        missing = df.loc[~df["image_path"].isin(existing), "image_path"]
        assert missing.empty, f"{name}: {len(missing)} missing image(s), e.g. {missing.iloc[0]}"
        assert set(df["label"]) == set(IDX_TO_CLASS), f"{name}: a class is missing"


# --------------------------------------------------------------------------------------
# Normalization statistics (Notebook 02)
# --------------------------------------------------------------------------------------
def channel_totals(path):
    """Per-channel pixel sum and sum of squares for one original image."""
    with Image.open(path) as img:
        pixels = np.asarray(img.convert("RGB"), dtype=np.int64).reshape(-1, 3)
    return pixels.sum(axis=0), np.square(pixels).sum(axis=0), len(pixels)


def compute_mean_std(paths):
    """Exact RGB mean and std (scaled to [0, 1]) over the given image paths."""
    total = np.zeros(3, dtype=np.int64)
    total_sq = np.zeros(3, dtype=np.int64)
    n_pixels = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for image_sum, image_sq, n in pool.map(channel_totals, paths):
            total += image_sum
            total_sq += image_sq
            n_pixels += n

    mean, std = [], []
    for s, sq in zip(total.tolist(), total_sq.tolist()):   # exact Python integers
        mean.append(s / n_pixels / 255)
        std.append((n_pixels * sq - s * s) ** 0.5 / n_pixels / 255)
    return mean, std


# --------------------------------------------------------------------------------------
# Transforms, dataset and loaders (Notebooks 02 / 03 / 04 / 05)
# --------------------------------------------------------------------------------------
def build_transforms(norm_mean=NORM_MEAN, norm_std=NORM_STD):
    """Returns (train_transform, eval_transform).

    Evaluation (validation and test): PIL -> tensor -> float32 in [0, 1] -> Normalize. No resizing.
    Training adds horizontal flip, rotation (+-10 degrees, corners filled with the mean colour)
    and brightness/contrast jitter of +-20%, before the shared steps.
    """
    fill = [round(m * 255) for m in norm_mean]    # rotation corners: training mean colour (0-255)

    to_normalized_tensor = [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),     # scales to [0, 1]
        v2.Normalize(mean=norm_mean, std=norm_std),
    ]

    train_transform = v2.Compose([
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomRotation(degrees=10, interpolation=InterpolationMode.BILINEAR, fill=fill),
        v2.ColorJitter(brightness=0.2, contrast=0.2),
        *to_normalized_tensor,
    ])

    eval_transform = v2.Compose(to_normalized_tensor)   # deterministic
    return train_transform, eval_transform


class FaceMaskDataset(Dataset):
    """Returns (transformed image tensor, integer class label) for each row of a split DataFrame."""

    def __init__(self, dataframe, transform):
        missing = {"image_path", "label"} - set(dataframe.columns)
        if missing:
            raise ValueError(f"DataFrame is missing columns: {missing}")
        self.paths = dataframe["image_path"].tolist()
        self.labels = dataframe["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        try:
            with Image.open(path) as img:
                image = img.convert("RGB")      # convert() decodes the pixels before the file closes
        except Exception as error:
            raise RuntimeError(f"Could not load image at index {index}: {path} ({error})") from error
        return self.transform(image), self.labels[index]


def make_loader(dataset, shuffle, batch_size=BATCH_SIZE):
    """DataLoader with a freshly seeded generator, so shuffling and augmentation follow the seed."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(SEED),
    )


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Create (or load) and verify the train/validation/test split files, "
                    "and recompute the training-set normalization statistics.")
    parser.add_argument("--dataset-root", default=DATASET_ROOT,
                        help="Folder containing with_mask/, without_mask/, mask_weared_incorrect/")
    parser.add_argument("--splits-dir", default=SPLITS_DIR, help="Folder for train/validation/test CSV files")
    parser.add_argument("--regenerate", action="store_true",
                        help="Replace existing split files. Leave off to keep the test set fixed.")
    args = parser.parse_args()

    set_seed()
    splits, _ = prepare_splits(args.dataset_root, args.splits_dir, regenerate=args.regenerate)

    mean, std = compute_mean_std(splits["train"]["image_path"])   # training images only
    print("Training RGB mean:", [round(v, 6) for v in mean])
    print("Training RGB std: ", [round(v, 6) for v in std])
    if [round(v, 6) for v in mean] != NORM_MEAN or [round(v, 6) for v in std] != NORM_STD:
        print("WARNING: these statistics differ from NORM_MEAN / NORM_STD, which the trained model "
              "expects. Do not change those constants unless you retrain the model.")
    else:
        print("Statistics match NORM_MEAN / NORM_STD.")


if __name__ == "__main__":
    main()
