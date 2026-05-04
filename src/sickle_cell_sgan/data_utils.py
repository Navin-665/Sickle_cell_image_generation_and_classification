"""
Data Utilities
===============
- prepare_low_data_split: Create stratified train/test split with low-data simulation
- SickleCellDataset:      PyTorch Dataset with optional augmentation
- get_transforms:         Standard image preprocessing (resize + normalize)
- get_dataloaders:        Build DataLoaders for GAN and classifier training
"""
import os
import shutil
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

from . import config  # needed for NUM_WORKERS, PIN_MEMORY, PERSISTENT_W

# Reproducibility
random.seed(42)


def prepare_low_data_split(data_root, output_dir, num_normal, num_sickle):
    r"""Create low-data regime using COMPLETE dataset (988 images total).

    Your actual dataset structure:
        G:\Sickle Cell Disease Dataset/
        ├── Negative/
        │   └── Clear/              ← 144 NORMAL images (USE ALL)
        ├── Positive/
        │   ├── labelled/           ← 422 SICKLE images (USE ALL — bbox overlays OK)
        │   └── Unlabelled/         ← 422 SICKLE images (USE ALL)

    Total: 988 images (144 Normal + 844 Sickle)

    Strategy:
        1. Load ALL images from all three source folders
        2. Create stratified train/test split (80/20)
        3. Subsample training to simulate low-data regime
    """
    os.makedirs(output_dir, exist_ok=True)

    # Source paths — YOUR EXACT FOLDER STRUCTURE
    neg_dir = os.path.join(data_root, 'Negative', 'Clear')
    pos_unlabelled_dir = os.path.join(data_root, 'Positive', 'Unlabelled')
    pos_labelled_dir = os.path.join(data_root, 'Positive', 'labelled')

    # Verify paths exist
    for p in [neg_dir, pos_unlabelled_dir, pos_labelled_dir]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Path not found: {p}\n"
                f"Please ensure dataset is at: {data_root}\n"
                f"Expected: Negative/Clear/, Positive/Unlabelled/, Positive/labelled/"
            )

    # Collect ALL images
    def collect_images(folder):
        return [f for f in os.listdir(folder) 
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

    neg_images = collect_images(neg_dir)
    pos_unlabelled_images = collect_images(pos_unlabelled_dir)
    pos_labelled_images = collect_images(pos_labelled_dir)

    print(f"[*] Dataset inventory:")
    print(f"    Negative/Clear:        {len(neg_images)} images")
    print(f"    Positive/Unlabelled:   {len(pos_unlabelled_images)} images")
    print(f"    Positive/labelled:     {len(pos_labelled_images)} images")
    print(f"    TOTAL:                 {len(neg_images) + len(pos_unlabelled_images) + len(pos_labelled_images)} images")

    # Combine all positive images (both labelled and unlabelled)
    all_pos_images = [(os.path.join(pos_unlabelled_dir, f), 'SICKLE_CELL') 
                      for f in pos_unlabelled_images]
    all_pos_images += [(os.path.join(pos_labelled_dir, f), 'SICKLE_CELL')
                       for f in pos_labelled_images]

    all_neg_images = [(os.path.join(neg_dir, f), 'NORMAL') for f in neg_images]

    # Stratified shuffle
    random.shuffle(all_pos_images)
    random.shuffle(all_neg_images)

    # Split: 80% train / 20% test (from full dataset)
    pos_split_idx = int(0.8 * len(all_pos_images))
    neg_split_idx = int(0.8 * len(all_neg_images))

    pos_train_pool = all_pos_images[:pos_split_idx]
    pos_test = all_pos_images[pos_split_idx:]
    neg_train_pool = all_neg_images[:neg_split_idx]
    neg_test = all_neg_images[neg_split_idx:]

    print(f"[*] Stratified split (80/20):")
    print(f"    Normal train pool:  {len(neg_train_pool)} | test: {len(neg_test)}")
    print(f"    Sickle train pool:  {len(pos_train_pool)} | test: {len(pos_test)}")

    # Create low-data regime: subsample training
    pos_train = pos_train_pool[:num_sickle]
    neg_train = neg_train_pool[:num_normal]

    print(f"[*] Low-data regime (deliberately subsampled):")
    print(f"    Normal train:  {len(neg_train)} (from {len(neg_train_pool)} available)")
    print(f"    Sickle train:  {len(pos_train)} (from {len(pos_train_pool)} available)")
    print(f"    Imbalance ratio: {len(neg_train)}:{len(pos_train)}")

    # Copy to output
    for split_name, data in [('train', neg_train + pos_train), ('test', neg_test + pos_test)]:
        dst_split = os.path.join(output_dir, split_name)
        os.makedirs(dst_split, exist_ok=True)

        for cls in ['NORMAL', 'SICKLE_CELL']:
            dst_cls = os.path.join(dst_split, cls)
            os.makedirs(dst_cls, exist_ok=True)

        for src_path, cls_name in data:
            dst_path = os.path.join(dst_split, cls_name, os.path.basename(src_path))
            shutil.copy(src_path, dst_path)

    print(f"[*] Low-data split created at: {output_dir}")
    print(f"    Train: {len(neg_train) + len(pos_train)} | Test: {len(neg_test) + len(pos_test)}")


class SickleCellDataset(Dataset):
    """Dataset with optional augmentation for training."""
    def __init__(self, root, transform=None, augment=False):
        self.root = root
        self.transform = transform
        self.augment = augment
        self.samples = []
        self.class_to_idx = {'NORMAL': 0, 'SICKLE_CELL': 1}

        for cls_name in ['NORMAL', 'SICKLE_CELL']:
            cls_dir = os.path.join(root, cls_name)
            if not os.path.exists(cls_dir):
                continue
            for img_name in os.listdir(cls_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                    self.samples.append((os.path.join(cls_dir, img_name), self.class_to_idx[cls_name]))

        # Compute class weights for balanced sampling
        labels = [s[1] for s in self.samples]
        self.class_counts = [labels.count(0), labels.count(1)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')

        if self.augment:
            # Research-grade: light augmentation for microscopy
            img = transforms.RandomHorizontalFlip(p=0.5)(img)
            img = transforms.RandomRotation(degrees=15)(img)

        if self.transform:
            img = self.transform(img)
        return img, label


def get_transforms(img_size):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])


def get_dataloaders(data_dir, img_size, batch_size_gan, batch_size_clf):
    transform = get_transforms(img_size)

    train_ds = SickleCellDataset(os.path.join(data_dir, 'train'), transform, augment=True)
    test_ds  = SickleCellDataset(os.path.join(data_dir, 'test'),  transform, augment=False)

    # Common DataLoader kwargs — maximise GPU feed rate
    dl_kwargs = dict(
        num_workers      = config.NUM_WORKERS,
        pin_memory       = config.PIN_MEMORY,
        persistent_workers = config.PERSISTENT_W and config.NUM_WORKERS > 0,
        prefetch_factor  = 2 if config.NUM_WORKERS > 0 else None,
    )

    # Weighted sampler for GAN (handle imbalance in low-data regime)
    if train_ds.class_counts[1] > 0:
        weights = [1.0 / train_ds.class_counts[label] for _, label in train_ds.samples]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        train_loader_gan = DataLoader(train_ds, batch_size=batch_size_gan,
                                      sampler=sampler, **dl_kwargs)
    else:
        train_loader_gan = DataLoader(train_ds, batch_size=batch_size_gan,
                                      shuffle=True, **dl_kwargs)

    train_loader_clf = DataLoader(train_ds, batch_size=batch_size_clf,
                                  shuffle=True, **dl_kwargs)
    test_loader      = DataLoader(test_ds,  batch_size=batch_size_clf,
                                  shuffle=False, **dl_kwargs)

    return train_loader_gan, train_loader_clf, test_loader, train_ds, test_ds
