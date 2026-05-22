import os
from sklearn.model_selection import train_test_split
from monai import transforms
from monai.data import Dataset, DataLoader, PersistentDataset

from utils.tools import get_datadict_from_dir, get_datadict_from_case_dir, check_has_labels
from utils.custom_transforms import get_train_val_transforms, get_test_transforms, get_augment_transforms


def build_train_transformer(roi_size, augment=False):
    if augment:
        return transforms.Compose(get_train_val_transforms(roi_size)
                                  + get_augment_transforms()
                                  + [transforms.ToTensord(keys=["image", "label"])])
    
    return transforms.Compose(get_train_val_transforms(roi_size)
                               + [transforms.ToTensord(keys=["image", "label"])])

def build_val_transformer(roi_size):
    return transforms.Compose(get_train_val_transforms(roi_size)
                               + [transforms.ToTensord(keys=["image", "label"])])

def build_test_transformer(roi_size):
    return transforms.Compose(get_test_transforms(roi_size)
                              + [transforms.ToTensord(keys="image")])

def build_dataset(files, transform, use_cache=True):

    if use_cache:
        return PersistentDataset(files, transform=transform, cache_dir="./persistent_cache")

    return Dataset(files, transform=transform)

def build_dataloader(
    root,
    data_dir, 
    val_ratio=0.2, 
    batch_size=2, 
    val_batch_size=1, 
    n_workers=2, 
    roi_size=(128, 128, 128), 
    use_cache=True,
    ):
    
    data_path = os.path.join(root, data_dir)
    files = get_datadict_from_dir(data_path)

    train_files, val_files = train_test_split(files,test_size=val_ratio,shuffle=False)

    train_transforms = build_train_transformer(roi_size, augment=True)

    val_transforms = build_val_transformer(roi_size)

    train_ds = build_dataset(train_files, transform=train_transforms, use_cache=use_cache)

    val_ds = build_dataset(val_files, transform=val_transforms, use_cache=use_cache)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=n_workers, persistent_workers=True, pin_memory=True)

    val_loader = DataLoader(val_ds, batch_size=val_batch_size, shuffle=False, num_workers=n_workers, persistent_workers=True, pin_memory=True)

    data_loader = {
        "train": train_loader, 
        "val": val_loader, 
    }

    return data_loader


def build_test_loader(root, data_dir, batch_size=1, num_workers=2, roi_size=(128,128,128), use_cache=True):

    data_path = os.path.join(root, data_dir)
    files = get_datadict_from_dir(data_path)

    has_label = check_has_labels(files[0])
    if has_label:
        test_transforms = build_val_transformer(roi_size)
    else:
        test_transforms = build_test_transformer(roi_size)

    test_ds = build_dataset(files=files, transform=test_transforms, use_cache=use_cache)

    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, persistent_workers=True, )

    return test_loader

def build_image_loader(root, data_dir, roi_size):

    image_dir = os.path.join(root, data_dir)
    files = get_datadict_from_case_dir(image_dir)

    has_label = check_has_labels(files)

    if has_label:
        test_transforms = build_val_transformer(roi_size)
    else:
        test_transforms = build_test_transformer(roi_size)

    img_set = Dataset([files], transform=test_transforms)

    loader = DataLoader(img_set, batch_size=1, shuffle=False, num_workers=0)

    return loader