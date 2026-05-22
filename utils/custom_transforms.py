import torch
from monai import transforms

MODALITY_KEYS = ["flair", "t1", "t1ce", "t2"]

LABEL_KEY = "label"

ALL_KEYS = MODALITY_KEYS + [LABEL_KEY]

class ConvertToMultiChannelBasedOnBratsClassesd(transforms.MapTransform):
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            result = []
            # merge label 2 and label 3 to construct TC
            result.append(torch.logical_or(d[key] == 2, d[key] == 3))
            # merge labels 1, 2 and 3 to construct WT
            result.append(
                torch.logical_or(
                    torch.logical_or(d[key] == 2, d[key] == 3), d[key] == 1
                )
            )
            # label 2 is ET
            result.append(d[key] == 2)
            d[key] = torch.stack(result, dim=0).float()
        return d
    

def get_train_val_transforms(roi_size):
    return  [
        # load images and labels
        transforms.LoadImaged(keys=ALL_KEYS),

        # data shape: (Channels, W, H, NUmber of volumes)
        transforms.EnsureChannelFirstd(keys=ALL_KEYS), 
        transforms.EnsureTyped(keys=ALL_KEYS), 

        # for 3d data
        transforms.Orientationd(keys=ALL_KEYS, axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S"))), 

        # resample voxel spacing
        transforms.Spacingd(keys=MODALITY_KEYS, pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
        transforms.Spacingd(keys=[LABEL_KEY], pixdim=(1.0, 1.0, 1.0), mode="nearest"), 
        
        # normalize images
        transforms.NormalizeIntensityd(keys=MODALITY_KEYS, nonzero=True, channel_wise=True), 
        
        # image shape: (1, Channels, W, H, NUmber of volumes)
        transforms.ConcatItemsd(keys=MODALITY_KEYS, name="image", dim=0), 
        
        transforms.CropForegroundd(keys=["image", LABEL_KEY], source_key="image"),
        transforms.SpatialPadd(keys=["image", LABEL_KEY], spatial_size=roi_size),
        transforms.RandSpatialCropd(keys=["image", LABEL_KEY], roi_size=roi_size, random_size=False),

        # BraTS labels to multi-channel
        ConvertToMultiChannelBasedOnBratsClassesd(keys=LABEL_KEY), 

        # remove extra dim from label
        transforms.SqueezeDimd(keys=LABEL_KEY, dim=1), 
        ]

def get_test_transforms(roi_size):
    return  [

        # load images and labels
        transforms.LoadImaged(keys=MODALITY_KEYS),

        # data shape: (Channels, W, H, NUmber of volumes)
        transforms.EnsureChannelFirstd(keys=MODALITY_KEYS), 
        transforms.EnsureTyped(keys=MODALITY_KEYS), 

        # for 3d data
        transforms.Orientationd(keys=MODALITY_KEYS, axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S"))), 

        # resample voxel spacing
        transforms.Spacingd(keys=MODALITY_KEYS, pixdim=(1.0, 1.0, 1.0), mode="bilinear"),
        
        # normalize images
        transforms.NormalizeIntensityd(keys=MODALITY_KEYS, nonzero=True, channel_wise=True), 
        
        # image shape: (1, Channels, W, H, NUmber of volumes)
        transforms.ConcatItemsd(keys=MODALITY_KEYS, name="image", dim=0), 
        
        transforms.CropForegroundd(keys=["image"], source_key="image"),
        transforms.SpatialPadd(keys=["image"], spatial_size=roi_size),
        transforms.RandSpatialCropd(keys=["image"], roi_size=roi_size, random_size=False),
        ]


def get_augment_transforms():
    return [
        # Spatial augmentations
        transforms.RandFlipd(keys=["image", LABEL_KEY], spatial_axis=0, prob=0.5), 
        transforms.RandFlipd(keys=["image", LABEL_KEY], spatial_axis=1, prob=0.5), 
        transforms.RandFlipd(keys=["image", LABEL_KEY], spatial_axis=2, prob=0.5), 
        transforms.RandRotate90d(keys=["image", LABEL_KEY], prob=0.5, max_k=3), 

        # Intensity augmentations
        transforms.RandScaleIntensityd(keys="image", factors=0.1, prob=0.5), 
        transforms.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5), 
    ]

def post_transforms():
    return transforms.Compose([transforms.Activations(sigmoid=True), transforms.AsDiscrete(threshold=0.5)])
