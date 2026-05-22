import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

modality = {
        "FLAIR": 0,
        "T1": 1,
        "T1CE": 2,
        "T2": 3, 
    }
label_map = {
        'Tumor Core (TC)': 0,
        'Whole Tumor (WT)': 1,
        'Enhancing Tumor (ET)': 2
    }


def show_all_modalities(case_dict,slice_idx=30):
    plt.figure(figsize=(4,6))
    plt.title(f"SLICE {slice_idx}", pad=20.0)
    plt.axis("off")

    plt.subplot(3, 2, 1)
    slice = case_dict['flair'][0,:,:,slice_idx]
    plt.title("Flair")
    plt.imshow(slice, cmap='gray')

    plt.subplot(3, 2, 2)
    slice = case_dict['t1'][0,:,:,slice_idx]
    plt.title("T1")
    plt.imshow(slice, cmap='gray')

    plt.subplot(3, 2, 3)
    slice = case_dict['t1ce'][0,:,:,slice_idx]
    plt.title("T1_ce")
    plt.imshow(slice, cmap='gray')

    plt.subplot(3, 2, 4)
    slice = case_dict['t2'][0,:,:,slice_idx]
    plt.title("T2")
    plt.imshow(slice, cmap='gray')

    plt.subplot(3, 2, 5)
    slice = case_dict['image'][0,:,:,slice_idx]
    plt.title("image")
    plt.imshow(slice, cmap='gray')

    plt.tight_layout()
    plt.show()

def show_all_label_channels(case_label,slice_idx=30):
    plt.figure(figsize=(6,3))
    plt.title(f"SLICE {slice_idx}", pad=20.0)
    plt.axis("off")

    plt.subplot(1, 3, 1)
    channel = case_label[0,:,:,slice_idx]
    plt.title("Tumor Core")
    plt.imshow(channel)

    plt.subplot(1, 3, 2)
    channel = case_label[1,:,:,slice_idx]
    plt.title("Whole Tumor")
    plt.imshow(channel)

    plt.subplot(1, 3, 3)
    channel = case_label[2,:,:,slice_idx]
    plt.title("Enhancing Tumor")
    plt.imshow(channel)

    plt.tight_layout()
    plt.show()


def plot_loss_log(train_log, val_log):
    n_epochs = len(train_log)

    fig = plt.subplot()
    fig.plot(range(0, n_epochs), train_log, 'g-', label='Train Loss')
    fig.plot(range(0, n_epochs), val_log, 'r-', label='Val Loss')

    fig.set_ylabel('loss')
    fig.set_xlabel('epochs')

    fig.legend()
    plt.show()

def plot_all_dices(log):
    n_epochs = len(log["dice"])

    fig = plt.subplot()
    fig.plot(range(0, n_epochs), log["dice"], 'g-', label='Mean Dice')
    fig.plot(range(0, n_epochs), log["dice_tc"], 'r-', label='TC Dice')
    fig.plot(range(0, n_epochs), log["dice_wt"], 'b-', label='WT Dice')
    fig.plot(range(0, n_epochs), log["dice_et"], 'y-', label='ET Dice')

    fig.set_xlabel('epochs')

    fig.legend()
    plt.show()


def visualize_segmentation(image, label, prediction,slice_idx=80, modality_ch="FLAIR"):

    img_slice = image[modality[modality_ch], :, :, slice_idx].cpu().detach().numpy()

    fig, axes = plt.subplots(1, 4, figsize=(15, 5))
        
    axes[0].imshow(img_slice, cmap='gray')
    axes[0].set_title(f"Original MRI (Slice {slice_idx}) - {modality_ch}")
    axes[0].axis('off')
        
    for (label_idx, label_name) in enumerate(label_map):
        pred_slice = prediction[label_idx, :, :, slice_idx].cpu().detach().numpy()

        if label is not None:
            label_slice = label[label_idx, :, :, slice_idx].cpu().detach().numpy()

        i = label_idx + 1
        axes[i].imshow(img_slice, cmap='gray')
        axes[i].set_title(f"{label_name}")
        axes[i].axis('off')

        axes[i].imshow(pred_slice, alpha=0.4, cmap="PuBu")
        if label is not None:
            axes[i].imshow(label_slice, alpha=0.2, cmap="Reds")

    # legend patches
    legend_patches = [
        mpatches.Patch(color='blue', alpha=0.6, label='Prediction'),
        mpatches.Patch(color='red', alpha=0.4, label='Ground Truth'),
        mpatches.Patch(color='purple', alpha=0.6, label='Overlap')
    ]
    fig.legend(handles=legend_patches, loc='lower center', bbox_to_anchor=(0.5, -0.05),
               ncol=3, fontsize=10, frameon=True)

    plt.tight_layout()
    plt.show()
    