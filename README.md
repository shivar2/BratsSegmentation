# BraTS 2020 Brain Tumor Segmentation

A 3D medical image segmentation project for automatic brain tumor sub-region segmentation on the BraTS2020 dataset using MONAI and PyTorch.

This project focuses on building a clean and modular deep learning pipeline for volumetric MRI segmentation, including preprocessing, augmentation, training, validation, and inference workflows.

## 📌 Features

- 3D brain tumor segmentation
- MONAI-based medical imaging pipeline
- Multi-modal MRI support (FLAIR, T1, T1CE, T2)
- Multi-channel BraTS label conversion
- Patch-based training pipeline
- Data augmentation for robust training
- Mixed precision training (AMP)
- Sliding window inference
- Dice-based evaluation metrics
- Config-driven experimentation
- Modular and extensible codebase

## ⚙️ Model Architecture

- **Model**: SegResNet (MONAI)
- **Loss function**:  DiceCELoss
- **Evaluation metric**: Dice Score , Loss
- **Inference**: Sliding Window Inference

## 🩻 Dataset

- **Dataset**: BraTS 2020 Dataset  
- **MRI modalities:**: 
    - FLAIR
    - T1
    - T1CE
    - T2  
- **Segmentation targets**: 
    - TC (Tumor Core)
    - WT (Whole Tumor)
    - ET (Enhancing Tumor)

## 🩻 Preprocessing Pipeline

The preprocessing workflow includes:
- Orientation normalization (RAS)
- Voxel spacing normalization
- Intensity normalization
- Foreground cropping
- Patch-based random spatial cropping
- Multi-channel label conversion

Unlike naive full-volume resizing approaches, this project uses crop-based preprocessing to preserve anatomical structures and improve segmentation quality.

## 🩻 Data Augmentation
Training augmentations include:
- Random flipping
- Random rotation
- Intensity scaling
- Intensity shifting


## 📁 Project Structure
```markdown
project/
├── configs/
├── data/
├── datasets/
├── engine/
├── factory/
├── utils/
├── src/
│   ├── run.py
│   ├── test.py
│   └── infer.py
├── notebooks/
│   └── demo.ipynb
├── checkpoints/
├── logs/
├── results/
├── requirements.txt
└── README.md
├── setup.py/
```

## 🔧 Installation

### Prerequisites
- Python 3.8+
- CUDA 11.6+ 

### Setup

```bash
# Clone the repository
git clone https://github.com/shivar2/bratssegmentation.git
cd brats-segmentation

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

pip install -e .
```

## 📉 Training

```bash
python src/run.py --config configs/train.yaml
```

## 📊 Inference
to test one patient's MRI, run:
```bash
python src/infer.py --config configs/test_image.yaml
```
or check demo.ipynb in notebooks.

before run infer.py set your image path in configs/test_image.yaml

## 📊 Test 
to test whole test-set of BraTS, run:
```bash
python src/test.py --config configs/test.yaml
```

## 📊 Visualization

The `utils/visualize.py` module provides tools for data inspection, training monitoring, and result visualization.


| Function | Purpose |
|:---|:---|
| `show_all_modalities()` | Display FLAIR, T1, T1CE, T2 modalities |
| `show_all_label_channels()` | Show TC, WT, ET tumor regions |
| `plot_loss_log()` | Plot training/validation loss curves |
| `plot_all_dices()` | Track Dice scores across epochs |
| `visualize_segmentation()` | Compare predictions vs ground truth |


### Example Output

![Segmentation Result](results/segmentation_example.png)

*Figure: Visualization of tumor segmentation (Blue: Prediction, Red: Ground Truth)*

### Example plot

![Dice scores](results/diceplot-10epochs-without-augment.png)

*Plot: Dice scores across epochs*


## 🖥️ Technologies

- Python
- PyTorch
- MONAI
- NumPy


## 💡 Optimization Tips

- **Mixed Precision Training**: Use `use_amp: true` for 1.5-2x speedup on RTX GPUs
- **Batch Size**: For 24GB VRAM, use `batch_size: 2-4`
- **Number of Workers**: Set `num_workers: 4-8`, if you have problem on Windows , set `num_workers: 0`
- **Persistent Cache**: Enable caching for faster data loading

## ⚠️ Troubleshooting
This code works on Windows and GPU 4090 with 24GB VRAM.
### CUDA Out of Memory
- Reduce `batch_size` to 1
- Reduce `roi_size` to (96, 96, 96)
- Enable gradient checkpointing

## 📚 References

- [BraTS 2020 Challenge](https://www.med.upenn.edu/brats2020/)
- [MONAI: Medical Open Network for AI](https://monai.io/)
- [SegResNet Paper](https://arxiv.org/abs/2104.14845)
- [nnU-Net for BraTS](https://github.com/MIC-DKFZ/nnUNet)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.