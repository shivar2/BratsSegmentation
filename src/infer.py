import os
import argparse
from utils.tools import load_config, set_seeds

from factory.data_factory import build_image_loader
from factory.model_factory import build_model, load_model_incheckpoint
from engine.evaluator import Evaluator
from utils.visualize import visualize_segmentation
    
def infer(cfg_path):
    set_seeds()
    cfg = load_config(cfg_path)
    root = os.getcwd()
    
    loader = build_image_loader(root, cfg["data"]["data_dir"], tuple(cfg["data"]["roi_size"]))
    print("Sample is Ready to Test!")
    
    model = build_model()
    if cfg["model"]["checkpoint_path"]:
        load_model_incheckpoint(cfg["model"]["checkpoint_path"], model)

    evaluator = Evaluator(loader, model)
    preds, labels, results = evaluator.evaluate()

    # visualize results
    sample = loader.dataset[0]
    image = sample["image"]
    visualize_segmentation(
            image=image,
            label=labels[0] if labels is not None else None,
            prediction=preds[0],
            slice_idx=40,
            modality_ch="FLAIR",
        )


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description='Train a model')
    parser.add_argument('--config', '-c', type=str, required=True, 
                        help='Path to config file')
    args = parser.parse_args()
    
    infer(args.config)
