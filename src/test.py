import os
import argparse
import torch.multiprocessing as mp

from utils.tools import load_config, set_seeds
from factory.data_factory import build_test_loader
from factory.model_factory import build_model, load_model_incheckpoint
from engine.evaluator import Evaluator
    
def test(cfg_path):
    set_seeds()
    cfg = load_config(cfg_path)
    root = os.getcwd()
    dataloader = build_test_loader(root,
                                  cfg["data"]["data_dir"],
                                  cfg["data"]["batch_size"],
                                  cfg["data"]["num_workers"],
                                  tuple(cfg["data"]["roi_size"]),
                                  cfg["data"]["use_cache"],
                                  )
    
    print("Data Loader is Ready!")
    
    model = build_model()
    if cfg["model"]["checkpoint_path"]:
        load_model_incheckpoint(cfg["model"]["checkpoint_path"], model)

    evaluator = Evaluator(dataloader, model)

    preds, labels, results = evaluator.evaluate()
    print(f"pred {preds}, label {labels}, results {results}")
    # Logging
    if results is not None:
        print(f"Mean Dice  : {results['dice']:.4f}")
        print(f"TC Dice    : {results['dice_tc']:.4f}")
        print(f"WT Dice    : {results['dice_wt']:.4f}")
        print(f"ET Dice    : {results['dice_et']:.4f}")


if __name__ == "__main__":
    
    mp.set_start_method('spawn', force=True)
    parser = argparse.ArgumentParser(description='Train a model')
    parser.add_argument('--config', '-c', type=str, required=True, 
                        help='Path to config file')
    args = parser.parse_args()
    test(args.config)
