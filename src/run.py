import os
import argparse
import torch.multiprocessing as mp

from utils.tools import load_config, set_seeds, save_log
from utils.visualize import plot_loss_log, plot_all_dices

from factory.data_factory import build_dataloader
from factory.model_factory import build_model, build_optimizer, build_criterion, load_all_incheckpoint
from engine.trainer import Trainer
    
def train(cfg_path):
    set_seeds()
    cfg = load_config(cfg_path)
    root = os.getcwd()

    dataloader = build_dataloader(root,
                                  cfg["data"]["data_dir"],
                                  cfg["data"]["val_ratio"],
                                  cfg["data"]["batch_size"],
                                  cfg["data"]["val_batch_size"],
                                  cfg["data"]["num_workers"],
                                  tuple(cfg["data"]["roi_size"]),
                                  cfg["data"]["use_cache"],
                                  )
    
    print("Data Loader is Ready!")
    
    model = build_model(cfg["model"]["init_filters"], 
                        cfg["model"]["dropout_prob"])
    
    print("Model is Ready!")
    
    optimizer, lr_scheduler = build_optimizer(model,
                                cfg["optimizer"]["learning_rate"],
                                cfg["optimizer"].get("weight_decay", 0))
    
    criterion = build_criterion(cfg["criterion"]["smoothen_numerator"],
                                cfg["criterion"]["smoothen_denominator"],
                                cfg["criterion"]["squared_prediction"],
                                cfg["criterion"]["target_onehot"],
                                cfg["criterion"]["apply_sigmoid"],
                                )

    if cfg["training"]["checkpoint_path"]:
        load_all_incheckpoint(cfg["training"]["checkpoint_path"], model, optimizer, lr_scheduler)

    print("The Trainning is Started!")

    trainer = Trainer(dataloader, model,criterion, optimizer, lr_scheduler)

    log = trainer.train(num_epochs=cfg["training"]["n_epochs"])

    save_log(log, root, log_file=cfg["training"]["log_file"] )

    # plot_loss_log(log["train_loss"], log["val_loss"])
    # plot_all_dices(log)

if __name__ == "__main__":
    
    mp.set_start_method('spawn', force=True)
    parser = argparse.ArgumentParser(description='Train a model')
    parser.add_argument('--config', '-c', type=str, required=True, 
                        help='Path to config file')
    args = parser.parse_args()
    
    train(args.config)
