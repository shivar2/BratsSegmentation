import copy
from pathlib import Path

import torch
from torch.amp import GradScaler, autocast

from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric

from utils.custom_transforms import post_transforms


class Trainer:

    def __init__(
        self,
        dataloader,
        model,
        criterion,
        optimizer,
        lr_scheduler=None,
        roi_size=(128, 128, 128),
        sw_batch_size=1,
        overlap=0.5,
        use_amp=True,
    ):

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model.to(self.device)

        self.dataloader = dataloader

        self.criterion = criterion

        self.optimizer = optimizer

        self.lr_scheduler = lr_scheduler

        self.roi_size = roi_size
        self.sw_batch_size = sw_batch_size
        self.overlap = overlap

        self.use_amp = use_amp

        self.scaler = GradScaler("cuda", enabled=use_amp)

        # Metrics
        self.dice_metric = DiceMetric(
            include_background=True,
            reduction="mean",
            get_not_nans=False,
        )

        self.dice_metric_batch = DiceMetric(
            include_background=True,
            reduction="mean_batch",
            get_not_nans=False,
        )

        # Logs
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "dice": [],
            "dice_tc": [],
            "dice_wt": [],
            "dice_et": [],
        }

    def inference(self, images):

        return sliding_window_inference(
            inputs=images,
            roi_size=self.roi_size,
            sw_batch_size=self.sw_batch_size,
            predictor=self.model,
            overlap=self.overlap,
            mode="gaussian",
        )
        
    def train_one_epoch(self):

        self.model.train()

        running_loss = 0.0

        loader = self.dataloader["train"]

        for batch_data in loader:

            images = batch_data["image"].to(self.device, non_blocking=True)
            labels = batch_data["label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(device_type="cuda",enabled=self.use_amp):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item()

        epoch_loss = running_loss / len(loader)

        self.history["train_loss"].append(epoch_loss)

        return epoch_loss
    

    def validate(self):

        self.model.eval()

        running_loss = 0.0

        self.dice_metric.reset()
        self.dice_metric_batch.reset()

        loader = self.dataloader["val"]
        post_trans = post_transforms()

        with torch.no_grad():

            for batch_data in loader:

                images = batch_data["image"].to(self.device, non_blocking=True)
                labels = batch_data["label"].to(self.device, non_blocking=True)

                with autocast(device_type="cuda", enabled=self.use_amp):
                    outputs = self.inference(images)
                    loss = self.criterion(outputs, labels)


                running_loss += loss.item()

                outputs = [post_trans(i) for i in decollate_batch(outputs)]

                labels_list = decollate_batch(labels)

                self.dice_metric(y_pred=outputs, y=labels_list)

                self.dice_metric_batch(y_pred=outputs, y=labels_list)

        epoch_loss = running_loss / len(loader)

        mean_dice = self.dice_metric.aggregate().item()

        metric_batch = self.dice_metric_batch.aggregate()

        tc = metric_batch[0].item()
        wt = metric_batch[1].item()
        et = metric_batch[2].item()

        self.history["val_loss"].append(epoch_loss)

        self.history["dice"].append(mean_dice)
        self.history["dice_tc"].append(tc)
        self.history["dice_wt"].append(wt)
        self.history["dice_et"].append(et)

        return {
            "val_loss": epoch_loss,
            "dice": mean_dice,
            "tc": tc,
            "wt": wt,
            "et": et,
        }

    def save_checkpoint(self, epoch):
        checkpoint_path = Path(f"checkpoints/model_epoch_{epoch}.pth")
        checkpoint_path.parent.mkdir(parents=True,exist_ok=True)

        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.lr_scheduler.state_dict(),
        }, checkpoint_path)

    def train(self, num_epochs):

        best_metric = -1.0

        best_model_wts = copy.deepcopy(self.model.state_dict())

        for epoch in range(num_epochs):
            print("\n" + "=" * 50)
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print("=" * 50)

            # Train
            train_loss = self.train_one_epoch()

            # Validation
            val_results = self.validate()
            val_loss = val_results["val_loss"]
            mean_dice = val_results["dice"]

            # Scheduler

            if self.lr_scheduler is not None:

                if isinstance( self.lr_scheduler,torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.lr_scheduler.step(val_loss)
                else:
                    self.lr_scheduler.step()

            # Save best model
            if mean_dice > best_metric:
                best_metric = mean_dice
                best_model_wts = copy.deepcopy(self.model.state_dict())
                self.save_checkpoint(epoch)
                print("Best model updated.")

            # Logging
            current_lr = self.optimizer.param_groups[0]["lr"]

            print(f"Train Loss : {train_loss:.4f}")
            print(f"Val Loss   : {val_loss:.4f}")

            print(f"Mean Dice  : {mean_dice:.4f}")
            print(f"TC Dice    : {val_results['tc']:.4f}")
            print(f"WT Dice    : {val_results['wt']:.4f}")
            print(f"ET Dice    : {val_results['et']:.4f}")

            print(f"LR         : {current_lr:.6f}")

        # load best weights
        self.model.load_state_dict(best_model_wts)

        print("\nTraining completed.")
        print(f"Best Dice: {best_metric:.4f}")

        return self.history