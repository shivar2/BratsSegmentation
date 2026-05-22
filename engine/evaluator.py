import torch
from torch.amp import GradScaler, autocast

from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric

from utils.custom_transforms import post_transforms
from utils.tools import check_has_labels

class Evaluator:

    def __init__(
        self,
        dataloader,
        model,
        roi_size=(128, 128, 128),
        sw_batch_size=1,
        overlap=0.5,
        use_amp=True,
    ):

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model.to(self.device)

        self.testloader = dataloader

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
            "test_loss": None,
            "dice": None,
            "dice_tc": None,
            "dice_wt": None,
            "dice_et": None,
        }

    def inference(self, images):

        return sliding_window_inference(
            inputs=images,
            roi_size=self.roi_size,
            sw_batch_size=self.sw_batch_size,
            predictor=self.model,
            overlap=self.overlap,
        )
    
    def evaluate_with_labels(self):
        self.model.eval()

        post_trans = post_transforms()

        with torch.no_grad():

            for batch_data in self.testloader:

                images = batch_data["image"].to(self.device, non_blocking=True)
                labels = batch_data["label"].to(self.device, non_blocking=True)

                with autocast(device_type="cuda", enabled=self.use_amp):
                    outputs = self.inference(images)

                outputs = [post_trans(i) for i in decollate_batch(outputs)]

                labels_list = decollate_batch(labels)

                self.dice_metric(y_pred=outputs, y=labels_list)

                self.dice_metric_batch(y_pred=outputs, y=labels_list)

        mean_dice = self.dice_metric.aggregate().item()

        metric_batch = self.dice_metric_batch.aggregate()

        tc = metric_batch[0].item()
        wt = metric_batch[1].item()
        et = metric_batch[2].item()

        self.history["dice"] = (mean_dice)
        self.history["dice_tc"] = tc
        self.history["dice_wt"] = wt
        self.history["dice_et"] = et

        return outputs, labels_list, self.history
    
    def evaluate_without_labels(self):
        self.model.eval()

        post_trans = post_transforms()

        with torch.no_grad():

            for batch_data in self.testloader:

                images = batch_data["image"].to(self.device, non_blocking=True)

                with autocast(device_type="cuda", enabled=self.use_amp):
                    outputs = self.inference(images)

                outputs = [post_trans(i) for i in decollate_batch(outputs)]

        return outputs, None, None
    
    def evaluate(self):
        sample = self.testloader.dataset[0]

        if check_has_labels(sample):
            return self.evaluate_with_labels()
        else:
            return self.evaluate_without_labels()