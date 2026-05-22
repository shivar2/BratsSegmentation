import torch
from torch.optim import Adam, lr_scheduler

from monai.networks.nets import SegResNet
from monai.losses import DiceCELoss

def build_model(init_filters=32, dp_prob=0.2):

    # create model 3d
    model = SegResNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=3,
        init_filters=init_filters,
        blocks_down=[1, 2, 2, 4],
        blocks_up=[1, 1, 1],
        dropout_prob=dp_prob,
    )

    return model

def build_optimizer(model,
                    learning_rate=1e-4,
                    weight_decay=1e-5,
                    n_epochs=50):
    # create optimizer
    optimizer = Adam(model.parameters(), learning_rate, weight_decay=weight_decay)

    # create learning rate scheduler
    lr_schedule= lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    return optimizer, lr_schedule


def build_criterion(dice_loss_smoothen_numerator = 0,
                dice_loss_smoothen_denominator = 1e-5,
                dice_loss_squared_prediction = True,
                dice_loss_target_onehot = False,
                dice_loss_apply_sigmoid = True):
    
    return DiceCELoss(
        smooth_nr=dice_loss_smoothen_numerator,
        smooth_dr=dice_loss_smoothen_denominator,
        squared_pred=dice_loss_squared_prediction,
        to_onehot_y=dice_loss_target_onehot,
        sigmoid=dice_loss_apply_sigmoid,
        softmax=False,
        batch=True,
    )

def load_all_incheckpoint(checkpoint_path, model , optimizer, lr_scheduler):
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        # move optimizer state tensors to GPU
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)

        print(f"Model loaded, resuming from epoch {checkpoint['epoch'] + 1}")
    except:
        print("Checkpoints didn't Load Correctly, Please Check the Checkpoints Path!")

def load_model_incheckpoint(checkpoint_path, model):
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        model.load_state_dict(checkpoint['model_state_dict'])

        print(f"Model loaded!")
    except:
        print("Checkpoints didn't Load Correctly, Please Check the Checkpoints Path!")
