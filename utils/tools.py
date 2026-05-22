import os
import numpy as np
import yaml
import json
import torch

def set_seeds(seed=42):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)
    
def save_log(log, root, log_file="train_log.json"):
    cache_path = os.path.join(root, log_file)

    with open(cache_path, "w") as f:
        json.dump(log, f)

    print("The training log has been saved!")

def load_log(root, log_file="train_log.json"):
    cache_path = os.path.join(root, log_file)

    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)
    else:
        raise FileNotFoundError

def get_datadict_from_dir(dir):
    cases = sorted(os.listdir(dir))

    data_dict = []
    for case in cases:
        case_path = os.path.join(dir, case)

        if os.path.isdir(case_path):
            
            sample = {
                "flair": os.path.join(case_path, f"{case}_flair.nii"),
                "t1":    os.path.join(case_path, f"{case}_t1.nii"),
                "t1ce":  os.path.join(case_path, f"{case}_t1ce.nii"),
                "t2":    os.path.join(case_path, f"{case}_t2.nii"),
            }

            label_path = os.path.join(case_path, f"{case}_seg.nii")
            if os.path.exists(label_path):
                sample["label"] = label_path

            data_dict.append(sample)

    return data_dict

def get_datadict_from_case_dir(case_dir):

    case_name = os.path.basename(case_dir)

    if os.path.isdir(case_dir):
        files = {
            "flair": os.path.join(case_dir, f"{case_name}_flair.nii"),
            "t1":    os.path.join(case_dir, f"{case_name}_t1.nii"),
            "t1ce":  os.path.join(case_dir, f"{case_name}_t1ce.nii"),
            "t2":    os.path.join(case_dir, f"{case_name}_t2.nii"),
        }

        label_path = os.path.join(case_dir, f"{case_name}_seg.nii")
        if os.path.exists(label_path):
            files["label"] = label_path

    return files

def cal_percentiles(tensor):
    x = tensor.numpy()
    flat = x.reshape(-1)

    p1 = np.percentile(flat,0.25)  
    p99 = np.percentile(flat, 99.75)

    return p1, p99

def check_has_labels(datadict):
    return True if "label" in datadict else False