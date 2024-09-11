from pathlib import Path
import os
import random
import torch
import numpy as np
import gin

def search_for_run(run_path, mode="last"):
    if run_path is None: return None
    if ".ckpt" in run_path: return run_path
    ckpts = map(str, Path(run_path).rglob("*.ckpt"))
    ckpts = filter(lambda e: mode in os.path.basename(str(e)), ckpts)
    ckpts = sorted(ckpts)
    if len(ckpts): 
        if len(ckpts) > 1 and 'last.ckpt' in ckpts:
            return ckpts[-2]    # last.ckpt is always at the end, so we take the second last
        else:
            return ckpts[-1]
    else: return None

def set_seed(seed: int):
    """Set seed"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

@gin.configurable
def build_warmed_exponential_lr_scheduler(
        optim: torch.optim.Optimizer, start_factor: float, peak_iteration: int,
        decay_factor: float=None, cycle_length: int=None, eta_min: float=None, eta_max: float=None) -> torch.optim.lr_scheduler._LRScheduler:
    linear = torch.optim.lr_scheduler.LinearLR(
        optim,
        start_factor=start_factor,
        end_factor=1.,
        total_iters=peak_iteration,
    )
    if decay_factor:
        exp = torch.optim.lr_scheduler.ExponentialLR(
            optim, 
            gamma=decay_factor,
        )
        return torch.optim.lr_scheduler.SequentialLR(optim, [linear, exp],
                                                    milestones=[peak_iteration])
    if cycle_length:
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim,
            T_max=cycle_length,
            eta_min = eta_min * eta_max
        )
        return torch.optim.lr_scheduler.SequentialLR(optim, [linear, cosine],
                                                    milestones=[peak_iteration])
    
def prob_mask_like(shape, prob, device):
    if prob == 1:
        return torch.ones(shape, device = device, dtype = torch.bool)
    elif prob == 0:
        return torch.zeros(shape, device = device, dtype = torch.bool)
    else:
        return torch.zeros(shape, device = device).float().uniform_(0, 1) < prob