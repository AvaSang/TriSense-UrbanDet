"""Single-GPU staged training with exact accumulation and resumable states."""
from runtime import DATA, CONFIGS, RUNS, EVALUATION, DATASET, SPLITS, MOBILENET_WEIGHTS, SCHEME_WEIGHTS, QUICK_WEIGHTS
import argparse
import math
import random
import time
import os
import numpy as np
import torch
from runtime import ROOT, WEIGHTS, WEIGHTS_SHA, setup, sha256, write_json

def require_reservation():
    if os.environ.get('CODINO_SHARED_LOCK_HELD') != '1':
        raise RuntimeError('GPU entrypoints must run through launch.py, holding the real shared lock')

def apply_gpu_budget():
    budget = os.environ.get('CODINO_GPU_MEMORY_BUDGET_MIB')
    if budget:
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = int(budget) * 1024**2 / total
        if not 0 < fraction < 1:
            raise ValueError('invalid GPU memory budget')
        torch.cuda.set_per_process_memory_fraction(fraction, 0)
        print(f'CUDA caching allocator capped at {int(budget)/1024:.2f} GiB', flush=True)

def enable_mmcv_amp_guards(model):
    # Native autocast leaves master/frozen weights FP32. MMCV 1.x's force_fp32
    # decorators still require this flag for losses and proposal NMS to cast.
    # This is deliberately different from wrap_fp16_model, which recasts weights.
    for module in model.modules():
        if hasattr(module, 'fp16_enabled'):
            module.fp16_enabled = True
