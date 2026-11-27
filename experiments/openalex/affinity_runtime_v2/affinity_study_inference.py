"""Unchanged normalized-half input convention, full-FP32 map inference."""
import numpy as np
import torch
from affinity_study_common import FROZEN
from train import normalized


def infer_rows(model, source, ids, check=lambda: None, batch_size=16384):
    was_training = model.training
    device = next(model.parameters()).device
    result = np.empty((len(ids), model.proj_out.out_features), dtype=np.float32)
    try:
        model.eval()
        with torch.inference_mode():
            for begin in range(0, len(ids), batch_size):
                check()
                end = min(begin+batch_size, len(ids))
                # Preserve sourceFP16 -> normalizeFP32 -> FP16 -> inferenceFP32.
                batch = normalized(source[ids[begin:end]]).astype(np.float32)
                result[begin:end] = model(torch.from_numpy(batch).to(device)).cpu().numpy()
    finally:
        model.train(was_training)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite attraction-study projection')
    return result
