# ------------------------------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------------------------------
# Modified from https://github.com/chengdazhi/Deformable-Convolution-V2-PyTorch/tree/pytorch_1.0.0
# ------------------------------------------------------------------------------------------------

from __future__ import absolute_import
from __future__ import print_function
from __future__ import division

import os

import torch
import torch.nn.functional as F


def ms_deform_attn_core_pytorch(value, value_spatial_shapes, value_level_start_index, sampling_locations, attention_weights):
    """Pure PyTorch MSDA for ONNX export.

    Uses F.grid_sample so the graph lowers to ONNX GridSample (opset >= 16).
    Slice by level_start_index instead of split(...tolist()) for ONNX tracing.
    Set DINO_GRID_SAMPLE_NEAREST=1 to use nearest (sometimes friendlier on Ascend).

    Note: H/W are taken via .item() so reshape gets Python ints (needed for stable
    ONNX export). This bakes spatial sizes as constants — OK for fixed-size deploy.
    """
    N_, S_, M_, D_ = value.shape
    _, Lq_, M_, L_, P_, _ = sampling_locations.shape
    n_levels = int(value_spatial_shapes.size(0))
    sampling_grids = 2 * sampling_locations - 1
    grid_sample_mode = "nearest" if os.environ.get("DINO_GRID_SAMPLE_NEAREST", "0") == "1" else "bilinear"
    sampling_value_list = []
    for lid_ in range(n_levels):
        start = int(value_level_start_index[lid_].item())
        if lid_ + 1 < n_levels:
            end = int(value_level_start_index[lid_ + 1].item())
        else:
            end = S_
        value_l = value[:, start:end, :, :]
        H_ = int(value_spatial_shapes[lid_, 0].item())
        W_ = int(value_spatial_shapes[lid_, 1].item())
        # N_, H_*W_, M_, D_ -> N_*M_, D_, H_, W_
        value_l_ = value_l.flatten(2).transpose(1, 2).reshape(N_ * M_, D_, H_, W_)
        sampling_grid_l_ = sampling_grids[:, :, :, lid_, :, :].transpose(1, 2).flatten(0, 1)
        sampling_value_l_ = F.grid_sample(
            value_l_,
            sampling_grid_l_,
            mode=grid_sample_mode,
            padding_mode="zeros",
            align_corners=False,
        )
        sampling_value_list.append(sampling_value_l_)
    attention_weights = attention_weights.transpose(1, 2).reshape(N_ * M_, 1, Lq_, L_ * P_)
    output = (torch.stack(sampling_value_list, dim=-2).flatten(-2) * attention_weights).sum(-1).view(N_, M_ * D_, Lq_)
    return output.transpose(1, 2).contiguous()
