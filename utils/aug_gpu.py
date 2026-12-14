# The augmentation strategies are adapted from the GitHub implementation of
# "AFLNet: Auxiliary Feature Learning-Guided Cross-Channel Automatic Modulation Classification".
# Repository: https://github.com/HantongXING/AFLNet
# The operations have been rewritten in PyTorch for GPU acceleration.

import torch
import math

def aug_mask(data, mask_ratio=0.375, mask_len=4):
    if torch.rand((), device=data.device) > 0.5:
        return data

    B, C, T = data.shape  # (B,2,T)
    total = int(round(T * float(mask_ratio)))
    total = max(0, min(total, T))

    L = int(mask_len)
    L = max(1, min(L, T))

    if total == 0:
        return data

    n_spans = int(math.ceil(total / L))  # same as your np.ceil(total/L)

    mask = torch.ones((B, 2, T), device=data.device, dtype=data.dtype)

    starts = torch.randint(0, T - L + 1, (B, n_spans), device=data.device)
    offsets = torch.arange(L, device=data.device)  # (L,)
    pos = (starts.unsqueeze(-1) + offsets).reshape(B, -1)  # (B, n_spans*L)

    b_idx = torch.arange(B, device=data.device).unsqueeze(1).expand_as(pos)  # (B, K)

    mask[b_idx, 0, pos] = 0
    mask[b_idx, 1, pos] = 0

    return data * mask

def aug_reverse(data):
    if torch.rand((), device=data.device) > 0.5:
        return -data
    return data

def aug_resize(data):
    if torch.rand((), device=data.device) > 0.5:
        s = torch.randint(8, 13, (1,), device=data.device).item()  # 8..12
        scale = s * 0.1
        return data * scale
    return data

def aug_shift(data):
    if torch.rand((), device=data.device) > 0.5:
        T = data.shape[-1]
        if T <= 2:
            return data
        s = torch.randint(1, T - 1, (1,), device=data.device).item()  # 1..T-2
        return torch.roll(data, shifts=-(s + 1), dims=-1)
    return data

_ROT_ANGLES = torch.tensor(
    [math.pi/8, math.pi/2, math.pi*5/6, math.pi*2/3, math.pi/6,
     math.pi*3/5, math.pi*5/8, math.pi*3/2, math.pi],
    dtype=torch.float32
)

def aug_rot(data):
    if torch.rand((), device=data.device) > 0.5:
        angles = _ROT_ANGLES.to(device=data.device, dtype=data.dtype)
        t = angles[torch.randint(0, angles.numel(), (1,), device=data.device)]
        c = torch.cos(t)
        s = torch.sin(t)

        I = data[:, 0, :]
        Q = data[:, 1, :]

        I2 = c * I + s * Q
        Q2 = (-s) * I + c * Q
        return torch.stack((I2, Q2), dim=1)
    return data
