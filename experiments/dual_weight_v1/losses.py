"""Unnormalized spatial losses retaining production coefficients."""
import math
import torch
import torch.nn.functional as F
from utils.loss_utils import create_window


def validate_weight(value):
    if not isinstance(value, torch.Tensor):
        raise ValueError("Weight must be a tensor")
    if value.ndim != 2 or min(value.shape) < 1:
        raise ValueError("Weight must be nonempty HxW")
    if value.dtype not in (torch.float32, torch.float64):
        raise ValueError("Weight must be float32 or float64")
    if not torch.isfinite(value).all().item():
        raise ValueError("Nonfinite weight")
    if ((value < 0) | (value > 1)).any().item():
        raise ValueError("Weight outside [0,1]")
    return value


def nearest_reference(value, size):
    """PyTorch nearest floor indexing, not nearest-exact."""
    validate_weight(value)
    if len(size) != 2 or any(type(v) is not int or v < 1 for v in size):
        raise ValueError("Invalid target grid")
    h, w = size
    rows = torch.div(
        torch.arange(h, device=value.device) * value.shape[0], h,
        rounding_mode="floor",
    )
    cols = torch.div(
        torch.arange(w, device=value.device) * value.shape[1], w,
        rounding_mode="floor",
    )
    return value.index_select(0, rows).index_select(1, cols)


def loss_weight(value, image):
    validate_weight(value)
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Expected CHW RGB")
    if tuple(value.shape) != tuple(image.shape[-2:]):
        raise ValueError("Saved map does not match actual loss grid")
    return value.to(device=image.device).unsqueeze(0)


def ssim_map(image, target, window_size=11, window_sigma=1.5):
    if image.shape != target.shape or image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Expected matching CHW RGB")
    if type(window_size) is not int or window_size < 1 or window_size % 2 == 0:
        raise ValueError("SSIM window must be positive and odd")
    if not math.isfinite(window_sigma) or window_sigma <= 0:
        raise ValueError("Invalid SSIM sigma")
    window = create_window(window_size, 3, window_sigma).to(image)

    def conv(value):
        return F.conv2d(value, window, padding=window_size // 2, groups=3)

    mu1, mu2 = conv(image), conv(target)
    m1, m2, m12 = mu1.square(), mu2.square(), mu1 * mu2
    v1 = conv(image * image) - m1
    v2 = conv(target * target) - m2
    cov = conv(image * target) - m12
    c1, c2 = 0.01**2, 0.03**2
    return ((2 * m12 + c1) * (2 * cov + c2)) / (
        (m1 + m2 + c1) * (v1 + v2 + c2)
    )


def components(image, target, weight, window_size=11, window_sigma=1.5):
    if image.shape != target.shape:
        raise ValueError("Image/target mismatch")
    weight = loss_weight(weight, image)
    return (
        (torch.abs(image - target) * weight).mean(),
        (ssim_map(image, target, window_size, window_sigma) * weight).mean(),
    )


def dual_loss(
    image, gt_sr, render_lr, gt_lr, sr_weight, lr_weight,
    gamma=0.4, lambda_dssim=0.2, window_size=11, window_sigma=1.5,
):
    for coefficient in (gamma, lambda_dssim):
        if not math.isfinite(coefficient) or not 0 <= coefficient <= 1:
            raise ValueError("Invalid coefficient")
    sr_l1, sr_ssim = components(
        image, gt_sr, sr_weight, window_size, window_sigma
    )
    lr_l1, lr_ssim = components(
        render_lr, gt_lr, lr_weight, window_size, window_sigma
    )
    l1 = gamma * sr_l1 + (1 - gamma) * lr_l1
    similarity = gamma * sr_ssim + (1 - gamma) * lr_ssim
    loss = (1 - lambda_dssim) * l1 + lambda_dssim * (1 - similarity)
    return loss, (sr_l1, lr_l1, sr_ssim, lr_ssim)

