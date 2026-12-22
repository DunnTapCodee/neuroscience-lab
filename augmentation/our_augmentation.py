"""Group's five online patch augmentations, adapted from brats-africa.ipynb cell 5.

The visualization notebook works in XYZ and [0,1]. nnU-Net 2.6.0 SimpleITKIO
with identity transpose supplies preprocessed ZYX patches in Z-score units.
We explicitly convert axes and temporarily map intensity to [0,1], then invert.
The raw MRI and original segmentation are never modified.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
import torch
import torch.nn.functional as F
import torchio as tio
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class OurAugConfig:
    # Independent per-patch activation probabilities, chosen for this study
    # (not probabilities measured or specified by the visualization notebook).
    p_flip_affine: float = 0.30
    p_scale_shift_gamma: float = 0.30
    p_bias_field: float = 0.20
    p_gaussian_noise: float = 0.15
    p_smooth_masked_elastic: float = 0.20
    # Parameters from the notebook single_transforms list.
    flip_probability: float = 0.50
    scales: tuple = (0.92, 1.08)
    degrees: float = 10.0
    translation_mm: float = 4.0  # == 4 voxels at 1 mm spacing
    scale_range: tuple = (0.88, 1.12)
    shift_range: tuple = (-0.06, 0.06)
    gamma_range: tuple = (0.75, 1.30)
    bias_coefficients: float = 0.55
    bias_order: int = 3
    noise_mean: float = 0.0
    noise_std: float = 0.04
    elastic_grid_size: int = 7
    elastic_max_displacement: float = 12.0
    elastic_smooth_sigma: float = 5.0
    elastic_alpha_final_sigma: float = 2.0
    elastic_z_factor: float = 0.30

    def __post_init__(self):
        for name in ("p_flip_affine", "p_scale_shift_gamma", "p_bias_field",
                     "p_gaussian_noise", "p_smooth_masked_elastic", "flip_probability"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0,1]")


DEFAULT_CONFIG = OurAugConfig()
MODALITIES = ("t1n", "t1c", "t2f", "t2w")  # EXACT nnU-Net channel order
AUGMENTATION_VERSION = "five_online_patch_v1"


def augmentation_config():
    return {"version": AUGMENTATION_VERSION, **asdict(DEFAULT_CONFIG)}


def _uniform(bounds):
    return float(torch.empty(1).uniform_(*bounds).item())


def _make_subject(images_xyz, seg_xyz, valid_xyz, brain_xyz):
    fields = {key: tio.ScalarImage(tensor=images_xyz[i:i+1].contiguous())
              for i, key in enumerate(MODALITIES)}
    fields["seg"] = tio.LabelMap(tensor=seg_xyz.float().contiguous())
    fields["valid"] = tio.LabelMap(tensor=valid_xyz.float().contiguous())
    fields["brain"] = tio.LabelMap(tensor=brain_xyz.float().contiguous())
    return tio.Subject(**fields)


def _subject_tensors(subject):
    images = torch.cat([subject[k].data.float() for k in MODALITIES], dim=0)
    seg = subject["seg"].data.round().to(torch.int16)
    valid = subject["valid"].data > 0.5
    brain = (subject["brain"].data > 0.5) & valid
    # All annotated foreground voxels must be included in brain support.
    brain = brain | ((seg > 0) & valid)
    return images, seg, valid, brain


def _to_unit_interval(images, brain):
    """Reversible per-modality mapping on valid tissue only. No clipping of original
    z-scores, no use of the lesion mask to calculate modality statistics."""
    unit = torch.zeros_like(images)
    bounds = []
    mask = brain[0]
    for i in range(images.shape[0]):
        values = images[i][mask]
        if values.numel() == 0:
            bounds.append((0.0, 1.0))
            continue
        lo, hi = float(values.min().item()), float(values.max().item())
        span = hi - lo
        if span < 1e-6:
            span = 1.0
        unit[i][mask] = (values - lo) / span
        bounds.append((lo, span))
    return unit, bounds


def _from_unit_interval(unit, brain, bounds):
    images = torch.zeros_like(unit)
    mask = brain[0]
    for i, (lo, span) in enumerate(bounds):
        # BiasField and noise may intentionally extend beyond [0,1].
        images[i][mask] = unit[i][mask] * span + lo
    return images


def _scale_shift_gamma(unit, brain, cfg):
    # Shared scale, shift and gamma across MRI modalities, as in the notebook.
    scale = _uniform(cfg.scale_range)
    shift = _uniform(cfg.shift_range)
    gamma = _uniform(cfg.gamma_range)
    out = unit.clone()
    mask = brain[0]
    for i in range(out.shape[0]):
        out[i][mask] = (out[i][mask].clamp(0, 1).pow(gamma) * scale + shift).clamp(0, 1)
    return out


def _smooth_label_masked_elastic(images, seg, valid, brain, cfg):
    """Same alpha construction, random control grid and Z-axis factor as the
    notebook. XYZ axis order, one field used for all modalities and label maps.
    Padding/brain masks are warped with the segmentation."""
    if not (seg > 0).any() or not brain.any():
        return images, seg, valid, brain
    X, Y, Z = seg.shape[-3:]
    wt = ((seg[0] > 0) & valid[0]).numpy().astype(np.float32)
    soft_wt = gaussian_filter(wt, sigma=cfg.elastic_smooth_sigma)
    if soft_wt.max() > 0:
        soft_wt = soft_wt / soft_wt.max()
    alpha = gaussian_filter(np.maximum(wt, soft_wt),
                            sigma=cfg.elastic_alpha_final_sigma)
    alpha *= brain[0].numpy().astype(np.float32)
    alpha_t = torch.from_numpy(alpha).float().clamp(0, 1)
    g = cfg.elastic_grid_size
    ctrl = (torch.rand(1, 3, g, g, g) * 2 - 1) * cfg.elastic_max_displacement
    u = F.interpolate(ctrl, size=(X, Y, Z), mode="trilinear", align_corners=True)[0]
    gx, gy, gz = torch.meshgrid(torch.linspace(-1, 1, X), torch.linspace(-1, 1, Y),
                               torch.linspace(-1, 1, Z), indexing="ij")
    # grid_sample order for [N,C,X,Y,Z] is Z,Y,X.
    grid = torch.stack([
        gz + u[2] * alpha_t * cfg.elastic_z_factor * (2 / max(Z - 1, 1)),
        gy + u[1] * alpha_t * (2 / max(Y - 1, 1)),
        gx + u[0] * alpha_t * (2 / max(X - 1, 1)),
    ], dim=-1).unsqueeze(0)
    warped = F.grid_sample(images[None].float(), grid, mode="bilinear",
                           padding_mode="border", align_corners=True)[0]
    maps = torch.cat([seg.float(), valid.float(), brain.float()], dim=0)
    maps = F.grid_sample(maps[None], grid, mode="nearest",
                         padding_mode="border", align_corners=True)[0]
    seg = maps[0:1].round().to(torch.int16)
    valid = maps[1:2] > 0.5
    brain = ((maps[2:3] > 0.5) | (seg > 0)) & valid
    # The old display method never explicitly tracked padding; in training we do.
    seg = torch.where(valid, seg, torch.full_like(seg, -1))
    warped = torch.where(brain.expand_as(warped), warped, torch.zeros_like(warped))
    return warped, seg, valid, brain


class OurAugPatchTransform:
    """Callable supported by batchgeneratorsv2 ComposeTransforms.

    Input is one CPU patch: image [4,Z,Y,X], segmentation [1,Z,Y,X].
    This transform runs BEFORE padding label -1 is replaced and BEFORE
    deep-supervision downsampling. It returns the original patch exactly if
    no augmentation is selected. Random patch sampling is common to both arms.
    """
    def __init__(self, config: OurAugConfig = DEFAULT_CONFIG):
        self.config = config

    def __call__(self, **data_dict):
        image = data_dict["image"]
        segmentation = data_dict["segmentation"]
        if image.ndim != 4 or image.shape[0] != 4 or segmentation.ndim != 4 or segmentation.shape[0] != 1:
            raise ValueError(f"Expected [4,Z,Y,X] image and [1,Z,Y,X] label, got {image.shape}, {segmentation.shape}")
        if image.shape[-3:] != segmentation.shape[-3:]:
            raise ValueError("Image and segmentation patch have different geometry")
        if image.device.type != "cpu" or segmentation.device.type != "cpu":
            raise ValueError("OurAug is an online CPU dataloader transform")
        cfg = self.config
        p = [cfg.p_flip_affine, cfg.p_scale_shift_gamma, cfg.p_bias_field,
             cfg.p_gaussian_noise, cfg.p_smooth_masked_elastic]
        enabled = [bool(torch.rand(()).item() < value) for value in p]
        if not any(enabled):
            return data_dict
        # zyx -> xyz (required by supplied notebook and TorchIO), independent of
        # tensor memory layout. Launcher validates the corresponding original plans.
        images = image.permute(0, 3, 2, 1).contiguous().float()
        seg = segmentation.permute(0, 3, 2, 1).contiguous().to(torch.int16)
        if not torch.isfinite(images).all():
            raise ValueError("Non-finite MRI patch")
        if not torch.isin(seg, torch.tensor([-1, 0, 1, 2, 3], dtype=seg.dtype)).all():
            raise ValueError("Expected integer BraTS labels {-1,0,1,2,3}")
        valid = seg >= 0
        brain = ((images != 0).any(dim=0, keepdim=True) | (seg > 0)) & valid
        if not brain.any():
            return data_dict
        if enabled[0]:
            # One spatial transform for all scalar images AND labels/masks.
            subject = _make_subject(images, torch.where(valid, seg, 0), valid, brain)
            subject = tio.RandomFlip(axes=(0,), flip_probability=cfg.flip_probability,
                                     p=1.0)(subject)
            subject = tio.RandomAffine(scales=cfg.scales, degrees=cfg.degrees,
                                       translation=cfg.translation_mm,
                                       default_pad_value=0,
                                       image_interpolation="linear",
                                       label_interpolation="nearest", p=1.0)(subject)
            images, seg, valid, brain = _subject_tensors(subject)
            images = torch.where(brain.expand_as(images), images, torch.zeros_like(images))
            seg = torch.where(valid, seg, torch.full_like(seg, -1))
        if any(enabled[1:4]) and brain.any():
            unit, bounds = _to_unit_interval(images, brain)
            if enabled[1]:
                unit = _scale_shift_gamma(unit, brain, cfg)
            if enabled[2] or enabled[3]:
                subj = _make_subject(unit, torch.where(valid, seg, 0), valid, brain)
                if enabled[2]:
                    subj = tio.RandomBiasField(coefficients=cfg.bias_coefficients,
                                               order=cfg.bias_order, p=1.0)(subj)
                if enabled[3]:
                    subj = tio.RandomNoise(mean=cfg.noise_mean, std=cfg.noise_std, p=1.0)(subj)
                unit = torch.cat([subj[k].data.float() for k in MODALITIES], dim=0)
            images = _from_unit_interval(unit, brain, bounds)
        if enabled[4]:
            images, seg, valid, brain = _smooth_label_masked_elastic(images, seg, valid, brain, cfg)
        # Convert back to the loader's ZYX order and original dtypes.
        out_image = images.permute(0, 3, 2, 1).contiguous().to(image.dtype)
        out_seg = seg.permute(0, 3, 2, 1).contiguous().to(segmentation.dtype)
        if out_image.shape != image.shape or out_seg.shape != segmentation.shape:
            raise RuntimeError("OurAug changed patch shape")
        if not torch.isfinite(out_image).all():
            raise RuntimeError("Augmentation produced a non-finite image")
        if not torch.isin(out_seg, torch.tensor([-1, 0, 1, 2, 3], dtype=out_seg.dtype)).all():
            raise RuntimeError("Augmentation produced invalid discrete labels")
        data_dict["image"], data_dict["segmentation"] = out_image, out_seg
        return data_dict
