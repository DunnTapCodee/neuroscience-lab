"""MedNeXt-M K3 control arm: no random image/label augmentation.

Install via scripts.train_ablation (dedicated nnU-Net v2.6.0 environment).
Preserve patch sampling, labels, loss, deep supervision and framework training.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.nnunet_masking import MaskImageTransform
from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTansform
from batchgeneratorsv2.transforms.utils.seg_to_regions import ConvertSegmentationToRegionsTransform
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer_MedNext_Study import nnUNetTrainer_MedNext_Study


class nnUNetTrainer_MedNext_NoAug(nnUNetTrainer_MedNext_Study):
    EPOCHS = 50
    TRAIN_ITERATIONS = 250
    VAL_ITERATIONS = 50
    PAPER_SCHEDULE = False
    AUGMENTATION_NAME = "NoAug"

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        if self.is_cascaded or configuration != "3d_fullres" or self.label_manager.has_regions:
            raise ValueError("Ablation requires 3d_fullres, non-cascaded, integer voxel labels.")
        if len(self.configuration_manager.patch_size) != 3:
            raise ValueError("Ablation requires 3D patches.")
        self.num_iterations_per_epoch = self.TRAIN_ITERATIONS
        self.num_val_iterations_per_epoch = self.VAL_ITERATIONS
        self.save_every = 5

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        # Important: the stock loader inflates initial_patch_size for rotation/scale.
        # Here neither arm receives an inflated patch; both use the exact same
        # planned patch. OurAug affine operates within this patch (no halo).
        patch = np.asarray(self.configuration_manager.patch_size, dtype=int)
        self.inference_allowed_mirroring_axes = None
        self.print_to_log_file(f"{self.AUGMENTATION_NAME}: initial patch = target patch {patch.tolist()}, TTA off")
        return (0.0, 0.0), False, patch.copy(), None

    @classmethod
    def _augmentation_transforms(cls):
        return []

    @classmethod
    def get_training_transforms(cls, patch_size, rotation_for_DA,
                                deep_supervision_scales, mirror_axes,
                                do_dummy_2d_data_aug, use_mask_for_norm=None,
                                is_cascaded=False, foreground_labels=None,
                                regions=None, ignore_label=None):
        if is_cascaded:
            raise ValueError("Cascade is not supported by our ablation")
        transforms = list(cls._augmentation_transforms())
        # These are deterministic nnU-Net housekeeping, NOT data augmentation.
        if use_mask_for_norm is not None and any(use_mask_for_norm):
            transforms.append(MaskImageTransform(
                apply_to_channels=[i for i, v in enumerate(use_mask_for_norm) if v],
                channel_idx_in_seg=0, set_outside_to=0))
        transforms.append(RemoveLabelTansform(-1, 0))
        if regions is not None:
            transforms.append(ConvertSegmentationToRegionsTransform(
                regions=list(regions) + ([ignore_label] if ignore_label is not None else []),
                channel_in_seg=0))
        if deep_supervision_scales is not None:
            transforms.append(DownsampleSegForDSTransform(ds_scales=deep_supervision_scales))
        return ComposeTransforms(transforms)

    def do_split(self):
        train_ids, val_ids = super().do_split()
        # The launcher verifies the whole split file. Refuse accidental "all"
        # or fallback split with a different size even if run outside launcher.
        if self.fold == "all" or len(train_ids) != 48 or len(val_ids) != 12:
            raise RuntimeError("Expected a fixed 48/12 split on 60 patients")
        if len(set(train_ids)) != 48 or len(set(val_ids)) != 12 or set(train_ids) & set(val_ids):
            raise RuntimeError("Split contains duplicate or overlapping patients")
        return train_ids, val_ids

    def initialize(self):
        # nnUNet initializes fresh network, loss, optimizer. Record hash of the
        # initial state before training or loading a resume checkpoint.
        super().initialize()
        digest = hashlib.sha256()
        network = self.network.module if self.is_ddp else self.network
        for name, value in network.state_dict().items():
            digest.update(name.encode("utf-8"))
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        record = {
            "trainer": self.__class__.__name__,
            "augmentation": self.AUGMENTATION_NAME,
            "fold": int(self.fold),
            "initial_weights_sha256": digest.hexdigest(),
            "patch_size": list(map(int, self.configuration_manager.patch_size)),
            "batch_size": int(self.batch_size),
            "epochs": int(self.num_epochs),
            "iterations_per_epoch": int(self.num_iterations_per_epoch),
            "initial_lr": float(self.initial_lr),
        }
        if self.local_rank == 0:
            path = Path(self.output_folder) / "initialization.json"
            # Do not erase a previous run's initial hash when resuming.
            if path.exists():
                prior = json.loads(path.read_text(encoding="utf-8"))
                if prior != record:
                    raise RuntimeError(f"Initialization/config differs from previous run: {path}")
            else:
                path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        # Fail before starting the second training if initial weights differ.
        own = self.__class__.__name__
        peer = own.replace("NoAug", "OurAug") if "NoAug" in own else own.replace("OurAug", "NoAug")
        here = Path(self.output_folder)
        other = here.parent.parent / here.parent.name.replace(own, peer, 1) / here.name / "initialization.json"
        if other.is_file():
            peer_record = json.loads(other.read_text(encoding="utf-8"))
            if peer_record["initial_weights_sha256"] != digest.hexdigest():
                raise RuntimeError("Initial weights differ between paired arms. Stop before training.")
        self.print_to_log_file("Initial state hash:", digest.hexdigest())


class nnUNetTrainer_MedNext_NoAugPilot(nnUNetTrainer_MedNext_NoAug):
    EPOCHS = 1
    TRAIN_ITERATIONS = 2
    VAL_ITERATIONS = 1


class nnUNetTrainer_MedNext_NoAugQuick(nnUNetTrainer_MedNext_NoAug):
    EPOCHS = 5
    TRAIN_ITERATIONS = 100
    VAL_ITERATIONS = 20
