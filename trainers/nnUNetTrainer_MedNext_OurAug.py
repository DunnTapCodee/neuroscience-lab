"""Treatment arm. Identical MedNeXt training, with the group's five online
augmentation operations inserted before deterministic segment processing.
"""
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer_MedNext_NoAug import nnUNetTrainer_MedNext_NoAug


class nnUNetTrainer_MedNext_OurAug(nnUNetTrainer_MedNext_NoAug):
    AUGMENTATION_NAME = "OurAug"

    @classmethod
    def _augmentation_transforms(cls):
        # Lazy import: nnU-Net can discover this trainer without importing
        # TorchIO until OurAug actually runs.
        from augmentation.our_augmentation import OurAugPatchTransform
        return [OurAugPatchTransform()]


class nnUNetTrainer_MedNext_OurAugPilot(nnUNetTrainer_MedNext_OurAug):
    EPOCHS = 1
    TRAIN_ITERATIONS = 2
    VAL_ITERATIONS = 1


class nnUNetTrainer_MedNext_OurAugQuick(nnUNetTrainer_MedNext_OurAug):
    EPOCHS = 5
    TRAIN_ITERATIONS = 100
    VAL_ITERATIONS = 20
