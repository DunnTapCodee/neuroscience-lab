"""AG-MedNeXt-M K3 treatment arm: identical AG-MedNeXt training with OurAug."""
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer_AGMedNext_NoAug import nnUNetTrainer_AGMedNext_NoAug


class nnUNetTrainer_AGMedNext_OurAug(nnUNetTrainer_AGMedNext_NoAug):
    AUGMENTATION_NAME = "OurAug"

    @classmethod
    def _augmentation_transforms(cls):
        # Lazy import: nnU-Net can discover this trainer without importing
        # TorchIO until OurAug actually runs.
        from augmentation.our_augmentation import OurAugPatchTransform
        return [OurAugPatchTransform()]


class nnUNetTrainer_AGMedNext_OurAugPilot(nnUNetTrainer_AGMedNext_OurAug):
    EPOCHS = 1
    TRAIN_ITERATIONS = 2
    VAL_ITERATIONS = 1


class nnUNetTrainer_AGMedNext_OurAugQuick(nnUNetTrainer_AGMedNext_OurAug):
    EPOCHS = 5
    TRAIN_ITERATIONS = 100
    VAL_ITERATIONS = 20
