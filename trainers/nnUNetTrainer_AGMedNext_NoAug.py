"""AG-MedNeXt-M K3 control arm: no random image/label augmentation.

Adds 4 lightweight 3D Attention Gates on the skip connections while keeping
the exact same training protocol, splits, loss, and deep supervision as NoAug.
"""
from nnunet_mednext import create_ag_mednext_v1
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer_MedNext_NoAug import nnUNetTrainer_MedNext_NoAug


class nnUNetTrainer_AGMedNext_NoAug(nnUNetTrainer_MedNext_NoAug):
    @staticmethod
    def build_network_architecture(
        architecture_class_name,
        arch_init_kwargs,
        arch_init_kwargs_req_import,
        num_input_channels,
        num_output_channels,
        enable_deep_supervision=True,
    ):
        model = create_ag_mednext_v1(
            num_input_channels,
            num_output_channels,
            "M",
            kernel_size=3,
            deep_supervision=enable_deep_supervision,
        )
        if not enable_deep_supervision:
            model.outside_block_checkpointing = False
        return model


class nnUNetTrainer_AGMedNext_NoAugPilot(nnUNetTrainer_AGMedNext_NoAug):
    EPOCHS = 1
    TRAIN_ITERATIONS = 2
    VAL_ITERATIONS = 1


class nnUNetTrainer_AGMedNext_NoAugQuick(nnUNetTrainer_AGMedNext_NoAug):
    EPOCHS = 5
    TRAIN_ITERATIONS = 100
    VAL_ITERATIONS = 20
