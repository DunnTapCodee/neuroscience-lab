"""NEW study adapter, not SPARK's original training file.

Uses the same MedNeXt-M/k3 architecture and stock nnU-Net 2.6.0 training loop.
Keep all deep-supervision weights for resumable checkpoints. Offers a public-code
default (SGD/PolyLR) and an explicitly named paper-inspired SGD/cosine schedule.
This adapter has NOT been validated by a full training run.
"""
import torch
from torch._dynamo import OptimizedModule
from nnunet_mednext import create_mednext_v1
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

class nnUNetTrainer_MedNext_Study(nnUNetTrainer):
    EPOCHS = 50
    PAPER_SCHEDULE = False

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = self.EPOCHS
        if self.PAPER_SCHEDULE:
            self.initial_lr = 1e-4
        patch = self.configuration_manager.patch_size
        if len(patch)!=3 or any(int(p)%16 for p in patch):
            raise ValueError(f"MedNeXt needs a 3D patch divisible by 16 on all axes; found {patch}")

    @staticmethod
    def build_network_architecture(architecture_class_name, arch_init_kwargs,
                                   arch_init_kwargs_req_import, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        model = create_mednext_v1(num_input_channels, num_output_channels, "M",
                                  kernel_size=3, deep_supervision=enable_deep_supervision)
        if not enable_deep_supervision:
            model.outside_block_checkpointing=False
        return model

    def _get_deep_supervision_scales(self):
        # MedNeXt has four isotropic downsampling stages and five prediction scales.
        return [[2.0**(-i)]*3 for i in range(5)] if self.enable_deep_supervision else None

    def set_deep_supervision_enabled(self, enabled):
        model=self.network.module if self.is_ddp else self.network
        if isinstance(model, OptimizedModule):
            model=model._orig_mod
        model.do_ds=enabled

    def configure_optimizers(self):
        if not self.PAPER_SCHEDULE:
            return super().configure_optimizers()
        optimizer=torch.optim.SGD(self.network.parameters(),lr=self.initial_lr,
                                  momentum=0.99,nesterov=True,weight_decay=self.weight_decay)
        return optimizer,torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=self.num_epochs)

class nnUNetTrainer_MedNext_Study50(nnUNetTrainer_MedNext_Study):
    EPOCHS=50

class nnUNetTrainer_MedNext_Study500(nnUNetTrainer_MedNext_Study):
    EPOCHS=500

class nnUNetTrainer_MedNext_Study1000(nnUNetTrainer_MedNext_Study):
    EPOCHS=1000

class nnUNetTrainer_MedNext_Paper50(nnUNetTrainer_MedNext_Study):
    EPOCHS=50
    PAPER_SCHEDULE=True

class nnUNetTrainer_MedNext_Paper500(nnUNetTrainer_MedNext_Study):
    EPOCHS=500
    PAPER_SCHEDULE=True

class nnUNetTrainer_MedNext_Paper1000(nnUNetTrainer_MedNext_Study):
    EPOCHS=1000
    PAPER_SCHEDULE=True
