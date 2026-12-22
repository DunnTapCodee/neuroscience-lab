"""AG-MedNeXt V1: MedNeXt with 4 lightweight Attention Gates on skip connections.

Leaves original ``MedNextV1.py``, ``blocks.py``, and ``create_mednext_v1.py``
untouched so SHA-256 checks against ``SOURCE_MANIFEST.json`` remain intact.
"""
from __future__ import annotations

import torch.utils.checkpoint as checkpoint

from nnunet_mednext.network_architecture.mednextv1.MedNextV1 import MedNeXt
from nnunet_mednext.network_architecture.mednextv1.attention_gate import AttentionGate


class AGMedNeXt(MedNeXt):
    """MedNeXt encoder-decoder with Attention Gates (ag_0..ag_3) filtering skip paths."""

    def __init__(
        self,
        in_channels: int,
        n_channels: int,
        n_classes: int,
        exp_r=4,
        kernel_size: int = 7,
        enc_kernel_size: int = None,
        dec_kernel_size: int = None,
        deep_supervision: bool = False,
        do_res: bool = False,
        do_res_up_down: bool = False,
        checkpoint_style=None,
        block_counts=None,
        norm_type="group",
        dim="3d",
        grn=False,
        ag_reduction: int = 2,
    ):
        if block_counts is None:
            block_counts = [2, 2, 2, 2, 2, 2, 2, 2, 2]

        super().__init__(
            in_channels=in_channels,
            n_channels=n_channels,
            n_classes=n_classes,
            exp_r=exp_r,
            kernel_size=kernel_size,
            enc_kernel_size=enc_kernel_size,
            dec_kernel_size=dec_kernel_size,
            deep_supervision=deep_supervision,
            do_res=do_res,
            do_res_up_down=do_res_up_down,
            checkpoint_style=checkpoint_style,
            block_counts=block_counts,
            norm_type=norm_type,
            dim=dim,
            grn=grn,
        )

        self.ag_reduction = ag_reduction
        self.ag_0 = AttentionGate(in_channels=n_channels, reduction=ag_reduction, dim=dim)
        self.ag_1 = AttentionGate(in_channels=n_channels * 2, reduction=ag_reduction, dim=dim)
        self.ag_2 = AttentionGate(in_channels=n_channels * 4, reduction=ag_reduction, dim=dim)
        self.ag_3 = AttentionGate(in_channels=n_channels * 8, reduction=ag_reduction, dim=dim)

    def forward(self, x):
        x = self.stem(x)
        if self.outside_block_checkpointing:
            x_res_0 = self.iterative_checkpoint(self.enc_block_0, x)
            x = checkpoint.checkpoint(self.down_0, x_res_0, self.dummy_tensor)
            x_res_1 = self.iterative_checkpoint(self.enc_block_1, x)
            x = checkpoint.checkpoint(self.down_1, x_res_1, self.dummy_tensor)
            x_res_2 = self.iterative_checkpoint(self.enc_block_2, x)
            x = checkpoint.checkpoint(self.down_2, x_res_2, self.dummy_tensor)
            x_res_3 = self.iterative_checkpoint(self.enc_block_3, x)
            x = checkpoint.checkpoint(self.down_3, x_res_3, self.dummy_tensor)

            x = self.iterative_checkpoint(self.bottleneck, x)
            if self.do_ds:
                x_ds_4 = checkpoint.checkpoint(self.out_4, x, self.dummy_tensor)

            x_up_3 = checkpoint.checkpoint(self.up_3, x, self.dummy_tensor)
            x_skip_3 = checkpoint.checkpoint(self.ag_3, x_res_3, x_up_3, self.dummy_tensor)
            dec_x = x_skip_3 + x_up_3
            x = self.iterative_checkpoint(self.dec_block_3, dec_x)
            if self.do_ds:
                x_ds_3 = checkpoint.checkpoint(self.out_3, x, self.dummy_tensor)
            del x_res_3, x_up_3, x_skip_3

            x_up_2 = checkpoint.checkpoint(self.up_2, x, self.dummy_tensor)
            x_skip_2 = checkpoint.checkpoint(self.ag_2, x_res_2, x_up_2, self.dummy_tensor)
            dec_x = x_skip_2 + x_up_2
            x = self.iterative_checkpoint(self.dec_block_2, dec_x)
            if self.do_ds:
                x_ds_2 = checkpoint.checkpoint(self.out_2, x, self.dummy_tensor)
            del x_res_2, x_up_2, x_skip_2

            x_up_1 = checkpoint.checkpoint(self.up_1, x, self.dummy_tensor)
            x_skip_1 = checkpoint.checkpoint(self.ag_1, x_res_1, x_up_1, self.dummy_tensor)
            dec_x = x_skip_1 + x_up_1
            x = self.iterative_checkpoint(self.dec_block_1, dec_x)
            if self.do_ds:
                x_ds_1 = checkpoint.checkpoint(self.out_1, x, self.dummy_tensor)
            del x_res_1, x_up_1, x_skip_1

            x_up_0 = checkpoint.checkpoint(self.up_0, x, self.dummy_tensor)
            x_skip_0 = checkpoint.checkpoint(self.ag_0, x_res_0, x_up_0, self.dummy_tensor)
            dec_x = x_skip_0 + x_up_0
            x = self.iterative_checkpoint(self.dec_block_0, dec_x)
            del x_res_0, x_up_0, x_skip_0, dec_x

            x = checkpoint.checkpoint(self.out_0, x, self.dummy_tensor)
        else:
            x_res_0 = self.enc_block_0(x)
            x = self.down_0(x_res_0)
            x_res_1 = self.enc_block_1(x)
            x = self.down_1(x_res_1)
            x_res_2 = self.enc_block_2(x)
            x = self.down_2(x_res_2)
            x_res_3 = self.enc_block_3(x)
            x = self.down_3(x_res_3)

            x = self.bottleneck(x)
            if self.do_ds:
                x_ds_4 = self.out_4(x)

            x_up_3 = self.up_3(x)
            x_skip_3 = self.ag_3(x_res_3, x_up_3)
            dec_x = x_skip_3 + x_up_3
            x = self.dec_block_3(dec_x)
            if self.do_ds:
                x_ds_3 = self.out_3(x)
            del x_res_3, x_up_3, x_skip_3

            x_up_2 = self.up_2(x)
            x_skip_2 = self.ag_2(x_res_2, x_up_2)
            dec_x = x_skip_2 + x_up_2
            x = self.dec_block_2(dec_x)
            if self.do_ds:
                x_ds_2 = self.out_2(x)
            del x_res_2, x_up_2, x_skip_2

            x_up_1 = self.up_1(x)
            x_skip_1 = self.ag_1(x_res_1, x_up_1)
            dec_x = x_skip_1 + x_up_1
            x = self.dec_block_1(dec_x)
            if self.do_ds:
                x_ds_1 = self.out_1(x)
            del x_res_1, x_up_1, x_skip_1

            x_up_0 = self.up_0(x)
            x_skip_0 = self.ag_0(x_res_0, x_up_0)
            dec_x = x_skip_0 + x_up_0
            x = self.dec_block_0(dec_x)
            del x_res_0, x_up_0, x_skip_0, dec_x

            x = self.out_0(x)

        if self.do_ds:
            return [x, x_ds_1, x_ds_2, x_ds_3, x_ds_4]
        return x


def create_ag_mednextv1_small(num_input_channels, num_classes, kernel_size=3, ds=False, ag_reduction=2):
    return AGMedNeXt(
        in_channels=num_input_channels,
        n_channels=32,
        n_classes=num_classes,
        exp_r=2,
        kernel_size=kernel_size,
        deep_supervision=ds,
        do_res=True,
        do_res_up_down=True,
        block_counts=[2, 2, 2, 2, 2, 2, 2, 2, 2],
        ag_reduction=ag_reduction,
    )


def create_ag_mednextv1_base(num_input_channels, num_classes, kernel_size=3, ds=False, ag_reduction=2):
    return AGMedNeXt(
        in_channels=num_input_channels,
        n_channels=32,
        n_classes=num_classes,
        exp_r=[2, 3, 4, 4, 4, 4, 4, 3, 2],
        kernel_size=kernel_size,
        deep_supervision=ds,
        do_res=True,
        do_res_up_down=True,
        block_counts=[2, 2, 2, 2, 2, 2, 2, 2, 2],
        ag_reduction=ag_reduction,
    )


def create_ag_mednextv1_medium(num_input_channels, num_classes, kernel_size=3, ds=False, ag_reduction=2):
    return AGMedNeXt(
        in_channels=num_input_channels,
        n_channels=32,
        n_classes=num_classes,
        exp_r=[2, 3, 4, 4, 4, 4, 4, 3, 2],
        kernel_size=kernel_size,
        deep_supervision=ds,
        do_res=True,
        do_res_up_down=True,
        block_counts=[3, 4, 4, 4, 4, 4, 4, 4, 3],
        checkpoint_style="outside_block",
        ag_reduction=ag_reduction,
    )


def create_ag_mednextv1_large(num_input_channels, num_classes, kernel_size=3, ds=False, ag_reduction=2):
    return AGMedNeXt(
        in_channels=num_input_channels,
        n_channels=32,
        n_classes=num_classes,
        exp_r=[3, 4, 8, 8, 8, 8, 8, 4, 3],
        kernel_size=kernel_size,
        deep_supervision=ds,
        do_res=True,
        do_res_up_down=True,
        block_counts=[3, 4, 8, 8, 8, 8, 8, 4, 3],
        checkpoint_style="outside_block",
        ag_reduction=ag_reduction,
    )


def create_ag_mednext_v1(
    num_input_channels,
    num_classes,
    model_id,
    kernel_size=3,
    deep_supervision=False,
    ag_reduction=2,
):
    model_dict = {
        "S": create_ag_mednextv1_small,
        "B": create_ag_mednextv1_base,
        "M": create_ag_mednextv1_medium,
        "L": create_ag_mednextv1_large,
    }
    return model_dict[model_id](
        num_input_channels,
        num_classes,
        kernel_size,
        deep_supervision,
        ag_reduction=ag_reduction,
    )
