"""Tests for AG-MedNeXt 3D (Attention Gates on MedNeXt skip connections).

Run with:
    python -m unittest discover -s tests -p "test_ag_mednext.py" -v
"""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MEDNEXT_DIR = MODELS / "nnunet_mednext" / "network_architecture" / "mednextv1"

for p in (str(ROOT), str(MODELS)):
    if p not in sys.path:
        sys.path.insert(0, p)

EXPECTED_AG_PARAMS = {
    32: 1073,
    64: 4193,
    128: 16577,
    256: 65921,
}
EXPECTED_TOTAL_AG_PARAMS = sum(EXPECTED_AG_PARAMS.values())  # 87764


def _analytical_ag_params(in_channels: int, reduction: int = 2) -> int:
    inter = max(1, in_channels // reduction)
    # W_x (bias=True) + W_g (bias=True) + psi (bias=True)
    return 2 * (in_channels * inter + inter) + (inter * 1 + 1)


class AGMedNeXtStaticTests(unittest.TestCase):
    def test_new_and_modified_sources_parse(self):
        targets = [
            MEDNEXT_DIR / "attention_gate.py",
            MEDNEXT_DIR / "AGMedNextV1.py",
            MODELS / "nnunet_mednext" / "__init__.py",
            ROOT / "trainers" / "nnUNetTrainer_AGMedNext_NoAug.py",
            ROOT / "trainers" / "nnUNetTrainer_AGMedNext_OurAug.py",
            ROOT / "scripts" / "train_ablation.py",
            ROOT / "scripts" / "infer_ablation.py",
        ]
        for path in targets:
            with self.subTest(file=str(path.relative_to(ROOT))):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_original_mednext_files_unchanged(self):
        manifest = json.loads((ROOT / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
        pinned = [
            "models/nnunet_mednext/network_architecture/mednextv1/MedNextV1.py",
            "models/nnunet_mednext/network_architecture/mednextv1/blocks.py",
            "models/nnunet_mednext/network_architecture/mednextv1/create_mednext_v1.py",
        ]
        for rel in pinned:
            with self.subTest(file=rel):
                raw = (ROOT / rel).read_bytes().replace(b"\r\n", b"\n")
                digest = hashlib.sha256(raw).hexdigest()
                self.assertEqual(digest, manifest["files"][rel]["sha256"])

    def test_train_ablation_modes_and_symmetry(self):
        tree = ast.parse((ROOT / "scripts" / "train_ablation.py").read_text(encoding="utf-8"))
        assigns = {}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in ("NAMES", "PEER_MODE"):
                        assigns[target.id] = ast.literal_eval(node.value)
        names = assigns["NAMES"]
        peers = assigns["PEER_MODE"]
        self.assertIn("ag_noaug", names)
        self.assertIn("ag_ouraug", names)
        self.assertEqual(set(names.keys()), set(peers.keys()))
        for mode, peer in peers.items():
            self.assertEqual(peers[peer], mode)
            self.assertNotEqual(mode, peer)

    def test_analytical_attention_gate_param_count(self):
        for ch, expected in EXPECTED_AG_PARAMS.items():
            self.assertEqual(_analytical_ag_params(ch, reduction=2), expected)
        self.assertEqual(EXPECTED_TOTAL_AG_PARAMS, 87764)


HAVE_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAVE_TORCH, "Requires torch in training environment")
class AGMedNeXtRuntimeTests(unittest.TestCase):
    def test_attention_gate_3d_and_2d(self):
        import torch
        from nnunet_mednext.network_architecture.mednextv1.attention_gate import AttentionGate

        for dim, shape in (("3d", (1, 32, 8, 8, 8)), ("2d", (1, 32, 16, 16))):
            with self.subTest(dim=dim):
                ag = AttentionGate(in_channels=32, reduction=2, dim=dim)
                x = torch.randn(*shape)
                g = torch.randn(*shape)
                y = ag(x, g)
                self.assertEqual(tuple(y.shape), shape)
                self.assertTrue(torch.isfinite(y).all())
                self.assertEqual(sum(p.numel() for p in ag.parameters()), EXPECTED_AG_PARAMS[32])

    def test_ag_mednext_shapes_and_param_delta(self):
        import torch
        from nnunet_mednext import create_ag_mednext_v1, create_mednext_v1

        base = create_mednext_v1(4, 4, "M", kernel_size=3, deep_supervision=True)
        ag_net = create_ag_mednext_v1(4, 4, "M", kernel_size=3, deep_supervision=True)

        delta = sum(p.numel() for p in ag_net.parameters()) - sum(p.numel() for p in base.parameters())
        self.assertEqual(delta, EXPECTED_TOTAL_AG_PARAMS)

        x = torch.zeros((1, 4, 32, 32, 32))
        ag_net.outside_block_checkpointing = False
        with torch.no_grad():
            outs = ag_net(x)
        self.assertIsInstance(outs, list)
        self.assertEqual(len(outs), 5)
        for i, out in enumerate(outs):
            self.assertEqual(tuple(out.shape), (1, 4, 32 // (2 ** i), 32 // (2 ** i), 32 // (2 ** i)))

        ag_net.do_ds = False
        with torch.no_grad():
            out = ag_net(x)
        self.assertEqual(tuple(out.shape), (1, 4, 32, 32, 32))

    def test_backward_with_and_without_checkpointing(self):
        import torch
        from nnunet_mednext import create_ag_mednext_v1

        for ckpt in (False, True):
            with self.subTest(outside_block_checkpointing=ckpt):
                net = create_ag_mednext_v1(4, 4, "S", kernel_size=3, deep_supervision=False)
                net.outside_block_checkpointing = ckpt
                x = torch.randn((1, 4, 32, 32, 32))
                y = net(x)
                y.sum().backward()
                for idx in range(4):
                    ag = getattr(net, f"ag_{idx}")
                    self.assertIsNotNone(ag.W_x.weight.grad)
                    self.assertIsNotNone(ag.W_g.weight.grad)
                    self.assertIsNotNone(ag.psi.weight.grad)

    def test_load_base_mednext_state_dict_partial(self):
        from nnunet_mednext import create_ag_mednext_v1, create_mednext_v1

        base = create_mednext_v1(4, 4, "M", kernel_size=3, deep_supervision=False)
        ag_net = create_ag_mednext_v1(4, 4, "M", kernel_size=3, deep_supervision=False)
        result = ag_net.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(result.unexpected_keys, [])
        self.assertTrue(len(result.missing_keys) > 0)
        self.assertTrue(all(k.startswith("ag_") for k in result.missing_keys))


if __name__ == "__main__":
    unittest.main()
