"""Run with python -m unittest discover -s tests -p test_ablation_patch.py -v."""
import ast
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


class StaticChecks(unittest.TestCase):
    def test_source_parses(self):
        for folder in ("trainers","augmentation","scripts"):
            for p in (ROOT/folder).glob("*.py"):
                ast.parse(p.read_text(encoding="utf-8"))

    def test_fixed_cohort(self):
        d=json.loads((ROOT/"configs/experiments/cohort.json").read_text())
        self.assertEqual(len(d["training"]),60)
        self.assertEqual(len(set(d["training"])),60)
        self.assertEqual(len(d["evaluation"]),35)
        self.assertEqual(len(set(d["evaluation"])),35)
        self.assertFalse(set(d["training"])&set(d["evaluation"]))

    def test_common_fold_validation(self):
        source=ast.parse((ROOT/"scripts/train_ablation.py").read_text())
        fn=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=="validate_splits")
        namespace={}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),"<split_check>","exec"),namespace)
        validate=namespace["validate_splits"]
        ids=list(map(str,range(60)))
        good=[{"train":ids[:i]+ids[i+12:],"val":ids[i:i+12]} for i in range(0,60,12)]
        validate(good,ids)
        wrong=[*good[:4],good[0]]
        with self.assertRaises(RuntimeError):
            validate(wrong,ids)
        bad=[dict(x) for x in good];bad[0]["train"]=good[0]["train"][:-1]+[good[0]["val"][0]]
        with self.assertRaises(RuntimeError):
            validate(bad,ids)

    def test_noaug_has_no_random_ops(self):
        tree=ast.parse((ROOT/"trainers/nnUNetTrainer_MedNext_NoAug.py").read_text())
        fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_augmentation_transforms")
        self.assertIsInstance(fn.body[0].value,ast.List)
        self.assertEqual(fn.body[0].value.elts,[])

HAVE_AUG=all(importlib.util.find_spec(x) is not None for x in ("torch","torchio","scipy","numpy"))


@unittest.skipUnless(HAVE_AUG,"Requires torch, torchio, scipy, numpy in training environment")
class RuntimeAugChecks(unittest.TestCase):
    def setUp(self):
        import torch
        from augmentation.our_augmentation import OurAugPatchTransform, DEFAULT_CONFIG
        self.torch=torch
        self.cls=OurAugPatchTransform
        self.cfg=DEFAULT_CONFIG
        self.keys=("p_flip_affine","p_scale_shift_gamma","p_bias_field","p_gaussian_noise","p_smooth_masked_elastic")
        torch.manual_seed(12)
        torch.set_num_threads(2)
        z,y,x=torch.meshgrid(torch.arange(32),torch.arange(40),torch.arange(48),indexing="ij")
        region=((x-24)/19)**2+((y-20)/16)**2+((z-16)/13)**2
        brain=region<1
        seg=torch.zeros((1,32,40,48),dtype=torch.int16)
        seg[0,region<.20]=2
        seg[0,region<.10]=1
        seg[0,region<.04]=3
        seg[:,:,:,:3]=-1
        v=(x.float()/10-2.0)*brain
        img=v[None].repeat(4,1,1,1)
        img[:,:,:,:3]=0
        self.image=img
        self.seg=seg

    def apply(self,*active):
        cfg=replace(self.cfg,**{k:float(k in active) for k in self.keys})
        return self.cls(cfg)(image=self.image.clone(),segmentation=self.seg.clone())

    def validate(self,out):
        torch=self.torch
        self.assertEqual(out["image"].shape,self.image.shape)
        self.assertEqual(out["segmentation"].shape,self.seg.shape)
        self.assertEqual(out["image"].dtype,self.image.dtype)
        self.assertEqual(out["segmentation"].dtype,self.seg.dtype)
        self.assertTrue(torch.isfinite(out["image"]).all())
        self.assertTrue(set(out["segmentation"].unique().tolist())<={-1,0,1,2,3})
        self.assertTrue((out["image"][:,out["segmentation"][0]<0]==0).all())

    def test_identity(self):
        out=self.apply()
        self.assertTrue(self.torch.equal(out["image"],self.image))
        self.assertTrue(self.torch.equal(out["segmentation"],self.seg))

    def test_each_transform(self):
        for k in self.keys:
            with self.subTest(transform=k):
                out=self.apply(k)
                self.validate(out)
                if k in self.keys[1:4]:
                    self.assertTrue(self.torch.equal(out["segmentation"],self.seg))
                if k in (self.keys[0],self.keys[4]):
                    self.assertTrue(self.torch.allclose(out["image"][0],out["image"][1]))

    def test_all_transform(self):
        self.validate(self.apply(*self.keys))

    def test_empty_patch(self):
        self.image.zero_(); self.seg.zero_()
        o=self.apply(*self.keys)
        self.assertTrue(self.torch.equal(o["image"],self.image))
        self.assertTrue(self.torch.equal(o["segmentation"],self.seg))

    def test_reversible_intensity_mapping(self):
        from augmentation.our_augmentation import _to_unit_interval,_from_unit_interval
        brain=(self.image!=0).any(dim=0,keepdim=True) & (self.seg>=0)
        unit,bounds=_to_unit_interval(self.image,brain)
        self.assertTrue(self.torch.allclose(_from_unit_interval(unit,brain,bounds),self.image,atol=1e-5))


@unittest.skipUnless(HAVE_AUG and importlib.util.find_spec("nnunetv2") is not None and (ROOT/"scripts/_common.py").exists(),"Requires installed nnU-Net and full project")
class RuntimeTrainerChecks(unittest.TestCase):
    def test_compose_and_deep_supervision(self):
        import torch
        from scripts._common import configure_framework
        from scripts.train_ablation import register
        configure_framework();register()
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer_MedNext_NoAug import nnUNetTrainer_MedNext_NoAug
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer_MedNext_OurAug import nnUNetTrainer_MedNext_OurAug
        from augmentation.our_augmentation import DEFAULT_CONFIG,OurAugPatchTransform
        from unittest.mock import patch
        x=torch.randn(4,32,32,32)
        y=torch.zeros((1,32,32,32),dtype=torch.int16);y[:,10:22,10:22,10:22]=1;y[:,:,:,:3]=-1
        scales=[[2.0**(-i)]*3 for i in range(5)]
        all_aug=replace(DEFAULT_CONFIG,p_flip_affine=1,p_scale_shift_gamma=1,p_bias_field=1,p_gaussian_noise=1,p_smooth_masked_elastic=1)
        for cls in (nnUNetTrainer_MedNext_NoAug,nnUNetTrainer_MedNext_OurAug):
            with self.subTest(trainer=cls.__name__):
                with patch.object(nnUNetTrainer_MedNext_OurAug,"_augmentation_transforms",return_value=[OurAugPatchTransform(all_aug)]):
                    tf=cls.get_training_transforms([32]*3,(0,0),scales,None,False)
                    o=tf(image=x.clone(),segmentation=y.clone())
                self.assertEqual(len(o["segmentation"]),5)
                for i,seg in enumerate(o["segmentation"]):
                    self.assertEqual(tuple(seg.shape),(1,32//2**i,32//2**i,32//2**i))
                    self.assertTrue(set(seg.unique().tolist())<={0,1,2,3})
                if cls is nnUNetTrainer_MedNext_NoAug:
                    self.assertTrue(torch.equal(o["image"],x))


if __name__=="__main__":
    unittest.main()
