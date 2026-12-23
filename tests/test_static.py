"""Dependency-free tests of project integrity, train/eval separation, and result comparison."""
import csv
import statistics as st
import tempfile
import unittest
from pathlib import Path
from scripts._common import ROOT, EVAL_IDS, MODALITIES
from scripts.check_project import main
from scripts.preprocess import prepare
from evaluation.compare_experiments import build_comparison, combine_raw_results


class ProjectTests(unittest.TestCase):
    def test_integrity(self):
        main()

    def test_reject_eval_subject(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = EVAL_IDS[0]
            d = root / "subjects" / case
            d.mkdir(parents=True)
            for m in MODALITIES + ("seg",):
                (d / f"{case}-{m}.nii.gz").touch()
            with self.assertRaisesRegex(RuntimeError, "Evaluation IDs"):
                prepare(root / "subjects", root / "raw", 999)

    def test_filename_conversion(self):
        # Dummy files for filename/layout only, not MRI or training data.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(5):
                case = f"BraTS-SSA-99{i:03d}-000"
                d = root / "subjects" / case
                d.mkdir(parents=True)
                for m in MODALITIES + ("seg",):
                    (d / f"{case}-{m}.nii.gz").write_bytes(m.encode())
            dest = prepare(root / "subjects", root / "raw", 999)
            self.assertEqual(len(list((dest / "imagesTr").glob("*.nii.gz"))), 20)
            self.assertEqual(len(list((dest / "labelsTr").glob("*.nii.gz"))), 5)
            self.assertEqual((dest / "imagesTr" / "BraTS-SSA-99000-000_0000.nii.gz").read_bytes(), b"t1n")

    def test_combine_raw_results_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            pc_out, sum_out, tim_out = combine_raw_results(
                ROOT / "results" / "noaug_vs_ouraug" / "noaug",
                ROOT / "results" / "noaug_vs_ouraug" / "ouraug",
                out,
            )
            with tim_out.open(newline="", encoding="utf-8") as f:
                tim_rows = list(csv.DictReader(f))
            self.assertEqual(len(tim_rows), 70)
            ouraug_inf = [float(r["inference_seconds"]) for r in tim_rows if r["configuration"] == "OurAug"]
            self.assertAlmostEqual(st.mean(ouraug_inf), 4.690136, places=5)
            self.assertAlmostEqual(st.median(ouraug_inf), 4.732756, places=5)
            self.assertTrue(pc_out.is_file())
            self.assertTrue(sum_out.is_file())

    def test_compare_experiments_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            build_comparison(
                ROOT / "results" / "combined" / "metrics_per_case_all.csv",
                ROOT / "results" / "combined" / "timings_all.csv",
                out,
            )
            with (out / "comparison_summary.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 24)
            avg_dice = next(r for r in rows if r["region"] == "AVG" and r["metric"] == "LesionWise_Score_Dice")
            self.assertEqual(int(avg_dice["n_cases"]), 35)
            self.assertAlmostEqual(float(avg_dice["NoAug_mean"]), 0.815908, places=5)
            self.assertAlmostEqual(float(avg_dice["OurAug_mean"]), 0.826548, places=5)
            self.assertTrue((out / "per_case_diff.csv").is_file())
            self.assertTrue((out / "timings_summary.csv").is_file())
            self.assertTrue((out / "outlier_sensitivity.csv").is_file())
            self.assertTrue((out / "RESULTS_ANALYSIS.md").is_file())


if __name__ == "__main__":
    unittest.main()
