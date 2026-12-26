"""Unit tests for 3D MSHscore mathematical identities, sensitivity options, and mSPACE models."""

import unittest
import numpy as np
from mspace_msh import (
    REPRESENTATIVE_PATIENTS_FIG6,
    compute_mask_max_axial_diameter_cm,
    compute_mshscore_from_morans_i,
    compute_sequence_morans_i_3d,
    fill_internal_necrotic_cavities_3d,
    predict_individual_survival,
)


class TestMSpaceMSH(unittest.TestCase):
    def test_moran_identities_weights_and_volume_qc(self):
        rng = np.random.default_rng(42)
        vol = rng.normal(100.0, 20.0, size=(16, 32, 32))
        zz, yy, xx = np.ogrid[:16, :32, :32]
        mask = ((zz - 8) / 5.0) ** 2 + ((yy - 16) / 10.0) ** 2 + ((xx - 16) / 10.0) ** 2 <= 1.0

        for wmode in ("inverse_distance", "inverse_distance_squared", "gaussian", "binary_uniform"):
            res = compute_sequence_morans_i_3d(vol, mask, spacing_zyx=(3.5, 1.0, 1.0), radius_mm=6.0, weight_mode=wmode)
            self.assertAlmostEqual(res.sum_z_squared, float(res.num_voxels), places=9)
            self.assertAlmostEqual(res.weighted_mean_hi, 1.0 - res.morans_i, places=10)
            self.assertGreaterEqual(res.volume_cm3, 5.0)

        # Test internal cavity hole detection & axial Feret diameter
        hollow = mask.copy()
        hollow[7:10, 14:19, 14:19] = False
        filled, cav = fill_internal_necrotic_cavities_3d(hollow)
        self.assertGreater(int(cav.sum()), 20)
        diam_cm = compute_mask_max_axial_diameter_cm(filled, (3.5, 1.0, 1.0))
        self.assertAlmostEqual(diam_cm, 2.0, delta=0.25)

        with self.assertRaises(ValueError):
            small_mask = np.zeros_like(mask)
            small_mask[7:9, 15:18, 15:18] = True
            compute_sequence_morans_i_3d(vol, small_mask, spacing_zyx=(3.5, 1.0, 1.0), min_volume_cm3=5.0)

    def test_representative_patients_fig6(self):
        for key, pt in REPRESENTATIVE_PATIENTS_FIG6.items():
            exp = pt["expected"]
            scores = compute_mshscore_from_morans_i(pt["moran_t2fs"], pt["moran_dwi"], pt["moran_cet1fs"])
            self.assertAlmostEqual(round(scores["MSHscore"], 3), pt["mshscore"], places=3)
            self.assertAlmostEqual(round(scores["MSHscore_T2W"], 3), pt["mshscore_t2w"], places=3)

            pred = predict_individual_survival(
                pt["t_category"], pt["nodal_status"], pt["diameter_cm"],
                pt["histology"], pt["hemoglobin_g_dl"], pt["mshscore"], model_key="mSPACE"
            )
            self.assertEqual(pred["eta_rounded_3dp"], exp["eta_mspace"])
            self.assertEqual(pred["risk_3yr_percentage_1dp"], exp["risk_3yr_mspace_pct"])
            self.assertEqual(pred["risk_group_3yr"], exp["risk_group_mspace"])
            self.assertEqual(
                [pred["pfs_percentages_integer"][m] for m in (12, 24, 36, 60)],
                exp["pfs_1_2_3_5_pct"],
            )
            self.assertEqual(pred["nomogram_points"]["msh_points"], exp["msh_points"])
            self.assertEqual(pred["nomogram_points"]["clinical_points"], exp["clinical_points"])
            self.assertEqual(pred["nomogram_points"]["total_points"], exp["total_points"])

            pred_t2 = predict_individual_survival(
                pt["t_category"], pt["nodal_status"], pt["diameter_cm"],
                pt["histology"], pt["hemoglobin_g_dl"], pt["mshscore_t2w"], model_key="mSPACE-T2FS"
            )
            self.assertEqual(pred_t2["eta_rounded_3dp"], exp["eta_mspace_t2fs"])
            self.assertEqual(pred_t2["risk_3yr_percentage_1dp"], exp["risk_3yr_mspace_t2fs_pct"])

        # Verify end-to-end statistical reproduction pipeline (principal + R1 sensitivity modules)
        import importlib.util
        from pathlib import Path

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_principal_and_r1_analyses.py"
        spec = importlib.util.spec_from_file_location("reproduce_principal_and_r1_analyses", script_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        df_syn = mod.generate_synthetic_cohort_for_selftest(n=180, seed=20261216)
        rep = mod.run_full_reproduction_pipeline(df_syn, n_boot=40, seed=20261216)
        self.assertIn("Pooled_Test", rep["reclassification_15_30"])
        for top_key in ("manual_vs_auto_migration_pooled", "exploratory_internal_test_recalibration", "granular_8stage_figo", "era_and_rt_sensitivity"):
            self.assertIn(top_key, rep)
        self.assertAlmostEqual(rep["exploratory_internal_test_recalibration"]["post_recal_oe_ratio"], 1.0, delta=0.02)


if __name__ == "__main__":
    unittest.main()
