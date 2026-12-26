"""Unit tests for 3D MSHscore mathematical identities, preprocessing/nnU-Net handoff, and mSPACE models."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
from mspace_msh import (
    REPRESENTATIVE_PATIENTS_FIG6,
    compute_mask_max_axial_diameter_cm,
    compute_mshscore_from_morans_i,
    compute_sequence_morans_i_3d,
    fill_internal_necrotic_cavities_3d,
    identify_nonenhancing_fluid_cavities,
    predict_individual_survival,
    propagate_predicted_mask_to_native_dwi,
    resolve_clean_nnunet_input_folder,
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

    def test_three_sequence_necrotic_cavity_and_exact_volume_cutoff(self):
        # 1.0 x 1.0 x 1.0 mm grid -> 1 voxel = 0.001 cm^3; 249 voxels = 0.249 cm^3 (<0.25), 250 voxels = 0.250 cm^3 (>=0.25)
        gross = np.zeros((16, 24, 24), dtype=bool)
        gross[2:14, 3:21, 3:21] = True
        rng = np.random.default_rng(7)
        # Solid viable parenchyma has positively correlated moderate T2/CE and restricted DWI so zero viable voxels are fluid
        base = rng.uniform(90.0, 110.0, size=gross.shape)
        t2 = base.copy()
        ce = base.copy()
        dwi = 150.0 + 0.5 * (base - 100.0)

        pocket_coords = [(z, y, x) for z in range(5, 11) for y in range(7, 15) for x in range(7, 15)]
        for n_vox, should_exclude in ((249, False), (250, True)):
            t2_c, ce_c, dwi_c = t2.copy(), ce.copy(), dwi.copy()
            for z, y, x in pocket_coords[:n_vox]:
                t2_c[z, y, x] = 260.0   # >= P75 fluid bright
                ce_c[z, y, x] = 10.0    # <= P20 nonenhancing
                dwi_c[z, y, x] = 40.0   # <= P50 absent diffusion restriction
            _, nec = identify_nonenhancing_fluid_cavities(
                t2_c, ce_c, gross, min_cavity_volume_cm3=0.25, spacing_zyx=(1.0, 1.0, 1.0), dwi_highb_zyx=dwi_c
            )
            self.assertEqual(int(nec.sum()), 250 if should_exclude else 0)

        # If DWI remains hyper-restricted inside the pocket, 3-sequence rule retains it as viable
        t2_r, ce_r, dwi_r = t2.copy(), ce.copy(), dwi.copy()
        for z, y, x in pocket_coords[:260]:
            t2_r[z, y, x] = 260.0
            ce_r[z, y, x] = 10.0
            dwi_r[z, y, x] = 280.0
        _, nec_restricted = identify_nonenhancing_fluid_cavities(
            t2_r, ce_r, gross, min_cavity_volume_cm3=0.25, spacing_zyx=(1.0, 1.0, 1.0), dwi_highb_zyx=dwi_r
        )
        self.assertFalse(bool(nec_restricted.any()))

    def test_strict_survival_input_validation(self):
        with self.assertRaises(ValueError):
            predict_individual_survival("T1b3-T2b", "Negative", float("nan"), "Squamous", 12.0, 0.41)
        with self.assertRaises(ValueError):
            predict_individual_survival("T1b3-T2b", "Negative", 5.0, "Squamous", 12.0, None, model_key="mSPACE")
        with self.assertRaises(ValueError):
            predict_individual_survival("INVALID_T", "Negative", 5.0, "Squamous", 12.0, 0.41)

    def test_clean_nnunet_folder_isolation_and_dwi_mask_propagation(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Mixed folder with valid 3-channel case + native DWI/ADC/mask files
            for fn in (
                "case_0000.nii.gz", "case_0001.nii.gz", "case_0002.nii.gz",
                "case_DWI_native_N4.nii.gz", "case_ADC_native.nii.gz", "case_mask_T2FS_1mm.nii.gz",
            ):
                (td_p / fn).write_bytes(b"stub")
            clean_dir = resolve_clean_nnunet_input_folder(td_p)
            staged = sorted(p.name for p in clean_dir.glob("*.nii.gz"))
            self.assertEqual(staged, ["case_0000.nii.gz", "case_0001.nii.gz", "case_0002.nii.gz"])

            try:
                import SimpleITK as sitk
                t2_msk = sitk.Image([32, 32, 10], sitk.sitkUInt8)
                t2_msk.SetSpacing((1.0, 1.0, 3.5))
                for z in range(3, 7):
                    for y in range(10, 22):
                        for x in range(10, 22):
                            t2_msk[x, y, z] = 1
                dwi_nat = sitk.Image([20, 20, 10], sitk.sitkFloat32)
                dwi_nat.SetSpacing((1.6, 1.6, 3.5))
                tx = sitk.Euler3DTransform()
                m_path = td_p / "pred_t2.nii.gz"
                d_path = td_p / "dwi_nat.nii.gz"
                tx_path = td_p / "tx.tfm"
                sitk.WriteImage(t2_msk, str(m_path))
                sitk.WriteImage(dwi_nat, str(d_path))
                sitk.WriteTransform(tx, str(tx_path))
                out_m = propagate_predicted_mask_to_native_dwi(m_path, d_path, tx_path)
                res_m = sitk.ReadImage(str(out_m))
                self.assertEqual(res_m.GetSize(), (20, 20, 10))
                self.assertGreater(int(np.count_nonzero(sitk.GetArrayFromImage(res_m))), 50)
            except ImportError:
                pass

    def test_representative_patients_fig6_and_wald_pipeline(self):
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

        import importlib.util
        import math

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_principal_and_r1_analyses.py"
        spec = importlib.util.spec_from_file_location("reproduce_principal_and_r1_analyses", script_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        df_syn = mod.generate_synthetic_cohort_for_selftest(n=180, seed=20261216)
        rep = mod.run_full_reproduction_pipeline(df_syn, n_boot=50, seed=20261216)
        self.assertIn("Pooled_Test", rep["reclassification_15_30"])
        self.assertIn("Pooled_Test", rep["granular_8stage_figo"])
        ext_cmp = rep["paired_delta_c_index"]["External_Test"]["mSPACE_vs_Clinical"]
        self.assertIn("p_value_holm_primary", ext_cmp)
        expected_wald = round(math.erfc(abs(ext_cmp["delta_a_minus_b"]) / (ext_cmp["delta_se_boot"] * math.sqrt(2.0))), 4)
        self.assertAlmostEqual(ext_cmp["p_value"], expected_wald, delta=0.002)
        self.assertAlmostEqual(rep["exploratory_internal_test_recalibration"]["post_recal_oe_ratio"], 1.0, delta=0.02)


if __name__ == "__main__":
    unittest.main()
