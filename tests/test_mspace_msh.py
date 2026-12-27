"""Unit tests for 3D MSHscore mathematical identities, README workflows, and statistical reproduction."""

import importlib.util
import json
import math
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
import numpy as np
from mspace_msh import (
    REPRESENTATIVE_PATIENTS_FIG6,
    build_nnunetv2_predict_command,
    compute_mask_max_axial_diameter_cm,
    compute_mshscore_from_morans_i,
    compute_mshscore_multisequence,
    compute_sequence_morans_i_3d,
    fill_internal_necrotic_cavities_3d,
    identify_nonenhancing_fluid_cavities,
    load_image_and_mask,
    predict_individual_survival,
    preprocess_multiparametric_case,
    propagate_predicted_mask_to_native_dwi,
    resolve_clean_nnunet_input_folder,
    verify_automated_mask_qc,
)


def _load_reproduce_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_principal_and_r1_analyses.py"
    spec = importlib.util.spec_from_file_location("reproduce_principal_and_r1_analyses", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
        base = rng.uniform(90.0, 110.0, size=gross.shape)
        t2 = base.copy()
        ce = base.copy()
        dwi = 150.0 + 0.5 * (base - 100.0)

        # Missing DWI must raise unless allow_two_sequence_fallback=True
        with self.assertRaises(ValueError):
            identify_nonenhancing_fluid_cavities(t2, ce, gross, min_cavity_volume_cm3=0.25, spacing_zyx=(1.0, 1.0, 1.0))

        pocket_coords = [(z, y, x) for z in range(5, 11) for y in range(7, 15) for x in range(7, 15)]
        for n_vox, should_exclude in ((249, False), (250, True)):
            t2_c, ce_c, dwi_c = t2.copy(), ce.copy(), dwi.copy()
            for z, y, x in pocket_coords[:n_vox]:
                t2_c[z, y, x] = 260.0
                ce_c[z, y, x] = 10.0
                dwi_c[z, y, x] = 40.0
            _, nec = identify_nonenhancing_fluid_cavities(
                t2_c, ce_c, gross, min_cavity_volume_cm3=0.25, spacing_zyx=(1.0, 1.0, 1.0), dwi_highb_zyx=dwi_c
            )
            self.assertEqual(int(nec.sum()), 250 if should_exclude else 0)

        t2_r, ce_r, dwi_r = t2.copy(), ce.copy(), dwi.copy()
        for z, y, x in pocket_coords[:260]:
            t2_r[z, y, x] = 260.0
            ce_r[z, y, x] = 10.0
            dwi_r[z, y, x] = 280.0
        _, nec_restricted = identify_nonenhancing_fluid_cavities(
            t2_r, ce_r, gross, min_cavity_volume_cm3=0.25, spacing_zyx=(1.0, 1.0, 1.0), dwi_highb_zyx=dwi_r
        )
        self.assertFalse(bool(nec_restricted.any()))

    def test_strict_survival_input_validation_and_html_bounds(self):
        with self.assertRaises(ValueError):
            predict_individual_survival("T1b3-T2b", "Negative", float("nan"), "Squamous", 12.0, 0.41)
        with self.assertRaises(ValueError):
            predict_individual_survival("T1b3-T2b", "Negative", 5.0, "Squamous", 12.0, None, model_key="mSPACE")
        with self.assertRaises(ValueError):
            predict_individual_survival("T1b3-T2b", "Negative", 5.0, "Squamous", 12.0, -0.1, model_key="mSPACE")
        with self.assertRaises(ValueError):
            predict_individual_survival("T1b3-T2b", "Negative", 5.0, "Squamous", 12.0, 2.5, model_key="mSPACE")
        with self.assertRaises(ValueError):
            predict_individual_survival("INVALID_T", "Negative", 5.0, "Squamous", 12.0, 0.41)

        html_path = Path(__file__).resolve().parents[1] / "mSPACE_Dynamic_Nomogram.html"
        html_txt = html_path.read_text(encoding="utf-8")
        self.assertIn("x.mshscore < 0 || x.mshscore > 2", html_txt)
        m_json = re.search(r'<script id="lockedParameters" type="application/json">(.*?)</script>', html_txt, re.S)
        self.assertIsNotNone(m_json)
        locked_disk = json.loads((Path(__file__).resolve().parents[1] / "mspace_msh" / "data" / "model_parameters_locked.json").read_text(encoding="utf-8"))
        self.assertEqual(json.loads(m_json.group(1)), locked_disk)

    def test_readme_quickstart_manual_and_auto_workflows_verbatim(self):
        try:
            import SimpleITK as sitk
        except ImportError:
            self.skipTest("SimpleITK not installed")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            rng = np.random.default_rng(123)
            zz, yy, xx = np.ogrid[:12, :48, :48]
            roi = (((zz - 6) / 4.0) ** 2 + ((yy - 24) / 14.0) ** 2 + ((xx - 24) / 14.0) ** 2 <= 1.0).astype(np.uint8)
            t2_arr = (100.0 + 45.0 * roi + rng.normal(0.0, 12.0, size=roi.shape)).astype(np.float32)
            ce_arr = (90.0 + 50.0 * roi + rng.normal(0.0, 12.0, size=roi.shape)).astype(np.float32)

            zz_d, yy_d, xx_d = np.ogrid[:12, :30, :30]
            roi_d = (((zz_d - 6) / 4.0) ** 2 + ((yy_d - 15) / 8.75) ** 2 + ((xx_d - 15) / 8.75) ** 2 <= 1.0).astype(np.float32)
            b0_arr = (120.0 + 40.0 * roi_d + rng.normal(0.0, 6.0, size=roi_d.shape)).astype(np.float32)
            dw_arr = (80.0 + 70.0 * roi_d + rng.normal(0.0, 10.0, size=roi_d.shape)).astype(np.float32)

            def _write_sitk(arr, spacing, path):
                im = sitk.GetImageFromArray(arr)
                im.SetSpacing(spacing)
                sitk.WriteImage(im, str(path))

            t2_p, ce_p = td_p / "raw_T2FS.nii.gz", td_p / "raw_CET1FS.nii.gz"
            b0_p, dw_p = td_p / "raw_DWI_b0.nii.gz", td_p / "raw_DWI_highb.nii.gz"
            msk_p = td_p / "viable_tumor_mask.nii.gz"
            _write_sitk(t2_arr, (1.0, 1.0, 3.5), t2_p)
            _write_sitk(ce_arr, (1.0, 1.0, 3.5), ce_p)
            _write_sitk(b0_arr, (1.6, 1.6, 3.5), b0_p)
            _write_sitk(dw_arr, (1.6, 1.6, 3.5), dw_p)
            _write_sitk(roi, (1.0, 1.0, 3.5), msk_p)

            # Manual Quick Start path (Step A)
            paths = preprocess_multiparametric_case(
                t2fs_path=t2_p, dwi_highb_path=dw_p, cet1fs_path=ce_p,
                output_dir=td_p / "manual_out", mask_t2fs_path=msk_p, dwi_b0_path=b0_p, case_id="case",
            )
            t2_v, t2_m, t2_s = load_image_and_mask(paths["T2FS_calc"], paths["mask_T2FS_CET1FS"])
            dw_v, dw_m, dw_s = load_image_and_mask(paths["DWI_native_calc"], paths["mask_DWI_native"])
            ce_v, ce_m, ce_s = load_image_and_mask(paths["CET1FS_calc"], paths["mask_T2FS_CET1FS"])
            msh_manual = compute_mshscore_multisequence(t2_v, t2_m, t2_s, dw_v, dw_m, dw_s, ce_v, ce_m, ce_s, radius_mm=6.0)
            pred_manual = predict_individual_survival("T1b3-T2b", "Negative", 5.4, "Squamous", 12.2, msh_manual["MSHscore"], model_key="mSPACE")
            self.assertIn(pred_manual["risk_group_3yr"], {"Low", "Intermediate", "High"})

            # Automated Quick Start path (Step B)
            paths_auto = preprocess_multiparametric_case(
                t2fs_path=t2_p, dwi_highb_path=dw_p, cet1fs_path=ce_p,
                output_dir=td_p / "auto_out", mask_t2fs_path=None, dwi_b0_path=b0_p, case_id="case",
            )
            clean_dir = resolve_clean_nnunet_input_folder(paths_auto["nnunet_input_dir"])
            self.assertEqual(sorted(p.name for p in clean_dir.glob("*.nii.gz")), ["case_0000.nii.gz", "case_0001.nii.gz", "case_0002.nii.gz"])
            pred_dir = td_p / "nnunet_pred"
            pred_dir.mkdir(parents=True, exist_ok=True)
            cmd = build_nnunetv2_predict_command(paths_auto["nnunet_input_dir"], pred_dir)
            self.assertIn("-c", cmd)
            pred_mask_t2 = pred_dir / "case.nii.gz"
            shutil.copy2(paths["mask_T2FS_CET1FS"], pred_mask_t2)  # Simulated identical nnU-Net mask

            qc = verify_automated_mask_qc(paths_auto["T2FS_calc"], pred_mask_t2, min_volume_cm3=5.0)
            self.assertTrue(qc["qc_passed"])
            pred_mask_dwi = propagate_predicted_mask_to_native_dwi(
                predicted_mask_t2_path=pred_mask_t2,
                native_dwi_path=paths_auto["DWI_native_calc"],
                tx_dwi_to_t2_path=paths_auto["transform_DWI_to_T2FS"],
            )
            t2_va, t2_ma, t2_sa = load_image_and_mask(paths_auto["T2FS_calc"], pred_mask_t2)
            dw_va, dw_ma, dw_sa = load_image_and_mask(paths_auto["DWI_native_calc"], pred_mask_dwi)
            ce_va, ce_ma, ce_sa = load_image_and_mask(paths_auto["CET1FS_calc"], pred_mask_t2)
            msh_auto = compute_mshscore_multisequence(t2_va, t2_ma, t2_sa, dw_va, dw_ma, dw_sa, ce_va, ce_ma, ce_sa, radius_mm=6.0)
            self.assertAlmostEqual(msh_auto["MSHscore"], msh_manual["MSHscore"], places=6)
            pred_auto = predict_individual_survival("T1b3-T2b", "Negative", 5.4, "Squamous", 12.2, msh_auto["MSHscore"], model_key="mSPACE-Auto")
            self.assertIn(pred_auto["risk_group_3yr"], {"Low", "Intermediate", "High"})

            # Execute the literal Python fenced blocks in README.md (Step A & Step B independently in clean working dirs)
            readme_txt = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
            py_blocks = re.findall(r"```python\n(.*?)```", readme_txt, re.S)
            self.assertGreaterEqual(len(py_blocks), 2)
            prev_cwd = Path.cwd()
            for idx_b, code_block in enumerate(py_blocks[:2]):
                run_dir = td_p / f"readme_exec_{idx_b}"
                run_dir.mkdir(parents=True, exist_ok=True)
                staged_inputs = (t2_p, ce_p, b0_p, dw_p, msk_p) if idx_b == 0 else (t2_p, ce_p, b0_p, dw_p)
                for src_f in staged_inputs:
                    shutil.copy2(src_f, run_dir / src_f.name)
                try:
                    os.chdir(run_dir)
                    exec(compile(code_block, f"README_step_{idx_b}", "exec"), {})
                finally:
                    os.chdir(prev_cwd)

    def test_unrounded_holm_missing_hb_and_cp_censoring_edges(self):
        mod = _load_reproduce_module()
        # 1. Unrounded Holm-Bonferroni precision (0.000356842 * 2 = 0.000713684 -> 0.0007, not 0.0008)
        adj = mod.holm_bonferroni_adjust({"a": 0.000356842, "b": 0.000600000}, round_digits=4)
        self.assertEqual(adj["a"], 0.0007)
        self.assertEqual(adj["b"], 0.0007)

        # 2. Missing Hb must be rejected unless impute_missing_hb=True, never silently classified into High >=30%
        with self.assertRaises(ValueError):
            mod.assign_risk_tier(np.array([0.12, float("nan")]))

        df_syn = mod.generate_synthetic_cohort_for_selftest(n=120, seed=20261216)
        df_miss = df_syn.copy()
        df_miss.loc[0, "hemoglobin_g_dl"] = float("nan")
        with self.assertRaises(ValueError):
            mod.ensure_locked_model_columns(df_miss, impute_missing_hb=False)
        df_imp = mod.ensure_locked_model_columns(df_miss, impute_missing_hb=True)
        self.assertTrue(np.isfinite(df_imp.loc[0, "hemoglobin_g_dl"]))

        # 3. No silent fallback when moran_i_t2fs or mshscore_auto is absent
        df_no_opt = df_syn.drop(columns=["moran_i_t2fs", "mshscore_auto"])
        df_checked = mod.ensure_locked_model_columns(df_no_opt)
        self.assertNotIn("mspace_t2fs_lp", df_checked.columns)
        self.assertNotIn("mspace_auto_lp", df_checked.columns)

        # 4. Binary FIGO 'IVA' -> 1.0 and calendar year '2023' -> 1.0
        df_iva = df_no_opt.drop(columns=["figo_2018_stage"]).copy()
        df_iva["figo_binary_group"] = "IVA"
        self.assertTrue(np.all(mod.ensure_locked_model_columns(df_iva)["figo_binary_iii_iva"] == 1.0))
        self.assertEqual(float(mod._parse_accrual_era_late(mod.pd.Series(["2023", "2020"]))[0]), 1.0)
        self.assertEqual(float(mod._parse_accrual_era_late(mod.pd.Series(["2023", "2020"]))[1]), 0.0)

        # 5. Zero-event Clopper-Pearson upper bound: valid when >=1 at risk at 36m, NaN when all censored early
        km_valid = mod.km_horizon_risk_with_ci(np.array([40.0] * 6), np.zeros(6, dtype=int), 36.0)
        self.assertAlmostEqual(km_valid["risk_ci95_pct"][1], 45.9, places=1)
        km_early_cens = mod.km_horizon_risk_with_ci(np.array([12.0, 18.0, 24.0]), np.zeros(3, dtype=int), 36.0)
        self.assertTrue(math.isnan(km_early_cens["risk_ci95_pct"][1]))

        # 6. Test-only DataFrame zero outcome leakage for figo_binary_risk3y + lowercase/IIA1 8-stage FIGO + all-early-censored graceful NaN/None
        df_ext_only = df_syn[df_syn["cohort_3way"] == "External_Test"].copy()
        df_ext_only["pfs_event"] = 1  # Even if test outcomes were 100% events, locked Training Binary FIGO risks must not change
        df_ext_locked = mod.ensure_locked_model_columns(df_ext_only)
        self.assertTrue(np.all(np.isin(np.round(df_ext_locked["figo_binary_risk3y"], 4), [0.1445, 0.3627])))

        df_case_figo = mod.ensure_locked_model_columns(df_syn.copy())
        df_case_figo["figo_2018_stage"] = df_case_figo["figo_2018_stage"].str.lower().replace({"iia": "iia1"})
        res_8stg = mod.evaluate_granular_8stage_figo(df_case_figo, n_boot=30, seed=20261216)
        self.assertIn("External_Test", res_8stg)

        df_all_cens = df_ext_locked.iloc[:15].copy()
        df_all_cens["pfs_time_months"] = 14.0
        df_all_cens["pfs_event"] = 0
        self.assertIsNone(mod.evaluate_cohort(df_all_cens)["oe_ratio_3yr"])
        self.assertTrue(math.isnan(mod.censoring_adjusted_dca_3yr(df_all_cens["pfs_time_months"].to_numpy(), df_all_cens["pfs_event"].to_numpy(), df_all_cens["mspace_risk3y"].to_numpy())["pt_30pct"]["nb_model_km"]))
        self.assertIsNone(mod.evaluate_reclassification_3x3(df_all_cens, n_boot=20)["categorical_nri_3yr"]["total_nri"])
        self.assertIsNone(mod.evaluate_exploratory_baseline_hazard_recalibration(df_all_cens)["recalibration_factor_alpha"])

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

        mod = _load_reproduce_module()
        df_syn = mod.generate_synthetic_cohort_for_selftest(n=300, seed=20261216)
        rep = mod.run_full_reproduction_pipeline(df_syn, n_boot=120, seed=20261216)
        self.assertIn("Pooled_Test", rep["reclassification_15_30"])
        self.assertIn("Pooled_Test", rep["paired_delta_c_index"])
        self.assertIn("Pooled_Test", rep["granular_8stage_figo"])
        ext_cmp = rep["paired_delta_c_index"]["External_Test"]["mSPACE_vs_Clinical"]
        self.assertIn("p_value_holm_primary", ext_cmp)
        expected_wald = round(math.erfc(abs(ext_cmp["delta_a_minus_b"]) / (ext_cmp["delta_se_boot"] * math.sqrt(2.0))), 4)
        self.assertAlmostEqual(ext_cmp["p_value"], expected_wald, delta=0.002)
        self.assertAlmostEqual(rep["exploratory_internal_test_recalibration"]["post_recal_oe_ratio"], 1.0, delta=0.02)


if __name__ == "__main__":
    unittest.main()
