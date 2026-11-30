"""Small offline run through actual worker.main, analyzer.main, and collection.

Only remote climate/pressure access and the 30-year period length are substituted.
The file schemas, crop/land mapping, daily calculations, output writing, analysis,
and collector are production functions. This is not a full Ceres execution.
"""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import cftime
import numpy as np
import pandas as pd
import xarray as xr

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
import gcm_worker as worker
import code2_control as control


class OfflinePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix='dj201_integration_')
        cls.root = Path(cls.temp.name)
        cls.run_dir = cls.root / 'runs' / 'synthetic'
        for child in ('inputs', 'prepared_data', 'gcm_outputs', 'analysis'):
            (cls.run_dir / child).mkdir(parents=True)
        cls.log = io.StringIO()
        ar = np.array([90, 90, 90, 90]); ac = np.array([180, 181, 182, 210])
        lat = np.arange(-89.5, 90.0); lon = np.arange(-179.5, 180.0)
        ncell = len(ar)
        crops = tuple(control.CROPGRIDS_TARGETS)
        frame = pd.DataFrame({
            'species_clean': ['Synthetic_curve_A', 'Synthetic_curve_B'],
            't_min': [10., 5.], 't_opt': [20., 21.], 't_max': [30., 35.],
            'crops_matched': [';'.join(crops)] * 2, 'process': ['IN', 'SG'],
            'is_cliff_lt3c': [0, 0], 'iconic_disease_label': ['synthetic', ''],
        })
        frame.to_csv(cls.run_dir / 'inputs' / 'curated_51_pathogens_v2.csv', index=False)
        pd.DataFrame({'site_id': ['offline_site'], 'req_lat': [0.5], 'req_lon': [0.5]}).to_csv(
            cls.run_dir / 'inputs' / 'heldout_36_sites.csv', index=False)
        crop = {'lat_1deg': lat, 'lon_1deg': lon}
        total = np.zeros((180, 360), np.float32)
        for name in crops:
            area = np.zeros_like(total); area[ar, ac] = [100, 200, 300, 400]
            crop['ha_' + name] = area; total += area
        crop['total_10crops_ha'] = total
        prep = cls.run_dir / 'prepared_data'
        cp = prep / 'cropgrids_1deg_10crops_v201.npz'; np.savez_compressed(cp, **crop)
        specs = [dict(name='wheat_wwh_rf', crop='wheat', kind='calendar_alternative', calendar_codes=['wwh_rf'], weight_key='w_wwh_rf'),
                 dict(name='wheat_union', crop='wheat', kind='calendar_envelope', calendar_codes=['wwh_rf'], weight_key='w_wheat_union'),
                 dict(name='coffee_annual', crop='coffee', kind='perennial_annual', calendar_codes=[], weight_key='w_coffee_annual')]
        jan = np.zeros((365, ncell), np.float16); jan[:15] = 1
        union = jan.copy(); union[90:120] = 1
        calp = prep / 'ggcmi_1deg_daily_calendars_v201.npz'
        np.savez_compressed(calp, act_r=ar, act_c=ac, w_wwh_rf=jan, w_wheat_union=union,
                            w_coffee_annual=np.ones_like(jan))
        calm = calp.with_suffix('.json'); control.save_json(calm, {'scenario_specs': specs})
        era = dict(act_r=ar, act_c=ac, era5_clim_t_mon=np.full((12, ncell), 15., np.float32),
                   era5_annual_valid_days=np.full(ncell, 365), era5_annual_expected_days=np.array(365))
        for gate in ('85', 'ramp'):
            era['era5_ann_coupled_' + gate] = np.full((ncell, 2), .1, np.float32)
            era['era5_ann_decoupled_' + gate] = np.full((ncell, 2), .1, np.float32)
        ep = prep / 'era5_1deg_1985_2014_benchmark_v201.npz'; np.savez_compressed(ep, **era)
        control.save_json(cls.run_dir / 'prepare_status.json', dict(status='READY', cropgrids_npz=str(cp),
            ggcmi_daily_npz=str(calp), ggcmi_daily_meta=str(calm), era5_npz=str(ep)))

        dates = [cftime.DatetimeNoLeap(2001, 1, 1) + __import__('datetime').timedelta(days=i) for i in range(365)]
        hours = [d + __import__('datetime').timedelta(hours=int(h)) for d in dates for h in range(0, 24, 3)]
        cls.datasets = {}
        stores = {}
        coords_day = dict(time=dates, lat=[.5], lon=lon[ac])
        coords_3h = dict(time=hours, lat=[.5], lon=lon[ac])
        for exp, warming in [('historical', 0.), ('ssp245', 1.), ('ssp585', 2.)]:
            temp = np.full((365, ncell), 10., np.float32)
            temp[:15, 0] = 20.
            temp[:, 1] = np.where(np.arange(365) % 2 == 0, 20., 10.)
            temp[:, 2] = temp[:, 1]
            temp[:, 3] = 18.
            temp += warming
            subdaily = np.repeat(temp, 8, axis=0) + np.float32(273.15)
            subdaily[np.repeat(np.arange(365) % 2 == 0, 8), 2] = np.nan
            subdaily[np.repeat(np.isin(np.arange(365), [160, 162, 164, 166, 168]), 8), 1] = np.nan
            for freq, var, values, coords in [
                ('3hr', 'tas', subdaily, coords_3h),
                ('3hr', 'huss', np.full_like(subdaily, .02), coords_3h),
                ('day', 'tas', temp + np.float32(273.15), coords_day),
                ('day', 'tasmin', temp + np.float32(273.15), coords_day),
                ('day', 'tasmax', temp + np.float32(273.15), coords_day),
            ]:
                key = f'{freq}_{exp}_{var}'; stores[key] = key
                cls.datasets[key] = xr.Dataset({var: (('time', 'lat', 'lon'), values[:, None, :])}, coords=coords)
        cls.datasets['land'] = xr.Dataset({'sftlf': (('lat', 'lon'), np.full((1, ncell), 100.))}, coords={'lat': [.5], 'lon': lon[ac]})
        gcms = [dict(source_id=f'synthetic_{i}', member_id='r1', modeling_center=f'center_{i}',
                     stores=stores, sftlf_zstore='land', ps_amon_stores={e: 'pressure' for e in ('historical', 'ssp245', 'ssp585')}) for i in range(3)]
        control.save_json(cls.run_dir / 'inputs' / 'gcm_manifest.json', {'gcms': gcms})
        periods = [('hist', 'historical', 2001, 2001), ('ssp245', 'ssp245', 2001, 2001), ('ssp585', 'ssp585', 2001, 2001)]
        with contextlib.redirect_stdout(cls.log), patch.object(worker, 'PERIODS', periods), \
             patch.object(worker, 'open_zarr_s3', side_effect=lambda fs, key: cls.datasets[key]), \
             patch.object(worker.s3fs, 'S3FileSystem', return_value=None), \
             patch.object(worker, 'compute_gcm_hist_monthly_t', return_value=np.full((12, ncell), 15., np.float32)), \
             patch.object(worker, 'load_native_amon_ps', return_value=np.full((12, ncell), 101325., np.float32)):
            for task in range(3):
                with patch.object(sys, 'argv', ['gcm_worker.py', '--project-root', str(cls.root), '--run-dir', str(cls.run_dir), '--task-index', str(task)]):
                    worker.main()
        frozen, _ = control.freeze_package(PACKAGE, cls.run_dir)
        control.save_json(cls.run_dir / 'run_metadata.json', dict(n_gcms=3, run_id='synthetic', package_dir=str(frozen)))
        result = subprocess.run([sys.executable, str(PACKAGE / 'analyze_global.py'), '--project-root', str(cls.root), '--run-dir', str(cls.run_dir)],
                                capture_output=True, text=True, timeout=180)
        cls.log.write(result.stdout); cls.log.write(result.stderr)
        if result.returncode:
            raise AssertionError('Production analyzer failed on worker outputs:\n' + result.stdout + result.stderr)
        with contextlib.redirect_stdout(cls.log):
            control.cmd_collect(SimpleNamespace(project_root=str(cls.root), run_dir=str(cls.run_dir)))
        with np.load(cls.run_dir / 'gcm_outputs' / 'task_00_global_1deg_12mo.npz', allow_pickle=False) as saved:
            cls.saved = {k: saved[k] for k in saved.files}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_worker_schema_and_identical_daily_support(self):
        out = self.saved
        np.testing.assert_array_equal(out['annual_hist_count_3hr'], out['annual_hist_count_d24_gcm'])
        np.testing.assert_array_equal(out['annual_hist_count_3hr'], [365, 360, 0, 365])
        np.testing.assert_allclose(out['annual_hist_therm_3hr'], out['annual_hist_therm_d24_gcm'], atol=1e-7, equal_nan=True)

    def test_exact_season_differs_from_monthly_approximation(self):
        self.assertAlmostEqual(float(self.saved['season_hist_wheat_wwh_rf_therm_3hr'][0, 0]), 1.)
        self.assertAlmostEqual(float(self.saved['crop_hist_therm_3hr'][0, 0, 0]), 15 / 31, places=6)
        self.assertAlmostEqual(float(self.saved['annual_hist_therm_3hr'][0, 0]), 15 / 365, places=7)

    def test_missing_cells_remain_unavailable_through_maps(self):
        self.assertTrue(np.isnan(self.saved['annual_hist_therm_3hr'][2]).all())
        with np.load(self.run_dir / 'analysis' / 'global_maps_1deg_v2.npz') as maps:
            for key in maps.files:
                if key.endswith(('_hist_bias', '_delta_mae', '_reversal_pct')) and '_loc_' not in key:
                    self.assertTrue(np.isnan(maps[key][2]), key)

    def test_table_map_metric_and_denominator_agree(self):
        frame = pd.read_csv(self.run_dir / 'analysis' / 'global_estimator_rollup_v2.csv')
        row = frame[(frame.crop_scope == 'all_10_crops') & (frame.cal_mode == 'raw_gcm') &
                    (frame.ssp == 'ssp585') & (frame.estimator == 'month')].iloc[0]
        with np.load(self.run_dir / 'analysis' / 'global_maps_1deg_v2.npz') as maps:
            prefix = 'raw_gcm_ssp585_annual_composite_month_'
            weights = maps[prefix + 'eligible_ha']; value = maps[prefix + 'delta_mae']
            valid = np.isfinite(value) & (weights > 0)
            metric = np.sum(value[valid] * weights[valid]) / np.sum(weights[valid])
        self.assertAlmostEqual(float(row.aw_ens_delta_mae), float(metric), places=6)
        self.assertAlmostEqual(float(row.aw_ens_delta_mae_denominator_ha), float(weights[valid].sum()), places=5)

    def test_calendar_alternatives_never_enter_global_area_rollup(self):
        global_frame = pd.read_csv(self.run_dir / 'analysis' / 'global_estimator_rollup_v2.csv')
        self.assertEqual(set(global_frame.season_mode), {'annual_exact'})
        crops = pd.read_csv(self.run_dir / 'analysis' / 'per_crop_thermal_summary_v2.csv')
        self.assertTrue({'wheat_wwh_rf', 'wheat_union', 'coffee_annual'}.issubset(set(crops.scenario)))

    def test_complete_collection_preserves_executed_sources(self):
        summary = json.loads((self.run_dir / 'collect_summary.json').read_text())
        self.assertEqual(summary['overall_status'], 'COMPLETE')
        self.assertEqual(summary['gcms_done'], '3/3')
        self.assertTrue((self.run_dir / 'analysis' / 'GLOBAL_CMIP6_CODE2_SUMMARY.xlsx').is_file())
        with zipfile.ZipFile(self.root / 'exports' / 'DIURNAL_JENSEN_CODE2_CERES_REVIEW_synthetic.zip') as package:
            self.assertIsNone(package.testzip())
            self.assertIn('package/calendar_utils.py', package.namelist())
            self.assertEqual(package.read('package/gcm_worker.py'), (PACKAGE / 'gcm_worker.py').read_bytes())


if __name__ == '__main__':
    unittest.main(verbosity=2)
