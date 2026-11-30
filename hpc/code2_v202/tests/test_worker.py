"""Adversarial end-to-end worker tests using real decoded xarray timestamps."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gcm_worker as worker


def make_stores(days, values, missing_days=()):
    values = np.asarray(values, dtype=np.float32)
    cells = values.shape[1]
    keep = np.ones(len(days), bool)
    keep[list(missing_days)] = False
    days = days[keep]
    daily = values[keep] + np.float32(273.15)
    hours = np.array([d + pd.Timedelta(hours=int(h)) for d in days for h in range(0,24,3)])
    stores = {}
    for freq, var, data, index in [
        ('3hr', 'tas', np.repeat(daily,8,axis=0), hours),
        ('3hr', 'huss', np.full((len(hours),cells),.01,np.float32), hours),
        ('day', 'tas', daily, days), ('day','tasmin',daily.copy(),days), ('day','tasmax',daily.copy(),days),
    ]:
        key = f'{freq}_historical_{var}'
        stores[key] = xr.Dataset({var:(('time','lat','lon'),data[:,None,:])},
                                coords={'time':index,'lat':[0.],'lon':np.arange(cells)})
    return stores


def run_worker(stores, years, weights=None, longitudes=None):
    nc = stores['day_historical_tas'].sizes['lon']
    lut, lower = worker.build_exact_lut(pd.DataFrame({'t_min':[10.],'t_opt':[20.],'t_max':[30.]}))
    sink = {}
    contexts = [] if weights is None else [dict(name='fixture',cells=np.arange(nc),species=np.array([0]),
                                              unique=np.arange(nc),weights=weights)]
    def read(da, indices, lat, lon, *args, **kwargs):
        return da.values[indices][:,lat,lon]
    with patch.object(worker,'open_zarr_s3',side_effect=lambda fs,key:stores[key]), patch.object(worker,'read_isel_retry',side_effect=read):
        result = worker.process_period(None,{k:k for k in stores},'historical',*years,np.zeros(nc,int),np.arange(nc),
                                       np.zeros(nc),np.zeros(nc) if longitudes is None else np.asarray(longitudes),
                                       np.full((12,nc),101325),np.zeros((12,nc)),lut,lower,
                                       season_context=contexts,exact_sink=sink)
    return result,sink


class WorkerSupportTests(unittest.TestCase):
    def test_common_support_exact_season_and_coverage(self):
        days = pd.date_range('2001-01-01','2001-12-31')
        values = np.full((365,4),10.,np.float32);values[:15]=20
        stores = make_stores(days,values)
        # Finite support differs by source/cell; one cell also fails the 20-day January gate.
        stores['3hr_historical_tas']['tas'].values[15*8:20*8,0,0] = np.nan
        stores['3hr_historical_tas']['tas'].values[::16,0,1] = np.nan
        for key,var in [('day_historical_tas','tas'),('day_historical_tasmin','tasmin'),('day_historical_tasmax','tasmax')]:
            stores[key][var].values[:12,0,3] = np.nan
        stores['3hr_historical_huss']['huss'].values[50*8,0,2] = np.nan
        weights = np.zeros((365,4),np.float32);weights[:15]=1
        result,sink = run_worker(stores,(2001,2001),weights,[120,-120,0,0])
        np.testing.assert_array_equal(sink['annual_count_3hr'],[360,0,365,334])
        for est in ('month','d24_gcm','dmid_gcm','gc3_gcm','gc3m_gcm','pl_gcm'):
            np.testing.assert_array_equal(sink['annual_count_'+est],sink['annual_count_3hr'])
        np.testing.assert_allclose(sink['annual_therm_3hr'],sink['annual_therm_d24_gcm'],equal_nan=True)
        np.testing.assert_allclose(sink['season_fixture_therm_3hr'][[0,2]],1)
        np.testing.assert_array_equal(sink['season_fixture_expected_days'],15)
        self.assertTrue(np.isnan(sink['annual_therm_3hr'][1]).all())
        self.assertTrue(np.isnan(sink['season_fixture_therm_3hr'][3]).all())
        self.assertAlmostEqual(float(sink['annual_therm_3hr'][2,0]),15/365,places=7)
        for est in worker.HYGRO_ESTS:
            np.testing.assert_array_equal(sink['annual_count_'+est],sink['annual_count_3hr_coupled_85'])
        self.assertEqual(sink['annual_count_3hr_coupled_85'][2],364)
        for est in ('d24_loc','gc3_loc','gc3m_loc','pl_loc'):
            np.testing.assert_array_equal(sink['annual_count_'+est],sink['annual_count_3hr_loc'])
        self.assertGreater(result[-1]['n_cell_days_removed_month_gate'],0)

    def test_missing_final_day_preserves_expected_denominator_and_pairs(self):
        days = pd.date_range('2001-01-01','2001-12-31')
        for missing_source in ('both', '3hr_only'):
            with self.subTest(missing_source=missing_source):
                stores = make_stores(days,np.full((365,1),20.))
                for key in list(stores):
                    if key.startswith('3hr_'):
                        stores[key] = stores[key].isel(time=slice(None,-8))
                    elif missing_source == 'both':
                        stores[key] = stores[key].isel(time=slice(None,-1))
                result,sink = run_worker(stores,(2001,2001),np.ones((365,1),np.float32))
                self.assertEqual(int(sink['annual_expected_days']),365)
                self.assertEqual(int(sink['annual_count_3hr'][0]),364)
                self.assertEqual(int(sink['annual_count_d24_gcm'][0]),364)
                self.assertEqual(float(sink['season_fixture_expected_days'][0]),365.)
                self.assertEqual(float(sink['season_fixture_count_3hr'][0]),364.)
                self.assertEqual(result[-1]['n_shared_3hr_and_day_dates'],364)
                for est in ('3hr','month','d24_gcm','gc3_gcm','gc3m_gcm','pl_gcm'):
                    self.assertEqual(int(sink['annual_count_'+est][0]),364)
                    self.assertAlmostEqual(float(sink['annual_therm_'+est][0,0]),1.)

    def test_irregular_slots_rejected(self):
        days = pd.date_range('2001-01-01','2001-12-31')
        stores = make_stores(days,np.full((365,1),20.))
        for key in ['3hr_historical_tas','3hr_historical_huss']:
            times = stores[key].time.values.copy();times[1] = times[0]+np.timedelta64(1,'h')
            stores[key] = stores[key].assign_coords(time=times)
        with self.assertRaisesRegex(ValueError,'Irregular eight-slot'):
            run_worker(stores,(2001,2001))

    def test_duplicate_and_subhour_timestamps_rejected(self):
        days = pd.date_range('2001-01-01','2001-12-31')
        for change, match in [(np.timedelta64(0,'m'),'Duplicate'),(np.timedelta64(30,'m'),'whole hours')]:
            stores = make_stores(days,np.full((365,1),20.))
            key = '3hr_historical_tas'
            times = stores[key].time.values.copy();times[1] = times[0]+change
            stores[key] = stores[key].assign_coords(time=times)
            with self.assertRaisesRegex(ValueError,match):
                run_worker(stores,(2001,2001))

    def test_actual_year_boundary_gap_cannot_make_local_day(self):
        days = pd.date_range('2001-01-01','2002-12-31')
        missing = np.where((days >= '2001-12-27') & (days <= '2001-12-31'))[0]
        stores = make_stores(days,np.full((730,1),20.),missing)
        result,sink = run_worker(stores,(2001,2002),longitudes=[120])
        self.assertEqual(sink['annual_count_3hr'][0],725)
        # Five missing UTC dates, one invalid cross-gap window, one period-edge local day.
        self.assertEqual(sink['annual_count_3hr_loc'][0],723)
        self.assertEqual(result[-1]['n_local_solar_gap_days_masked'],1)

    def test_360_day_native_expected_days_and_january_weights(self):
        days = xr.date_range('2001-01-01',periods=360,freq='D',calendar='360_day',use_cftime=True)
        stores = make_stores(days,np.full((360,1),20.))
        weights = np.zeros((365,1),np.float32);weights[:31]=1
        _,sink = run_worker(stores,(2001,2001),weights)
        self.assertEqual(sink['annual_expected_days'],360)
        self.assertEqual(sink['annual_count_3hr'][0],360)
        self.assertAlmostEqual(sink['season_fixture_expected_days'][0],30)
        self.assertAlmostEqual(sink['season_fixture_count_3hr'][0],30)
        self.assertAlmostEqual(sink['season_fixture_therm_3hr'][0,0],1)

    def test_pl48_convergence_is_a_measured_approximation(self):
        lut,lower = worker.build_exact_lut(pd.DataFrame({'t_min':[11.62],'t_opt':[15.],'t_max':[30.]}))
        diag = dict(gc3m_gcm_clipped_cell_days=0,gc3m_gcm_total_cell_days=0,gc3m_gcm_mean_resid_sum_c=0.,
                    pl_audit_sampled_cell_days=0,pl_audit_abs_48_vs_96_sum=0.,pl_audit_abs_48_vs_96_max=0.,
                    pl_audit_abs_96_vs_192_sum=0.,pl_audit_abs_96_vs_192_max=0.)
        worker._daily_models(lut,lower,np.array([[12.5]]),np.array([[0.]]),np.array([[25.]]),
                             np.ones((1,1),bool),np.array([-30.]),np.array([80.]),diag,audit=True)
        self.assertGreater(diag['pl_audit_abs_48_vs_96_max'],.01)
        analytic = []
        for n in (48,96):
            t = 25*worker.parton_logan_48pt_unit(np.array([-30.]),np.array([80.]),*worker.PL_TEMP_PARAMS,n_points=n).astype(float)
            inside = (t>11.62)&(t<30.)
            rate = np.where(inside, (30.-t)/15.*(np.maximum(t-11.62,0)/3.38)**(3.38/15.),0.)
            analytic.append(float(rate.mean()))
        self.assertAlmostEqual(abs(analytic[0]-analytic[1]),.0149832,places=5)
        self.assertEqual(diag['pl_audit_sampled_cell_days'],1)

    def test_bias_climatology_requires_month_specific_coverage(self):
        days = pd.date_range('2001-01-01','2001-12-31')
        stores = make_stores(days,np.full((365,1),20.))
        stores['day_historical_tas']['tas'].values[1:31] = np.nan
        with patch.object(worker,'open_zarr_s3',return_value=stores['day_historical_tas']), patch.object(worker,'read_isel_retry',side_effect=lambda da,ix,lat,lon,*a:da.values[ix][:,lat,lon]):
            climate=worker.compute_gcm_hist_monthly_t(None,'unused',2001,2001,np.array([0]),np.array([0]))
        self.assertTrue(np.isnan(climate[0,0]))
        np.testing.assert_allclose(climate[1:,0],20)

    def test_cnrm_proleptic_gregorian_vs_gregorian_accepted_and_noleap_rejected(self):
        # Reproduces CNRM-CM6-1 / CNRM-ESM2-1: 3hr is proleptic_gregorian, day is gregorian (1985-2100 identical!)
        d_pg = xr.date_range('2001-01-01', periods=365, freq='D', calendar='proleptic_gregorian', use_cftime=True)
        h_pg = xr.date_range('2001-01-01', periods=365 * 8, freq='3h', calendar='proleptic_gregorian', use_cftime=True)
        d_gr = xr.date_range('2001-01-01', periods=365, freq='D', calendar='gregorian', use_cftime=True)
        daily = np.full((365, 1), 20.0 + 273.15, np.float32)
        stores = {
            '3hr_historical_tas': xr.Dataset({'tas': (('time', 'lat', 'lon'), np.repeat(daily, 8, axis=0)[:, None, :])}, coords={'time': h_pg, 'lat': [0.], 'lon': [0.]}),
            '3hr_historical_huss': xr.Dataset({'huss': (('time', 'lat', 'lon'), np.full((len(h_pg), 1, 1), .01, np.float32))}, coords={'time': h_pg, 'lat': [0.], 'lon': [0.]}),
            'day_historical_tas': xr.Dataset({'tas': (('time', 'lat', 'lon'), daily[:, None, :])}, coords={'time': d_gr, 'lat': [0.], 'lon': [0.]}),
            'day_historical_tasmin': xr.Dataset({'tasmin': (('time', 'lat', 'lon'), daily[:, None, :])}, coords={'time': d_gr, 'lat': [0.], 'lon': [0.]}),
            'day_historical_tasmax': xr.Dataset({'tasmax': (('time', 'lat', 'lon'), daily[:, None, :])}, coords={'time': d_gr, 'lat': [0.], 'lon': [0.]}),
        }
        result, sink = run_worker(stores, (2001, 2001))
        self.assertEqual(int(sink['annual_count_3hr'][0]), 365)
        self.assertEqual(result[-1]['calendar_family'], 'gregorian_modern')

        # Genuine mismatch (noleap day vs proleptic_gregorian 3hr) MUST still raise ValueError!
        d_nl = xr.date_range('2001-01-01', periods=365, freq='D', calendar='noleap', use_cftime=True)
        stores['day_historical_tas'] = xr.Dataset({'tas': (('time', 'lat', 'lon'), daily[:, None, :])}, coords={'time': d_nl, 'lat': [0.], 'lon': [0.]})
        with self.assertRaisesRegex(ValueError, 'calendars differ'):
            run_worker(stores, (2001, 2001))


if __name__ == '__main__':
    unittest.main()
