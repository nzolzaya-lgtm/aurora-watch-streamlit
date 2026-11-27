"""Data-interpretation regressions; fixtures here are test inputs, not live readings."""
import json
from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app


class FeedTests(unittest.TestCase):
    def test_both_noaa_record_formats(self):
        table = [['time_tag', 'kp', 'observed'], ['2026-11-27T09:00:00', '4.67', 'observed']]
        objects = [{'time_tag': '2026-11-27T09:00:00', 'kp': 4.67, 'observed': 'observed'}]
        pd.testing.assert_frame_equal(app.normalize_kp(table), app.normalize_kp(objects), check_dtype=False)

    def test_latest_primary_not_last_input_row(self):
        raw = [
            {'time_tag': '2026-11-27T12:02:00', 'proton_speed': 520, 'active': True, 'source': 'SOLAR1', 'overall_quality': 0},
            {'time_tag': '2026-11-27T12:03:00', 'proton_speed': 900, 'active': False, 'source': 'ACE', 'overall_quality': 0},
            {'time_tag': '2026-11-27T12:00:00', 'proton_speed': 410, 'active': True, 'source': 'SOLAR1', 'overall_quality': 0},
        ]
        row = app.latest_sample(app.normalize_solar(raw, 'wind'), 'proton_speed', pd.Timestamp('2026-11-27T12:05:00Z'))
        self.assertEqual(row.proton_speed, 520)
        self.assertEqual(row.source, 'SOLAR1')

    def test_bad_quality_does_not_become_latest(self):
        raw = [
            {'time_tag': '2026-11-27T12:00:00', 'bz_gsm': -4, 'active': True, 'overall_quality': 0},
            {'time_tag': '2026-11-27T12:01:00', 'bz_gsm': 999, 'active': True, 'overall_quality': 1},
        ]
        frame = app.normalize_solar(raw, 'mag')
        self.assertTrue(pd.isna(frame.iloc[-1].bz_gsm))
        self.assertEqual(app.latest_sample(frame, 'bz_gsm', pd.Timestamp('2026-11-27T12:02:00Z')).bz_gsm, -4)

    def test_unavailable_readings_stay_unavailable(self):
        for frame, column in [(app.normalize_kp(None), 'kp'), (app.normalize_solar(None, 'wind'), 'proton_speed'),
                              (app.normalize_solar(None, 'mag'), 'bz_gsm'), (app.normalize_xray(None), 'flux')]:
            self.assertIsNone(app.latest_sample(frame, column))
        self.assertIsNone(app.local_aurora(app.normalize_aurora(None), 47.9, 106.9))

    def test_predicted_kp_is_not_a_current_measurement(self):
        frame = app.normalize_kp([
            {'time_tag': '2026-11-27T09:00:00', 'kp': 2, 'observed': 'observed'},
            {'time_tag': '2026-11-27T12:00:00', 'kp': 8, 'observed': 'predicted'},
        ])
        actual = frame[frame.observed.isin(['observed', 'estimated'])]
        self.assertEqual(app.latest_sample(actual, 'kp', pd.Timestamp('2026-11-27T12:30:00Z')).kp, 2)

    def test_xray_uses_long_channel_and_rejects_contamination(self):
        frame = app.normalize_xray([
            {'time_tag': '2026-11-27T12:00:00Z', 'energy': '0.05-0.4nm', 'flux': 1e-3},
            {'time_tag': '2026-11-27T12:00:00Z', 'energy': '0.1-0.8nm', 'flux': 1e-6},
            {'time_tag': '2026-11-27T12:01:00Z', 'energy': '0.1-0.8nm', 'flux': 1e-4, 'electron_contaminaton': True},
        ])
        self.assertEqual(len(frame), 2)
        self.assertEqual(app.flux_class(frame.iloc[0].flux), 'C1.0')
        self.assertTrue(pd.isna(frame.iloc[-1].flux))

    def test_flux_class_boundaries_and_invalid_values(self):
        for value, label in [(1e-8, 'A1.0'), (1e-7, 'B1.0'), (1e-6, 'C1.0'), (1e-5, 'M1.0'), (1e-4, 'X1.0'), (2.3e-4, 'X2.3')]:
            self.assertEqual(app.flux_class(value), label)
        for value in [None, 0, -1, float('nan')]:
            self.assertEqual(app.flux_class(value), 'Unavailable')

    def test_hour_change_has_time_tolerance(self):
        frame = app.normalize_solar([
            {'time_tag': '2026-11-27T11:00:00Z', 'proton_speed': 400},
            {'time_tag': '2026-11-27T12:00:00Z', 'proton_speed': 450},
        ], 'wind')
        sample = frame.iloc[-1]
        self.assertEqual(app.hour_change(frame, 'proton_speed', sample), 50)
        frame.loc[0, 'time'] = pd.Timestamp('2026-11-27T10:40:00Z')
        self.assertIsNone(app.hour_change(frame, 'proton_speed', sample))

    def test_missing_minutes_are_chart_gaps(self):
        frame = app.normalize_solar([
            {'time_tag': '2026-11-27T12:00:00Z', 'proton_speed': 400},
            {'time_tag': '2026-11-27T12:02:00Z', 'proton_speed': 450},
        ], 'wind')
        trace = app.minute_trace(frame, 'proton_speed', pd.Timestamp('2026-11-27T12:00:00Z'), pd.Timestamp('2026-11-27T12:02:00Z'))
        self.assertEqual(len(trace), 3)
        self.assertTrue(pd.isna(trace.iloc[1].proton_speed))

    def test_dateline_wrap_and_local_grid_value(self):
        frame = app.normalize_aurora({'coordinates': [[359, 60, 70], [0, 60, 30], [180, -60, 40]]})
        result = app.local_aurora(frame, 60, -1)
        self.assertEqual(result['prob'], 70)
        self.assertAlmostEqual(result['cell_distance_km'], 0)
        self.assertEqual(result['oval_distance_km'], 0)

    def test_no_matching_oval_is_not_zero_distance(self):
        frame = app.normalize_aurora({'coordinates': [[106, 48, 0], [107, 48, 1]]})
        result = app.local_aurora(frame, 47.9, 106.9)
        self.assertIsNone(result['oval_distance_km'])

    def test_map_threshold_only_filters_display(self):
        frame = app.normalize_aurora({'coordinates': [[0, 65, 5], [1, 65, 20], [2, 65, 80]]})
        deck = json.loads(app.aurora_deck(frame, 48, 107, 30, 'Northern oval').to_json())
        self.assertEqual(len(deck['layers'][0]['data']), 1)
        self.assertEqual(len(frame), 3)

    def test_unknown_noaa_scales_are_not_zero(self):
        self.assertEqual(app.current_scale(None, 'G'), (None, 'Not reported'))
        self.assertEqual(app.current_scale({'0': {'G': {'Scale': '0', 'Text': 'none'}}}, 'G'), ('0', 'none'))

    def test_globe_uses_source_values_and_location(self):
        frame = app.normalize_aurora({'coordinates': [[0, 65, 5], [1, 65, 20], [2, -65, 80]]})
        figure = app.aurora_globe(frame, 48, 107, 10, 'Northern oval')
        self.assertEqual(list(figure.data[0].customdata), [20])
        self.assertEqual(list(figure.data[1].lat), [48])
        self.assertEqual(figure.layout.geo.projection.type, 'orthographic')

    def test_xray_thresholds_and_labels_use_correct_log_axis(self):
        frame = app.normalize_xray(None)
        figure = app.telemetry_chart(frame, app.normalize_solar(None, 'wind'), app.normalize_solar(None, 'mag'), 6)
        annotations = {item.text:item.y for item in figure.layout.annotations if item.text in ('M1', 'X1')}
        self.assertEqual(annotations, {'M1': -5, 'X1': -4})
        self.assertEqual([shape.y0 for shape in figure.layout.shapes[:2]], [1e-5, 1e-4])

    def test_weather_forecast_time_and_missing_coverage(self):
        data = {'hourly': {'time': ['2026-11-27T12:00', '2026-11-27T13:00'], 'cloud_cover': [20, 80], 'is_day': [1, 0]}}
        result = app.weather_at(data, pd.Timestamp('2026-11-27T12:55:00Z'))
        self.assertEqual(result['cloud_cover'], 80)
        self.assertFalse(result['is_day'])
        self.assertIsNone(app.weather_at(data, pd.Timestamp('2026-11-28T12:00:00Z')))


if __name__ == '__main__':
    unittest.main()
