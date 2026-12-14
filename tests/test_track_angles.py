import unittest

import numpy as np

from analysis.track_angles import angles


class TrackAngles(unittest.TestCase):
    def test_flow_mapping_and_pole(self):
        a = angles(np.eye(3))
        np.testing.assert_allclose(a['drift_z'], [0, 90, 90])
        np.testing.assert_allclose(a['pixel_x'], [90, 90, 0])
        np.testing.assert_allclose(a['azimuth'], [np.nan, 90, 0])

    def test_reversing_axis_and_scaling_leave_angles_unchanged(self):
        v = np.array([[1, 1, 1], [1, -1, 1], [0, 0, -1]])
        a = angles(v)
        np.testing.assert_allclose(a['azimuth'], [45, 135, 0])
        np.testing.assert_allclose(a['pixel_x'][0], np.degrees(np.arccos(1/np.sqrt(3))))
        for name, values in angles(-3*v).items():
            np.testing.assert_allclose(values, a[name])

    def test_invalid_directions(self):
        for axis in [[0,0,0], [0,np.nan,1]]:
            with self.assertRaises(ValueError):
                angles([axis])
