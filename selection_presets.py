"""Paired final cuts on the same cleaned FLOW xyz hits (cm)."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import cdist

VERSION = 'paired-v1'
MAX_MEAN_CM = 1.5
PRESETS = {
    'A': ('legacy', 'standardized'),
    'B': ('flow', 'standardized'),
    'C': ('legacy', 'distance'),
    'D': ('flow', 'distance'),
}
CANDIDATE = np.dtype(
    [(k, 'i8') for k in ('file_id', 'source_event_row', 'cluster_id', 'n_raw', 'n_clean',
                          'columns', 'rows')] +
    [(k, 'f8', (3,)) for k in ('initial_axis', 'physical_axis', 'standardized_axis', 'span_cm')] +
    [(k, 'f8') for k in ('spread', 'physical_quality', 'standardized_quality',
                          'legacy_cm', 'flow_cm', 'projected_cm', 'mean_cm')] +
    [(k, '?') for k in ('pass_spread', 'pass_clean', 'pass_legacy', 'pass_flow',
                         'pass_standardized', 'pass_distance', *PRESETS)])


def diameter(points):
    xyz = np.asarray(points, dtype=float)
    if len(xyz) > 1000:
        try:
            xyz = xyz[np.sort(ConvexHull(xyz).vertices)]
        except QhullError:
            pass
    # Bound scratch memory even on planar clusters. Resolve ties in input order.
    best = (-1., 0, 0)
    for i in range(0, len(xyz), 1024):
        for j in range(i, len(xyz), 1024):
            distances = cdist(xyz[i:i+1024], xyz[j:j+1024])
            r, c = np.unravel_index(distances.argmax(), distances.shape)
            best = max(best, (distances[r, c], -int(i+r), -int(j+c)))
    length, r, c = best
    return length, xyz[-r], xyz[-c]


def measure(row, points, physical, standardized, legacy, threshold, quality_min):
    axis = physical.components_[0]
    centered = points - physical.mean_
    projection = centered @ axis
    flow = diameter(points)
    row['physical_axis'] = axis
    row['physical_quality'] = physical.explained_variance_ratio_[0]
    row['standardized_quality'], row['standardized_axis'] = standardized
    row['span_cm'] = np.ptp(points, axis=0)
    row['columns'] = len(np.unique(points[:, 2]))
    row['rows'] = len(np.unique(points[:, 1]))
    row['legacy_cm'], row['flow_cm'] = legacy[0], flow[0]
    row['projected_cm'] = np.ptp(projection)
    row['mean_cm'] = np.linalg.norm(centered - projection[:, None]*axis, axis=1).mean()
    row['pass_standardized'] = row['standardized_quality'] > quality_min
    row['pass_distance'] = row['mean_cm'] <= MAX_MEAN_CM
    for name, endpoints in [('legacy', legacy), ('flow', flow)]:
        row['pass_'+name] = endpoints[0] > threshold
    for name, (length, quality) in PRESETS.items():
        row[name] = row['pass_'+length] and row['pass_'+quality]
    return dict(legacy=legacy, flow=flow)
