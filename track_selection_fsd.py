import scipy
import sklearn
from selection_presets import CANDIDATE, VERSION, MAX_MEAN_CM, PRESETS, measure
from efield import track_hits, PCAs, length_track, str2bool
import numpy as np
import h5flow
import argparse
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
import sys
from track_output_hdf5 import TrackOutputWriter

# Selection parameters
pixel_pitch = 0.372
min_size = 90
max_rel_spread = 0.07
max_axis_dist = 3*pixel_pitch
#max_break_dist = 15*pixel_pitch
max_break_dist = 25*pixel_pitch
d = 2 #Distance away from a TPC face
v = 0.973 #Explained variance minimum
DEFAULT_MIN_LENGTH_CM = 29.0

# Initialize PCA
pca = PCA(3)

def run(input_file, output_file, is2x2, min_length_cm=DEFAULT_MIN_LENGTH_CM,
        trigger_policy='legacy', max_events=None, geometry_bounds='legacy',
        dbscan_eps_cm=max_break_dist, max_axis_distance_cm=max_axis_dist, preset='A'):
    length_method, quality_method = PRESETS[preset]
    if not np.isfinite(min_length_cm) or min_length_cm <= 0:
        raise ValueError('min_length_cm must be finite and positive')
    if trigger_policy not in {'legacy', 'none', 'iogroup6'}:
        raise ValueError('Unknown trigger policy')
    if geometry_bounds not in {'legacy', 'metadata'}:
        raise ValueError('Unknown geometry bounds policy')
    if max_events is not None and (isinstance(max_events, bool)
                                   or not isinstance(max_events, (int, np.integer)) or max_events < 1):
        raise ValueError('max_events must be a positive integer or None')
    if not all(np.isfinite(value) and value > 0 for value in (dbscan_eps_cm, max_axis_distance_cm)):
        raise ValueError('Spatial cuts must be finite and positive')
    effective_trigger = ('iogroup6' if is2x2 else 'none') if trigger_policy == 'legacy' else trigger_policy
    clustering = DBSCAN(eps=dbscan_eps_cm, metric='euclidean', min_samples=1)
    settings = dict(preset=preset, selection_version=VERSION, length_method=length_method,
                    quality_method=quality_method, max_mean_cm=MAX_MEAN_CM,
                    length_operator='>', sklearn_version=sklearn.__version__, scipy_version=scipy.__version__,
                    pixel_pitch_cm=pixel_pitch, min_size=min_size,
                    max_relative_spread=max_rel_spread, max_axis_distance_cm=max_axis_distance_cm,
                    dbscan_eps_cm=dbscan_eps_cm, dbscan_min_samples=1,
                    boundary_margin_cm=d, min_quality_standardized=v,
                    min_length_cm=min_length_cm, is2x2=is2x2,
                    trigger_policy=effective_trigger, geometry_bounds=geometry_bounds,
                    max_events=-1 if max_events is None else max_events)
    f_manager = h5flow.data.H5FlowDataManager(input_file, 'r', mpi=False)
    try:
        total_events = len(f_manager['charge/events/data'])
        settings['events_available'] = total_events
        settings['events_requested'] = total_events if max_events is None else min(total_events, max_events)
        with TrackOutputWriter(output_file, input_file, settings) as writer:
            writer.create("candidates/data", CANDIDATE)
            writer.file['candidates/data'].attrs['population'] = (
                'Raw DBSCAN clusters >= min_size. n_clean valid after pass_spread. '
                'Final measurements and decisions valid after pass_clean. Other fields zero-filled.')
            next_track_id = 0
            events = f_manager["charge/events/data"]
            length_of_file = len(f_manager["charge/events/data"])
            #module_bounds = f_manager['geometry_info'].attrs['module_RO_bounds']
            lar_detector_bounds = f_manager['geometry_info'].attrs['lar_detector_bounds']
            print("Bounds!")
            print(is2x2)
            if is2x2 and geometry_bounds == 'legacy':
                x_boundaries = np.array([-63.931, -3.069, 3.069, 63.931])
                y_boundaries = np.array([-42 - 19.8543 - 0.027712, -42 + 103.8543 + 0.027712]) #0.027 term is to account for module 2
                z_boundaries = np.array([-64.3163,  -2.6837, 2.6837, 64.3163 + 0.027712]) #0.027 term is to account for module 2
            else:
                x_boundaries = lar_detector_bounds[:,0]
                y_boundaries = lar_detector_bounds[:,1]
                z_boundaries = lar_detector_bounds[:,2]
            min_boundaries = np.array([x_boundaries[0], y_boundaries[0], z_boundaries[0]])
            max_boundaries = np.array([x_boundaries[-1], y_boundaries[-1], z_boundaries[-1]])
            print(y_boundaries)
            print(min_boundaries)
            print(max_boundaries)
            ev = f_manager["charge/events/data"].shape[0]
            ev = settings['events_requested']
            len_label = 0
            print("Looping through events")
            for i_evt in range(ev):
                selected_tracks = []
                step = i_evt/10
                progress_str = f"Event {i_evt} out of {ev}."
                sys.stdout.write('\r' + progress_str)
                sys.stdout.flush()

                #load dataset, checking for emptiness or bad references
                try:
                    pev = f_manager["charge/events", "charge/calib_prompt_hits", i_evt]
                    if len(pev) == 0:
                        print(f"Skipping event {i_evt} (no hits)")
                        continue
                except IndexError:
                    print(f"Skipping event {i_evt} (invalid reference)")
                    continue
                if effective_trigger == 'iogroup6':
                    trigs = f_manager["charge/events", "charge/ext_trigs", i_evt]
                    if not np.any(np.isin(trigs['iogroup'].data, 6)):
                        continue
                PromptHits_ev = pev[0]
                selected_track_id = np.full(len(PromptHits_ev), -1, dtype=np.int64)
                projected_xyz = np.full((len(PromptHits_ev), 3), np.nan)
                hits = np.column_stack([
                    PromptHits_ev['x'].data,
                    PromptHits_ev['y'].data,
                    PromptHits_ev['z'].data
                ])
                io = PromptHits_ev['io_group'].data
                qin = PromptHits_ev['Q'].data
                t_drift = PromptHits_ev['t_drift'].data
                valid_mask = ~np.isnan(hits).any(axis=1)
                event_hit_index = np.flatnonzero(valid_mask)
                hits = hits[valid_mask]
                qin = qin[valid_mask]
                io = io[valid_mask]
                t_drift = t_drift[valid_mask]

                if len(hits) == 0:
                    continue  # no possible track; avoids DBSCAN on an empty array

                # Cluster hits in the image with DBSCAN
                clust_labels = clustering.fit(hits).labels_
                len_label += len(clust_labels)

                # Loop over the clusters and apply some quality cuts
                candidates = []
                for c in np.unique(clust_labels):
                    # Restrict points to the relevant cluster
                    index = np.where(clust_labels == c)[0]
                    cluster_event_index = event_hit_index[index]
                    points_c = hits[index]
                    q = qin[index]
                    t = t_drift[index]
                    iog = io[index]
                    if len(index) < min_size:
                        continue

                    # If the relative spread of the points w.r.t. the main axis is too large, skip
                    decomp = pca.fit(points_c)
                    axis = decomp.components_[0]
                    var = decomp.explained_variance_
                    rel_spread = np.sqrt((var[1] + var[2])/var[0])
                    row = np.zeros((), dtype=CANDIDATE)
                    candidates.append(row)
                    row['source_event_row'], row['cluster_id'], row['n_raw'] = i_evt, c, len(index)
                    row['initial_axis'], row['spread'] = axis, rel_spread
                    row['pass_spread'] = not (rel_spread > max_rel_spread)
                    if not row['pass_spread']:
                        continue

                    # Project all points on the principal axis, filter out those too far from the main axis
                    cent = np.mean(points_c, axis=0)
                    dists = np.linalg.norm(np.cross(points_c - cent, axis), axis=1)
                    axis_keep = dists < max_axis_distance_cm
                    cluster_event_index = cluster_event_index[axis_keep]
                    points_c = points_c[axis_keep]
                    q = q[dists < max_axis_distance_cm]
                    t = t[dists < max_axis_distance_cm]
                    iog = iog[dists < max_axis_distance_cm]
                    row['n_clean'] = len(points_c)
                    row['pass_clean'] = len(points_c) >= min_size
                    if not row['pass_clean']:
                        continue

                    # PCA fit of line
                    a, p, output = PCAs(points_c)
                    physical = PCA(3).fit(points_c)
                    endpoints = measure(row, points_c, physical, (a.item(), output['v_dir']),
                                        length_track(points_c), min_length_cm, v)
                    if row[preset]:
                        l, start, end = endpoints[length_method]
                        if length_method == 'flow':
                            output['true'] = track_hits(points_c, start, end)
                        physical_var = physical.explained_variance_
                        anode = (min_boundaries[0]-d < np.min(points_c[:,0]) < min_boundaries[0]+d
                                 and max_boundaries[0]-d < np.max(points_c[:,0]) < max_boundaries[0]+d)
                        selected_track_id[cluster_event_index] = next_track_id
                        projected_xyz[cluster_event_index] = np.asarray(output['true'])
                        selected_tracks.append(dict(
                            track_id=next_track_id, source_event_row=i_evt,
                            length_cm=l, start=start, end=end,
                            initial_center_cm=cent, initial_axis_physical=axis,
                            initial_quality_physical=decomp.explained_variance_ratio_[0],
                            initial_relative_spread=rel_spread,
                            pca_dir_standardized=output['v_dir'],
                            pca_quality_standardized=float(np.asarray(a).item()),
                            pca_variance_standardized=float(np.asarray(p).item()),
                            pca_center_physical_cm=physical.mean_,
                            pca_dir_physical=physical.components_[0],
                            pca_quality_physical=physical.explained_variance_ratio_[0],
                            pca_variance_physical_cm2=physical_var,
                            relative_spread_physical=np.sqrt((physical_var[1]+physical_var[2])/physical_var[0]),
                            n_cluster_hits=len(index), n_selected_hits=len(points_c), a2a=anode,
                        ))
                        next_track_id += 1

                if candidates:
                    writer.append('candidates/data', np.asarray(candidates, dtype=CANDIDATE))
                if selected_tracks:
                    writer.append_event(i_evt, PromptHits_ev, selected_track_id, projected_xyz, selected_tracks)
            print('Done!')
    finally:
        close = getattr(f_manager, "close", None)
        if callable(close):
            close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Paired A-D track selection with charge-splitting HDF5 output.')
    parser.add_argument('input_file', type=str, help='input FLOW filename')
    parser.add_argument('output_file', type=str, help='new output HDF5 filename (must not exist)')
    parser.add_argument('is2x2', type=str2bool, help='2x2 (true) or FSD (false)')
    parser.add_argument('--min-length-cm', type=float, default=DEFAULT_MIN_LENGTH_CM,
                        help='Strict minimum track length in cm (default: 29; legacy: 55)')
    parser.add_argument('--trigger-policy', choices=['legacy', 'none', 'iogroup6'], default='legacy',
                        help='legacy requires iogroup 6 only for 2x2; none disables the trigger cut')
    parser.add_argument('--max-events', type=int, help='process the first N input events')
    parser.add_argument('--geometry-bounds', choices=['legacy', 'metadata'], default='legacy')
    parser.add_argument('--dbscan-eps-cm', type=float, default=max_break_dist)
    parser.add_argument('--max-axis-distance-cm', type=float, default=max_axis_dist)
    parser.add_argument('--preset', choices=PRESETS, default='A')
    args = parser.parse_args()
    run(args.input_file, args.output_file, args.is2x2, args.min_length_cm,
        trigger_policy=args.trigger_policy, max_events=args.max_events,
        geometry_bounds=args.geometry_bounds, dbscan_eps_cm=args.dbscan_eps_cm,
        max_axis_distance_cm=args.max_axis_distance_cm, preset=args.preset)
    from sample_inventory import refresh_after_selection
    refresh_after_selection(args.output_file)
