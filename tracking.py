#region Packge Import 
import numpy as np
import matplotlib.pyplot as plt
import trackpy as tp
import pandas as pd
from scipy.optimize import linear_sum_assignment 
from machine_learning_models import kmeans_hsv_grey, kmeans_greyscale
from filterpy.kalman import KalmanFilter
from napari.utils import progress
from matplotlib import gridspec
from convenience_funcs import get_current_slice
from typing import Tuple, Union
#endregion 

#region Kmeans Video
def kmeans_video(video, n_clusters: int=2, gauss_sigma: int=1, init: str='k-means++',
                     max_iter: int=300, algorithm: str='lloyd', isolate: bool=False):
    segmented_frames = []
    centroids_list = []

    for frame in progress(video, desc="Segmenting Frames"):#video: #progress
       labels, centers = kmeans_greyscale(frame, n_clusters=n_clusters, gauss_sigma=gauss_sigma, init=init,
                                          max_iter=max_iter,algorithm=algorithm, isolate=isolate)
       segmented_frames.append(labels)
       centroids_list.append(centers)

    return segmented_frames, centroids_list
#endregion 

#region Hungarian Labeling
def hungarian_labeling(segmented, centers, ref_centers):
    cost_matrix = np.abs(centers.reshape(-1, 1) - ref_centers.reshape(1, -1))
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    mapping = dict(zip(row_ind, col_ind))
    out = np.zeros_like(segmented)

    for old, new in mapping.items():
        out[segmented == old] = new

    return out

def hungarian_video_labeling(segment_list, centroids, ref_center):
    relabeled_segments = []

    for seg, ctrs in zip(segment_list, centroids):
        relabled = hungarian_labeling(seg, ctrs, ref_center)
        relabeled_segments.append(relabled)

    return relabeled_segments
#endregion

#region Locate Single Features
def assert_odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1

def locate_single_feat(video, diameter: Union[int, Tuple[int, int]] = 11, invert: bool=False, 
                       viewer=None, minmass: int=5, maxsize: int=10,
                       smooth_size: float=0.0, threshold: float=0.0, percentile: float=0.0,
                       topn: int=0, preprocess: bool=False, max_iter: int=1):
    if isinstance(diameter, int):
        diameter = (assert_odd(diameter), assert_odd(diameter))
    elif isinstance(diameter, tuple) and len(diameter) == 2:
        diameter = (assert_odd(diameter[0]), assert_odd(diameter[1]))
    else:
        raise ValueError(f"Invalid diameter format: {diameter}. Must be single Integer or tuple of Integers") 
    
    frame = get_current_slice(video, viewer=viewer)

    f = tp.locate(frame, diameter=diameter, invert=invert, minmass=minmass, 
                  maxsize=maxsize, smoothing_size=smooth_size,
                  threshold=threshold, percentile=percentile, topn=topn, preprocess=preprocess,
                  max_iterations=max_iter) 

    print(f"Detected feature attributes: {f.head()}")

    tp.subpx_bias(f)
    #Get current figure 
    fig = plt.gcf() 
    fig.suptitle("Subpixel Bias of Sample Frame")
    fig.supxlabel("Decimal Value of Position(s)")
    fig.supylabel("Bias[px]")
    plt.show()
    #If subpixel accuracy is good, this should be flat
    #If it depressed in the middle, try using a larger value for feature diameter

    fig = plt.figure(figsize=(10, 5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[2, 1])

    #Left plot - Annotated Frame
    ax0 = fig.add_subplot(gs[0])
    tp.annotate(f, frame, ax=ax0)
    ax0.set_title("Annotated Sample Frame")
    ax0.set_xlabel("X[px]")
    ax0.set_ylabel("Y[px]")

    #Right plot - Histogram of Mass
    ax1 = fig.add_subplot(gs[1])
    ax1.hist(f['mass'], bins=20, edgecolor='black', color='green')
    ax1.set_title("Total Brightness (Mass)")
    ax1.set_xlabel("Mass")
    ax1.set_ylabel("Count")
    plt.tight_layout()
    plt.show()
#endregion

#region Batch Locate 
def batch_locate(video, diameter: Union[int, Tuple[int, int]] = 11, invert: bool=False, 
                 minmass: int=5, maxsize: int=10, separation: int=5, quiet: bool=False, 
                 smooth_size: float=0.0, threshold: float=0.0, percentile: float=0.0,
                 topn: int=0, preprocess: bool=False, max_iter: int=1):
    tp.quiet(quiet)

    if isinstance(diameter, int):
        diameter = (assert_odd(diameter), assert_odd(diameter))
    elif isinstance(diameter, tuple) and len(diameter) == 2:
        diameter = (assert_odd(diameter[0]), assert_odd(diameter[1]))
    else:
        raise ValueError(f"Invalid diameter format: {diameter}. Must be single Integer or tuple of Integers") 

    f = tp.batch(video, diameter=diameter,invert=invert, processes=1, 
                 minmass=minmass, maxsize=maxsize, separation=separation, smoothing_size=smooth_size,
                 max_iterations=max_iter, threshold=threshold, percentile=percentile, topn=topn,
                 preprocess=preprocess) 

    return f
#endregion

#region Link to Trajectories 
def link_to_traj(features, search_range: int=5, memory: int=3, is_volume: bool=False):
    t = tp.link_df(features, search_range=search_range, memory=memory)
    print(t.head)

    if is_volume: 
        t['z'] = t['frame'] 
        t['t'] = t['frame']
        print(t.head)
    #Plot 1: Mass vs Size
    fig1, ax1 = plt.subplots()
    tp.mass_size(t.groupby('particle').mean(), ax=ax1)
    fig1.suptitle("Mass vs Size")
    fig1.tight_layout()
    fig1.show()

    #Plot 2: Trajectories
    if not is_volume: #Plot does not show volume tracking well so no need to display with volumes
        fig2, ax2 = plt.subplots()
        tp.plot_traj(t, ax=ax2)
        fig2.suptitle("Original Trajectories")
        fig2.tight_layout()
        fig2.show()

    return t
#endregion 

#region Filter Trajectories 
def filter_trajs(trajectories, threshold: int=25, is_volume: bool=False):
    ft = tp.filter_stubs(trajectories, threshold=threshold) #threshold is number of points? frames?
    # Compare the number of particles in the unfiltered and filtered data.
    print('Before:', trajectories['particle'].nunique())
    print('After:', ft['particle'].nunique())

    #Plot 1: Mass vs Size
    fig1, ax1 = plt.subplots()
    tp.mass_size(ft.groupby('particle').mean(), ax=ax1)
    fig1.suptitle("Mass vs Size")
    fig1.tight_layout()
    fig1.show()

    #Plot 2: Drift Computation 
    fig2, ax2 = plt.subplots()
    dr = tp.compute_drift(ft)
    dr.plot(ax=ax2)
    fig2.suptitle("Drift over distance")
    fig2.text(0.01, 0.5, "Drift Distance", va='center', rotation='vertical') #alter x
    fig2.tight_layout()
    fig2.show()

    #Plot 3: Trajectories with removed drift
    if not is_volume:
        fig3, ax3 = plt.subplots()
        tm = tp.subtract_drift(ft.copy(), dr) #copy data and subtract
        tp.plot_traj(tm, ax=ax3)
        fig3.suptitle("Filtered Trajectories with Drift Removed")
        fig3.tight_layout()
        fig3.show()
    
    return ft
#endregion 

#region Displacement from Origin 
def plot_mean_displacement(df):
    df = df.sort_values(['particle', 'frame']) #sort by particle ID and frame number

    # Compute displacement from origin for each particle
    displacements = []
    grouped = df.groupby('particle')
    for particle_id, group in grouped:
        x0, y0 = group.iloc[0][['x', 'y']]
        r = np.sqrt((group['x'] - x0)**2 + (group['y'] - y0)**2)
        displacements.append(pd.DataFrame({'frame': group['frame'], 'displacement': r}))

    # Combine all displacements into one DataFrame
    all_displacements = pd.concat(displacements)

    #Compute mean displacement per frame
    mean_disp = all_displacements.groupby('frame')['displacement'].mean()

    #Plot the mean displacement over time
    plt.figure(figsize=(8, 6))
    plt.plot(mean_disp.index, mean_disp.values, marker='o', linestyle='dashed', color='green') #-
    plt.xlabel('Frame Number')
    plt.ylabel('Mean Displacement from Origin')
    plt.title('Average Particle Displacement Over Time')
    plt.grid(True)
    plt.tight_layout()
    plt.show()
#endregion

#region Kalman filter
def kalman(data, dt: float=1.0, uncertainty: int=1000, measurement_uncer: int=5, process_uncer: float=0.1):
    #matplotlib.use('QtAgg')
    kf = KalmanFilter(dim_x=4, dim_z=2)
    #dim_x: state vector with 4 dimensions (x, y, vx, vy) which represent position and velocity
    #dim_y: measurement vector with 2 dimensions (x, y)
    dt = dt # Time step
    # State transition matrix
    # models how the state evolves over time, assuming constant velocity:
    # new position = old position + velocity * time
    kf.F = np.array([[1, 0, dt, 0],
                        [0, 1, 0, dt],
                        [0, 0, 1, 0],
                        [0, 0, 0, 1]])
    # Measurement function H
    # maps internal state (x, y, vx, vy) to observed measurements (x, y)
    kf.H = np.array([[1, 0, 0, 0],
                        [0, 1, 0, 0]])
    # Covariance matrices
    kf.P *= uncertainty # Intial uncertainity where 0 is low and 1000 is high
    kf.R *= measurement_uncer # Measurement noise covariance (how noisy measurements are)
    kf.Q *= process_uncer # Process noise covariance (uncertainity in model)
    # R uncertainity or error in sensor measurement
    # Q uncertainty in model of system dyanmics
    # small R - large Q = higher trust in measurement than model
    # large R - small Q = higher trust in model than measurement
    # Intial state - assumes zero velocity
    x_init, y_init = data.iloc[0][['x', 'y']]
    if data.empty:
        return None

    kf.x = np.array([x_init, y_init, 0, 0])
    # Kalman loop
    # for each row within the dataset, predict the next position and update with actual measurement
    for _, row in data.iterrows():
        measurement = np.array([row['x'], row['y']])
        kf.predict()
        kf.update(measurement)
    # Final prediction
    # makes final prediction for the next potential location of the particle
    kf.predict()
    # Return predictions
    return {'particle': data.iloc[0]['particle'],
            'x_next': kf.x[0],
            'y_next': kf.x[1]}
#endregion