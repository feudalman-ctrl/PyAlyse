#region Package Import
import napari 
import matplotlib
import h5py
import os 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cupy as cp
import scipy.ndimage as ndi
from napari.layers import Image, Labels 
from napari.viewer import Viewer
from magicgui import magicgui
from convenience_funcs import convert2grey, get_current_slice, check_lif_image, split_video
from skimage.filters import threshold_isodata, threshold_otsu, threshold_li, threshold_minimum, threshold_triangle, threshold_mean, threshold_yen, threshold_sauvola, threshold_niblack, try_all_threshold
from qtpy.QtWidgets import QApplication, QTabWidget, QWidget, QVBoxLayout, QAction, QTableWidget, QTableWidgetItem, QPushButton
from machine_learning_models import gaussian_models, kmeans_hsv_grey, randextraforest, convert2grey_video, gradient_boost
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from scipy.ndimage import binary_fill_holes
from skimage.filters import threshold_otsu, threshold_multiotsu
from skimage.measure import label, regionprops_table
from skimage.feature import canny
from skimage.color import rgb2gray, rgb2hsv, gray2rgb
from pathlib import Path
from skimage.morphology import remove_small_objects, dilation, erosion, disk, ball
from aicsimageio import AICSImage
from tracking import kmeans_video, hungarian_video_labeling, locate_single_feat, batch_locate, link_to_traj, filter_trajs, plot_mean_displacement, kalman
from pre_processing import video_denoising, nl_denoise, roll_ball, bilat_denoise, wavelet_denoise, tv_denoising, white_hat, black_hat
#endregion 

#region Scientific Symbols
area_symbol = '\u03BC' + 'm' + '\u00b2'
micrometer_symbol = '\u03BC' + 'm'
#endregion 

#region Set Matplot Backend
matplotlib.use('QtAgg') #Set for Napari GUI package 
#endregion

#region GUI Functions
#Toggle Visability of Widgets
def toggle_tab_group(first_widget, widget_list):
    visible = not first_widget.isVisible()
    for dock in widget_list:
        dock.setVisible(visible)
#Tabify Widgets
def tabify_dock_widgets(widget_list):
    qt_window = viewer.window._qt_window

    previous_dock = widget_list[0]

    for current_dock in widget_list[1:]:
        qt_window.tabifyDockWidget(previous_dock, current_dock)
        previous_dock = current_dock
#Control widget groups using the last two functions and assign a list of widgets, 
#the first of those widgets and assign a name for the group  
def control_tab_group(first_widget, widget_list, menu_name):
    tabify_dock_widgets(widget_list)

    toggle_action = QAction("Toggle Widget Group", viewer.window._qt_window)    
    toggle_action.triggered.connect(lambda: toggle_tab_group(first_widget, widget_list))

    menu_bar = viewer.window._qt_window.menuBar()
    tools_menu = menu_bar.addMenu(menu_name)
    tools_menu.addAction(toggle_action)
#Toggle Indivdual Widgets
def control_each_widget(widget_list, menu_name):
    menu_bar = viewer.window._qt_window.menuBar()
    tools_menu = menu_bar.addMenu(menu_name)

    for dock_widget in widget_list:
        widget_name = dock_widget.name 
        toggle_action = QAction(f"Toggle {widget_name}", viewer.window._qt_window)
        
        toggle_action.triggered.connect(lambda checked, dw=dock_widget: dw.setVisible(not dw.isVisible()))
    
        tools_menu.addAction(toggle_action)
#Ensure GPU data compatible
def ensure_numpy(image_data):
    if isinstance(image_data, cp.ndarray):
        image_data = cp.asnumpy(image_data)
    return np.asarray(image_data)
#endregion

#region Start Viewer
viewer = napari.Viewer()
#endregion 

#region Test Data
#from skimage.io import imread 
#from skimage.data import coins
#test_image = imread(r"C:\Users\ba24981\Documents\Datasets\video frames\frame0.png")
#print(f"Dims of test image: {test_image.shape}")
#viewer.add_image(test_image, name="Test Image")

#coin_image = coins()
#print(f"Dims of coin image: {coin_image.shape}")
#viewer.add_image(coin_image, name="Coin Image")

#test_video_rgb = imread(r"C:\Users\ba24981\OneDrive - University of Bristol\Documents\Datasets\cell fission fushion video.mov")
#print(f"Dims of RGB test video: {test_video_rgb.shape}")
#print(test_video_rgb.shape, test_video_rgb.dtype, test_video_rgb.min(), test_video_rgb.max())
#viewer.add_image(test_video_rgb, name="Test Video", rgb=True)

#test_vol_label = imread(r"C:\Users\ba24981\OneDrive - University of Bristol\Documents\Rhabdomere_Joke.tif")
#print(f"Test Volume Shape: {test_vol_label.shape}")
#viewer.add_labels(test_vol_label)
#endregion

#region Core Dock
#region Label Generation 
@magicgui(
    call_button="Generate Labels",
    auto_call=False,
    layer={'label': 'Image', 'choices': lambda w: 
           [layer for layer in viewer.layers if isinstance(layer, Image)]}
)
def label_generation_widget(layer=None):
    if layer is None:
        return 
    
    shape = layer.data.shape
    
    if len(shape) > 3:
        raise ValueError("Error - Greyscale Input Required")
    
    label_shape = np.zeros(shape, dtype=np.int8)

    global train_labels
    train_labels = viewer.add_labels(label_shape, name=f"Training Labels: {layer}")

core_dock_a=viewer.window.add_dock_widget(label_generation_widget, name="Generate Training Labels",
                                            add_vertical_stretch=True, area='left')
core_dock_a.setVisible(False)
#endregion 

#region Measure Temporal Intensity
@magicgui(
    call_button="Measure Temporal Intensity",
    auto_call=False,
    video={'label': 'Video', 'choices': lambda w: 
           [layer for layer in viewer.layers if isinstance(layer, Image)]}
)
def temp_intense_widget(video=None):
    if video is None:
        return

    video_data = video.data    
    video = convert2grey_video(video_data, verbose=False)

    intensity_means = [ndi.mean(frame) for frame in video]

    plt.plot(intensity_means, color='green')
    plt.grid(True)
    plt.xlabel("Frame Number")   
    plt.ylabel("Mean Temporal Intensity")
    plt.title("Temporal Pixel Intensity")
    plt.show()

core_dock_b=viewer.window.add_dock_widget(temp_intense_widget, add_vertical_stretch=True, 
                                            name="Measure Temporal Intensity", area='left')
core_dock_b.setVisible(False)
#endregion 

#region Deep Learning Save
@magicgui(
    call_button="Save Image with Training Labels",
    auto_call=False,
    image={'label': 'Image', 'choices': lambda w: 
           [layer for layer in viewer.layers if isinstance(layer, Image)]},
    labels={'label': 'Select Labels Layer'},
    filepath={'label': 'Directory', 'mode': 'd'},
    filename={'label': 'File Name'}
)
def labelling_widget(labels: napari.layers.Labels, image=None, 
                     filepath: Path=Path(), filename: str=""):
    if image is None or labels is None:
        return

    image = image.data
    manual_annotations = labels.data

    path = os.path.join(filepath, filename)
    save_path = path + '.h5'

    with h5py.File(save_path, 'w') as f:
        f.create_dataset('image', data=image)
        f.create_dataset('labels', data=manual_annotations)

    if not labels.name.endswith(" (saved)"):
        labels.name += " (saved)"

core_dock_c=viewer.window.add_dock_widget(labelling_widget, add_vertical_stretch=True, 
                                            name="Save Training Labels", area='left')
core_dock_c.setVisible(False)

labelling_widget.filepath.tooltip="File location where you want to save training data"
labelling_widget.filename.tooltip="Name of training data file"
#endregion 

#region Still Image Intensity 
@magicgui(
    call_button="Measure Image Intensity",
    auto_call=False,
    image={'label': 'Image', 'choices': lambda w: 
           [layer for layer in viewer.layers if isinstance(layer, Image)]}
)
def intense_widget(image=None):
    if image is None:
        return 
    
    image_data = get_current_slice(image.data, viewer)
    
    grey_img = convert2grey(image_data)

    plt.hist(grey_img.ravel(), bins=256, color='gray')
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Pixel Count")
    plt.title("Distribution of Pixel Intensities")
    plt.show()

core_dock_d = viewer.window.add_dock_widget(intense_widget, add_vertical_stretch=True,
                                            name="Measure Intensity of Image", area='left')
core_dock_d.setVisible(False)
#endregion 

#region Thresholding
#region Try All Thresholds 
@magicgui(
    call_button="Try All Thresholds",
    auto_call=False,
    layer={'label':'Image', 'choices': lambda w: 
        [layer for layer in viewer.layers if isinstance(layer, Image)]}
)
def try_thresh_widget(layer=None):
    if layer is None:
        return 
    
    image_data = get_current_slice(layer.data, viewer)

    grey_img = convert2grey(image_data)

    fig, ax = try_all_threshold(grey_img, figsize=(10, 6), verbose=True)
    plt.show()

core_dock_e = viewer.window.add_dock_widget(try_thresh_widget, name="Try All Thresholds", 
                                              add_vertical_stretch=True, area='left')
core_dock_e.setVisible(False)
#endregion 

#region Apply Thresholds
@magicgui(
    call_button="Perform Thresholding",
    auto_call=False,
    layer={'label':'Image', 'choices': lambda w: 
        [layer for layer in viewer.layers if isinstance(layer, Image)]},
    algorithm={'label':'Algorithm', 'choices': ['', 'Otsu', 'Isodata', 'Niblack', 'Sauvola', 
                                                'Mean', 'Yen', 'Li', 'Minimum', 'Triangle']},
    invert={'label': 'Invert Image'}
)
def threshold_widget(layer=None, algorithm: str='', invert: bool=False):
    if layer is None:
        return 
    
    image_data = get_current_slice(layer.data, viewer)

    if invert:
        image_data = np.invert(image_data)

    grey_img = convert2grey(image_data)

    thresh_algorithms = {
    'Otsu': threshold_otsu,
    'Isodata': threshold_isodata,
    'Mean': threshold_mean,
    'Triangle': threshold_triangle,
    'Minimum': threshold_minimum,
    'Li': threshold_li,
    'Yen': threshold_yen,
    'Sauvola': threshold_sauvola,
    'Niblack': threshold_niblack
    }

    if algorithm in thresh_algorithms:
        thresh_func = thresh_algorithms[algorithm] 
        thresh = thresh_func(grey_img)
        binary_img = grey_img > thresh
        
    viewer.add_image(binary_img, name=f"Binarised Image ({algorithm})", colormap='gray')

core_dock_f = viewer.window.add_dock_widget(threshold_widget, add_vertical_stretch=True, 
                                              name="Apply Threshold", area='left')
core_dock_f.setVisible(False)

threshold_widget.algorithm.tooltip="Algorithm used for thresholding"
threshold_widget.invert.tooltip="Invert the input layers colourspace, this can be useful when you want to change\nwhich parts of the image are 1 or 0 after thresholding"
#endregion 

#region Multi-Otsu
@magicgui(
    call_button="Threshold By Classes",
    auto_call=False,
    layer={'label': 'Image', 'choices': lambda w: 
        [layer for layer in viewer.layers if isinstance(layer, Image)]},
    classes={'label': 'Classes', 'min': 3, 'max': 10}
) 
def multi_otsu_widget(layer=None, classes: int=3):
    if layer is None:
        return 
    
    image_data = get_current_slice(layer.data, viewer)

    image = convert2grey(image_data)

    thresholds = threshold_multiotsu(image, classes=classes)
    regions = np.digitize(image, bins=thresholds)

    viewer.add_labels(regions, name="Otsu-Segmentation")

core_dock_g =viewer.window.add_dock_widget(multi_otsu_widget, add_vertical_stretch=True,
                                             name="Multi-Otsu", area='left')
core_dock_g.setVisible(False)

multi_otsu_widget.classes.tooltip="Number of classes to split image into using Multi-Otsu"
#endregion

#region Filter Data
@magicgui(
    call_button="Filter Output",
    auto_call=False,
    layer={'label': 'Image', 'choices': lambda w: viewer.layers},
    min_size={'label': 'Minimum Size', 'min': 0, 'max': 2500},
    volume={'label': 'Volumetric Data'},
    connectivity={'label': 'Level of Connectivity', 'choices': 
                  ['None', 'Edges Only', 'Diagonals & Edges'], 'visible': True},
    connectivity_3d={'label': 'Level of 3D Connectivity', 'choices': 
                     ['None', 'Faces Only', 'Faces & Edges', 'Faces, Edges & Corners'], 
                     'visible': False},
    morpho_close={'label': 'Perform Morphological Closing'},
    morpho_open={'label': 'Perform Morphological Opening'},
    order={'label': 'Order of Operations', 'choices': ['---', 'Open-Close', 'Close-Open'], 
           'visible': False},
    isolate_labels={'label': 'Isolate Specific Labels'},
    selected_labels={'label': 'Selected Labels', 'min': 1, 'max': 10, 'visible': False},
    dilate={'label': 'Use Dilation'},
    erode={'label': 'Use Erosion'},
    morph_disk={'label': 'Size of Effect', 'min': 0, 'max': 10}
)
def filter_result_widget(layer=None, min_size: int=50, volume: bool=False, 
                         morph_disk: int=0, dilate: bool=False, erode: bool=False,
                         connectivity: str="None", connectivity_3d: str="None",
                         morpho_close: bool=False, morpho_open: bool=False, 
                         order: str="---", isolate_labels: bool=False,
                         selected_labels: int=2):
    if layer is None:
        return 
    
    image = layer.data
    if image.ndim >= 3 and volume is False:
        image = convert2grey(image)
    # Connectivity 2D #
    # 1 = 4-connect | 2 = 8-connect (edges, edges + diagonals)
    connect_choice = {
        'None': 0,
        'Edges Only': 1,
        'Diagonals & Edges': 2
    }
    # Connectivity 3D #
    # 1 = 6-connect | 2 = 18-connect | 3 = 26-connect (face, face + edges, face + edges + corners) 
    connect_3d_choice = {
        'None': 0,
        'Faces Only': 1,
        'Faces & Edges': 2,
        'Faces, Edges & Corners': 3
    }
    
    if morph_disk > 0:
        size = ball(morph_disk) if volume else disk(morph_disk) #Ball for volumes as 3D
    else:
        size = None  #No effect if size is 0

    if isolate_labels:
        image = np.where(image == selected_labels, selected_labels, 0)
        #add error if no exist
    if volume:
        if connectivity_3d in connect_3d_choice:
            connection = connect_3d_choice[connectivity_3d]
    else:     
        if connectivity in connect_choice:
            connection = connect_choice[connectivity]
    
    if erode and dilate:
        raise RuntimeError("Error: both dilation and erosion have been selected use morphological open/close")  
    elif dilate:
        dilate = dilation(image, size)
        labels = label(dilate, connectivity=connection)
    elif erode:
        erode = erosion(image, size)
        labels = label(erode, connectivity=connection)

    if morpho_open and morpho_close:
        assert dilate is False and erode is False
        if order == 'Open-Close':
            erode_a = erosion(image, size)
            dilate_a = dilation(erode_a, size)

            dilate_b = dilation(dilate_a, size)
            erode_b = erosion(dilate_b, size)

            labels = label(erode_b, connectivity=connection)
        elif order == 'Close-Open':
            dilate_a = dilation(image, size)
            erode_a = erosion(dilate_a, size)

            erode_b = erosion(erode_a, size)
            dilate_b = dilation(erode_b, size)

            labels = label(dilate_b, connectivity=connection)
    elif morpho_open:
        assert dilate is False and erode is False
        erode = erosion(image, size)
        dilate = dilation(erode, size)

        labels = label(dilate, connectivity=connection)
    elif morpho_close:
        assert dilate is False and erode is False
        dilate = dilation(image, size)
        erode = erosion(dilate, size)

        labels = label(erode, connectivity=connection)
    else:
        labels = label(image, connectivity=connection)
    
    larger_objects = remove_small_objects(labels, min_size=min_size, connectivity=connection)
    smaller_objects = labels ^ larger_objects

    viewer.add_labels(smaller_objects, name="Smaller Filtered Objects")
    viewer.add_labels(larger_objects, name="Larger Filtered Objects")

def update_visibility():
    open_selected = filter_result_widget.morpho_open.value
    close_selected = filter_result_widget.morpho_close.value
    isolate_selected = filter_result_widget.isolate_labels.value

    filter_result_widget.order.visible = open_selected and close_selected

    filter_result_widget.selected_labels.visible = isolate_selected

filter_result_widget.morpho_open.changed.connect(lambda e: update_visibility())
filter_result_widget.morpho_close.changed.connect(lambda e: update_visibility())
filter_result_widget.isolate_labels.changed.connect(lambda e: update_visibility())

def toggle_connectivity_fields(event_or_value):
    show = event_or_value.value if hasattr(event_or_value, 'value') else event_or_value
    filter_result_widget.connectivity_3d.visible = show
    filter_result_widget.connectivity.visible = not show

filter_result_widget.volume.changed.connect(toggle_connectivity_fields)

core_dock_h = viewer.window.add_dock_widget(filter_result_widget, name="Filter Results",
                                               add_vertical_stretch=True, area='right')
core_dock_h.setVisible(False)

filter_result_widget.min_size.tooltip="Minimum size of a feature to be considered a larger feature"
filter_result_widget.volume.tooltip="Where or not the input is volumetric"
filter_result_widget.connectivity.tooltip="How connected features are to be considered one object and therefore fall under the minimum size threshold.\n# Connectivity 2D # # 1 = 4-connect | 2 = 8-connect (edges, edges + diagonals) #"
filter_result_widget.connectivity_3d.tooltip="How connected features are to be considered one object (in 3D space) # Connectivity 3D # # 1 = 6-connect | 2 = 18-connect | 3 = 26-connect (face, face + edges, face + edges + corners) #"
filter_result_widget.morpho_close.tooltip="Perform morphological closing"
filter_result_widget.morpho_open.tooltip="Perform morphological opening"
filter_result_widget.isolate_labels.tooltip="Isolate specific labels to only perform filtering on that group"
filter_result_widget.order.tooltip="If both morphological opening and closing have been selected, select the order in which they occur.\nClose -> Open = fill holes and removes noise (loss of thin structures).\nOpen -> Close = removes noise and then holes (preserve connectivity)"
filter_result_widget.selected_labels.tooltip="Select which label group to isolate.\nIf using binary data, recommend using label group 1"
#endregion

#region Top-Hat filters
@magicgui(
    call_button="Run Tophat",
    auto_call=False,
    image={'label': 'Image', 'choices': lambda w: viewer.layers},
    disk_size={'label': 'Disk Size', 'min': 1, 'max': 10},
    hat_choice={'label': 'TopHat Algorithm', 'choices': ['---', 'Black', 'White']}
)
def tophat_widget(image=None, disk_size: int=1, hat_choice: str='---'):
    if image is None:
        return
    
    image_data = get_current_slice(image.data, viewer)

    if hat_choice == 'White':
        hat_removed = white_hat(layer=image_data, disk_size=disk_size)
    elif hat_choice == 'Black': 
        hat_removed = black_hat(layer=image_data, disk_size=disk_size)

    viewer.add_image(hat_removed, name=f"{hat_choice} Top Hat Processed Image")

core_dock_i = viewer.window.add_dock_widget(tophat_widget, add_vertical_stretch=True, 
                                            name="Top-Hat Transformation", area='right')
core_dock_i.setVisible(False)

tophat_widget.disk_size.tooltip="Size of morphological disk used to determine what is included or excluded"
tophat_widget.hat_choice.tooltip="Choice either black or white tophat. The former highlights dark holes and the latter small bright spots"
#endregion 

#region Video Splitter
@magicgui(
    call_button="Split Video",
    auto_call=False,
    open_path={'label': 'Video File'}
)
def split_video_widget(viewer: Viewer=None, open_path: Path=Path()):
    if not open_path.exists() or viewer is None:
        print("Invalid path or viewer not available")
        return

    video = AICSImage(open_path)

    left_frames, right_frames = split_video(video=video, viewer=viewer)

    viewer.add_image(left_frames)
    viewer.add_image(right_frames)

core_dock_j = viewer.window.add_dock_widget(split_video_widget, add_vertical_stretch=True, 
                                            name="Split Video", area='left')
core_dock_j.setVisible(False)
#endregion

#region Convert Video to Grey
@magicgui(
    call_button="Convert to Grey",
    auto_call=False,
    video={'label': 'Video', 'choices': lambda w:
           [layer for layer in viewer.layers if isinstance(layer, Image)]}
)
def convert_video_widget(video=None, viewer=viewer):
    if video is None:
        return
    
    video_data = video.data

    frames = [convert2grey_video(frame, verbose=False) for frame in video_data]
    grey_video = np.stack(frames)

    viewer.add_image(grey_video, name=f"Greyscale {video}", colormap='gray')

core_dock_k = viewer.window.add_dock_widget(convert_video_widget, name="Greyscale Video Conversion", 
                                            add_vertical_stretch=True, area='right')
core_dock_k.setVisible(False)
#endregion

#region Convert Image to Grey
@magicgui(
    call_button="Convert to Greyscale",
    auto_call=False,
    image={'label': 'Image', 'choices': lambda w:
           [layer for layer in viewer.layers if isinstance(layer, Image)]}
)
def convert_image_widget(image=None, viewer=viewer):
    if image is None:
        return 
    
    image_data = get_current_slice(image.data, viewer)
    
    grey_img = convert2grey(image_data)

    viewer.add_image(grey_img, name=f"Greyscale {image}", colormap='gray')

core_dock_l = viewer.window.add_dock_widget(convert_image_widget, name="Greyscale Image Conversion",
                                            add_vertical_stretch=True, area='right')
core_dock_l.setVisible(False)
#endregion 

#region Volume Sectioning 
@magicgui(
    call_button="Section Volume Along Z",
    auto_call=False,
    layer={'label': 'Image', 'choices': lambda w: viewer.layers},
    z_start={'label': 'Z Start', 'widget_type': 'SpinBox', 'min': 0, 'max': 0},
    z_end={'label': 'Z End', 'widget_type': 'SpinBox', 'min': 0, 'max': 0}
)
def sectioning_widget(layer=None, z_start: int=0, z_end: int=0):
    if layer is None:
        return 

    image = layer.data

    if image.ndim < 3:
        raise ValueError("Must Have At Least 3 Dims To be Volume!")

    subsection = image[z_start:z_end]

    viewer.add_image(subsection, name=f"Subsection: {z_start}-{z_end}")

core_dock_m = viewer.window.add_dock_widget(sectioning_widget, name="Volume Section Control",
                                            add_vertical_stretch=True, area='right')
core_dock_m.setVisible(False)

sectioning_widget.layer.tooltip = "Input layer to split into subsections"
sectioning_widget.z_start.tooltip = "Start point of new subsection"
sectioning_widget.z_end.tooltip = "End point of new subsection"

@sectioning_widget.layer.changed.connect
def update_z_limits(layer):
    if layer is None:
        return 
    
    z_dim = layer.data.shape[0]
    sectioning_widget.z_start.max = z_dim - 1
    sectioning_widget.z_end.max = z_dim - 1
    sectioning_widget.z_end.value = z_dim - 1 #Zero base so subtract from final value 
#endregion 

#region ROI Control
@magicgui(
    call_button="Select ROI",
    auto_call=False,
    layer={'label': 'Input', 'choices': lambda w: viewer.layers},
    x_start={'label': 'Start of X-Axis Range', 'min': 0, 'max': 0},
    x_end={'label': 'End of X-Axis Range', 'min': 0, 'max': 0},
    y_start={'label': 'Start of Y-Axis Range', 'min': 0, 'max': 0},
    y_end={'label': 'End of Y-Axis Range', 'min': 0, 'max': 0}
)
def roi_control(layer=None, x_start: int=0, x_end: int=0, y_start: int=0, y_end: int=0):
    if layer is None:
        return
    
    layer_data = layer.data

    roi = layer_data[y_start:y_end, x_start:x_end]

    viewer.add_image(roi, name=f"ROI X:{x_start,x_end}, Y:{y_start,y_end}")
    
core_dock_n = viewer.window.add_dock_widget(roi_control, name="ROI Control",
                                            add_vertical_stretch=True, area='right')
core_dock_n.setVisible(False)

roi_control.x_start.tooltip="The start value of X-axis values you want to isolate"
roi_control.x_end.tooltip="The end value of X-axis values you want to isolate"
roi_control.y_start.tooltip="The start value of Y-axis values you want to isolate"
roi_control.y_end.tooltip="The end value of Y-axis values you want to isolate"

@roi_control.layer.changed.connect
def update_axis_limits(layer):
    if layer is None:
        return 
    
    y_dim, x_dim = layer.data.shape[:2] #Final two values (Y + X)

    #Update X
    roi_control.x_start.max = x_dim - 1
    roi_control.x_end.max = x_dim + 1
    roi_control.x_end.value = x_dim - 1
    #Update Y
    roi_control.y_start.max = y_dim - 1
    roi_control.y_end.max = y_dim - 1
    roi_control.y_end.value = y_dim - 1
#endregion 

#region Hue Display 
@magicgui(
    call_button="Display image Hue",
    auto_call=False,
    image={'label': 'Image', 'choices': lambda w: 
           [layer for layer in viewer.layers if isinstance(layer, Image)]}
)
def display_hue_widget(image=None):
    if image is None:
        return

    image_data = image.data

    if image_data.ndim == 3:
        print("Image is RGB, converting to HSV")
        hsv = rgb2hsv(image_data)

        hue = hsv[:,:,0]

        plt.imshow(hue, cmap='hsv')
        plt.colorbar()
        plt.xlabel("X[px]")
        plt.ylabel("Y[px]")
        plt.show()

        viewer.add_image(hue, name=f"{image.name} Hue Channel", colormap='hsv')

    elif image_data.ndim == 2:
        print("Image is gray, cannot apply HSV")
        return 
        
core_dock_o = viewer.window.add_dock_widget(display_hue_widget, name="Display Image in HSV",
                              add_vertical_stretch=True, area='right')
core_dock_o.setVisible(False)
#endregion 

#region Hue Isolation 
def isolate_hue_values(image, lower_limit: float=0.0,
                       upper_limit: float=0.0, col_name: str=""):
    #image = np.array(layer.data)
    #image_copy = layer.copy()
    if image.ndim == 3:
        print("Image is RGB, converting to HSV")
        hsv_img = rgb2hsv(image)

        lower_mask = hsv_img[:,:,0] > lower_limit
        upper_mask = hsv_img[:,:,0] < upper_limit

        mask = lower_mask * upper_mask

        image[mask] = image[mask]

        plt.imshow(mask)
        if col_name:
            plt.title(f"{col_name} Mask")
        else:
            plt.title("Displaying Chosen Mask")
        plt.ylabel("Y[px]")
        plt.xlabel("X[px]")
        plt.colorbar()
        plt.show()

        return mask

    elif image.ndim == 2:
        print("Image is gray, cannot apply HSV")
        return
    
@magicgui(
    call_button="Isolate Hue Range",
    auto_call=False,
    image={'label': 'Image', 'choices': lambda w: viewer.layers},
    lower_limit={'label': 'Lower Hue Value', 'min': 0.0, 'max': 0.5},
    upper_limit={'label': 'Upper Hue Value', 'min': 0.0, 'max': 1.0},
    col_name={'label': 'Name of Colour'}
)
def hue_iso_widget(image=None, lower_limit: float=0.0,
                    upper_limit: float=1.0, col_name: str=""):
    if image is None:
        return
    
    image_data = image.data

    isolate_hue = isolate_hue_values(image=image_data, lower_limit=lower_limit, 
                                     upper_limit=upper_limit, col_name=col_name)
    
    viewer.add_labels(isolate_hue, name="Isolated Hue Values")

core_dock_p = viewer.window.add_dock_widget(hue_iso_widget, add_vertical_stretch=True, 
                              name="Isolate Hue Range", area='right')
core_dock_p.setVisible(False)

hue_iso_widget.lower_limit.tooltip="The lower limit of the hue range you want to isolate"
hue_iso_widget.upper_limit.tooltip="The upper limit of the hue range you want to isolate"
hue_iso_widget.col_name.tooltip="Optional name for the values isolated if the colour they relate to in RGB is known"
#endregion 

#Add Core Dock Widgets to Menu Bar
core_widgets = [core_dock_a, core_dock_b, core_dock_c, core_dock_d, core_dock_e, core_dock_f, core_dock_g, core_dock_h, core_dock_i, core_dock_j, core_dock_k, core_dock_l, core_dock_m, core_dock_n, core_dock_o, core_dock_p]
control_each_widget(core_widgets, 'Core Tools')
#endregion 

#region Machine Learning Segmentation
#region Gaussian Models
@magicgui(
    call_button="Segment via GMM",
    auto_call=False,
    is_bayes={'label': 'Switch to Bayesian'},
    layer={'label': 'Image', 'choices': lambda w: 
        [layer for layer in viewer.layers if isinstance(layer, Image)]},
    n_components={'label': 'Number of Components','min':2, 'max':15},
    init={'label':'Model','choices':['kmeans','k-means++','random']},
    max_iter={'label':'Maximum Iterations','min':100,'max':1000},
    tol={'label':'Tolerance','min':1e-9, 'max':1e-1},
    covariance_type={'label':'Covariance Type','choices':['full', 'tied', 'diag','spherical']}
)
def gaussian_mixture_widget(layer=None, viewer=viewer, n_components: int=2, init: str='kmeans', 
                            max_iter: int = 100, tol: float = 1e-3, 
                            covariance_type: str = 'full', is_bayes: bool=False):
    if layer is None:
        return 
    
    segmented_img = gaussian_models(layer, n_components=n_components, init=init, max_iter=max_iter,
                                    tol=tol, covariance_type=covariance_type, is_bayes=is_bayes)
    
    if not is_bayes:
        viewer.add_image(segmented_img, name="Gaussian Segmentation", colormap="viridis")
    else: 
        viewer.add_image(segmented_img, name="Bayes-Gauss Sementation", colormap="viridis")

dock_machine_a = viewer.window.add_dock_widget(gaussian_mixture_widget, add_vertical_stretch=True, 
                                               name="Gaussian Mixture Models", area='right')
dock_machine_a.setVisible(False)

gaussian_mixture_widget.n_components.tooltip="Number of components to split input into"
gaussian_mixture_widget.init.tooltip="What algorithm to use in GMM segmentation"
gaussian_mixture_widget.max_iter.tooltip="The maximum number of iterations the model should perform\n(helps to improve accuracy the higher the number)"
gaussian_mixture_widget.tol.tooltip="Convergence threshold of model, stopping the model early if improvement isn't enough.\nSmaller = higher precision but longer training times. Larger = lower precision but fatser training"
gaussian_mixture_widget.covariance_type.tooltip="Permitted shape of gaussian component's covariance matrices, thereby controlling flexability.\nFull: flexible, each component has its own matrix.\nTied: less flexible, all share same matrix shape.\nDiag: faster, assumes features have no correlation. Each component has diagonal matrix.\nSpherical: each component has variance value, simple and fast but not flexible."
gaussian_mixture_widget.is_bayes.tooltip="Switch to Bayes GMM - automatically turns off uneeded components via Dirichlet Prcoess priors, preventing overfitting"

#region Find Optimum K
@magicgui(
    call_button="Find Optimum K",
    auto_call=False,
    k_range_max={'label': 'Maximum Value of K', 'min': 2, 'max':15}, 
    layer = {'label': 'Image', 'choices': lambda w: 
             [layer for layer in viewer.layers if isinstance(layer, Image)]}
)
def find_k_widget(layer=None, k_range_max: int=2):
    if layer is None:
        return

    image = get_current_slice(layer.data, viewer)
 
    grey = convert2grey(image)
    #Remove noise via PCA
    pca = PCA(n_components=2) 
    X_pca = pca.fit_transform(grey)

    wcss = []
    sil_score = []
    k_range = range(2, k_range_max)

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=0)
        labels = kmeans.fit_predict(X_pca)

        wcss.append(kmeans.inertia_)

        sil_score.append(silhouette_score(X_pca, labels))

   
    plt.figure(figsize=(12,5))
    #Plot 1: Elbow
    plt.subplot(1,2,1)
    plt.plot(k_range, wcss, 'bo-')
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Within Cluster Sum of Squares")
    plt.title("Elbow Method")
    plt.grid(True)
    #Plot 2: Silhouette Score
    plt.subplot(1,2,2)
    plt.plot(k_range, sil_score, 'ro-')
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Method")
    plt.show()
    
dock_machine_b = viewer.window.add_dock_widget(find_k_widget, add_vertical_stretch=True, 
                                               name="Find Optimum K", area='right')
dock_machine_b.setVisible(False)

find_k_widget.k_range_max.tooltip="Maximum number of clusters to segmentation"
#endregion

#region Kmeans 
@magicgui(
    call_button="Segment",
    auto_call=False,
    layer={'label': 'Image', 'choices': lambda w: 
        [layer for layer in viewer.layers if isinstance(layer, Image)]},
    n_clusters={'label': 'Number of Clusters', 'min':2, 'max':15},
    init={'label': 'Init', 'choices': ['k-means++', 'random']},
    max_iter={'label':'Maximum Number of Iterations', 'min':100, 'max':1000},
    algorithm={'label': 'Algorithm', 'choices': ['lloyd','elkan']},
    gauss_sigma={'label': "\u03C3 level", 'min':0.0, 'max':10.0, 'step':0.5},
    isolate={'label': 'Isolate layers'},
    colourspace={'label':'Image Colourspace', 'choices':['HSV', 'Greyscale']},
    channel_combo={'label':'HSV combination', 'choices':['hs', 'sv', 'hv'], 'visible': False}
)
def kmeans_widget(layer=None, viewer=viewer, colourspace:str='Greyscale', 
                  channel_combo: str='hv', n_clusters:int=2, init:str='k-means++', 
                  max_iter:int=100, algorithm:str='lloyd', gauss_sigma:float=1.0, 
                  isolate:bool=False):
    if layer is None:
        return 
    
    label_image, isolated_clusters = kmeans_hsv_grey(layer, n_clusters=n_clusters, init=init,
                                                max_iter=max_iter, algorithm=algorithm, gauss_sigma=gauss_sigma,
                                                viewer=viewer, isolate=isolate, channel_combo=channel_combo, colourspace=colourspace)

    viewer.add_image(label_image, name=f"Kmeans Using ({n_clusters} Clusters)", colormap='viridis')

    if isolate:
        for i, cluster_mask in enumerate(isolated_clusters):
            viewer.add_labels(cluster_mask, name=f"Cluster {i + 1}")

dock_machine_c = viewer.window.add_dock_widget(kmeans_widget, add_vertical_stretch=True, 
                                               name="Kmeans models", area='right')
dock_machine_c.setVisible(False)

def toggle_channel_combo(new_value):
    kmeans_widget.channel_combo.visible = (new_value == "HSV")

kmeans_widget.colourspace.changed.connect(toggle_channel_combo)

kmeans_widget.colourspace.tooltip="Colourspace used during segmentation"
kmeans_widget.n_clusters.tooltip="Number of clusters used in kmeans segmentation"
kmeans_widget.init.tooltip="Control how algorithm intialises parameters before iterative optimisation"
kmeans_widget.max_iter.tooltip="Maximum number of iterations the model will perform for optimisation"
kmeans_widget.channel_combo.tooltip="Combination of HSV values that will be used in segmentation"
kmeans_widget.algorithm.tooltip="Underlying solver/computational method used in kmeans"
kmeans_widget.isolate.tooltip="Isolate segmented clusters into discrete labels layers"
kmeans_widget.gauss_sigma.tooltip="Strength of Gaussian filter used - can help with reducing noise"
#endregion 

#region RandomForest
@magicgui(
    call_button="Run Forest",
    auto_call=False,
    layer={'label': 'Image', 'choices': lambda w: 
           [layer for layer in viewer.layers if isinstance(layer, Image)]},
    annotation={'label': 'Training Labels', 'choices': lambda w: 
                [layer for layer in viewer.layers if isinstance(layer, Labels)]},
    max_depth={'label': 'Max Tree Depth', 'min': 1, 'max': 15},
    sigma_level={'label': '\u03C3 Level', 'min': 1, 'max': 10},
    n_estimators={'label': 'Number of Estimators', 'min': 100, 'max': 1000},
    algorithm={'label': 'Model Choice', 'choices': ['---', 'RandomForest', 'ExtraTrees']},
    is_vid_vol={'label': 'Is Video or Volume'}
)
def refc_widget(layer=None, annotation=None, max_depth: int=2, 
                sigma_level: int=1, n_estimators: int=300, 
                algorithm: str="---", is_vid_vol: bool=False):
    if layer is None:
        return 
    
    image = layer.data
    #No need to pull .data from annotations as a function within forest func does this
    segmented_image = randextraforest(image=image, annotation=annotation, max_depth=max_depth, 
                                      sigma_level=sigma_level, is_vid_vol=is_vid_vol, 
                                      n_estimators=n_estimators, algorithm=algorithm)
    
    viewer.add_labels(segmented_image, name=f"{algorithm} Segmented Image")

dock_machine_d = viewer.window.add_dock_widget(refc_widget, add_vertical_stretch=True,
                                               name="Forest Classifier", area='right')
dock_machine_d.setVisible(False)

refc_widget.max_depth.tooltip="Maximum depth that forest model is allowed to reach before cutting off"
refc_widget.sigma_level.tooltip="Strength of gaussian blur"
refc_widget.is_vid_vol.tooltip="Whether the input has a linear dimension (i.e. volumetric or time series)"
refc_widget.n_estimators.tooltip="The number of estimators used in prediction"
refc_widget.algorithm.tooltip="Underlying solver/computational method used in forest model"
#endregion

#region Gradient Boosting
@magicgui(
    call_button="Run Boost",
    auto_call=False,
    layer={'label': 'Image', 'choices': lambda w: 
           [layer for layer in viewer.layers if isinstance(layer, Image)]},
    annotation={'label': 'Training Labels', 'choices': lambda w: 
                [layer for layer in viewer.layers if isinstance(layer, Labels)]},
    max_depth={'label': 'Max Tree Depth', 'min': 1, 'max': 15},
    sigma_level={'label': '\u03C3 Level', 'min': 1, 'max': 10},
    is_vid_vol={'label': 'Is Video or Volume'}
)
def gradient_boost_widget(layer=None, annotation=None, max_depth: int=2, 
                          sigma_level: int=1, is_vid_vol: bool=False):
    if layer is None:
        return 
    
    image = ensure_numpy(layer.data)

    segmented_img = gradient_boost(image=image, annotation=annotation, max_depth=max_depth, 
                                     sigma_level=sigma_level, is_vid_vol=is_vid_vol)
    
    viewer.add_labels(segmented_img, name="Gradient Segmented Image")

dock_machine_e = viewer.window.add_dock_widget(gradient_boost_widget, add_vertical_stretch=True,
                                               name="Gradient Boost Classifier", area='right')
dock_machine_e.setVisible(False)

gradient_boost_widget.max_depth.tooltip="Maximum depth of trees before stopped"
gradient_boost_widget.sigma_level.tooltip="Strength of gaussian blur"
gradient_boost_widget.is_vid_vol.tooltip="Whether or not the input data has a linear dimension (i.e. temporal or volumetric)"
#endregion 

#region Kmeans Video 
@magicgui(
    call_button="Convert video",
    auto_call=False,
    video={'label': 'Video', 'choices': lambda w:
           [layer for layer in viewer.layers if isinstance(layer, Image)]},
    gauss_sigma={'label': '\u03C3 level', 'min': 0.1, 'max': 5.0, 'step': 0.1},
    n_clusters={'label':'Number of Clusters','min': 2, 'max': 10},
    init = {'label':'Init','choices': ['k-means++', 'random']},
    max_iter = {'label': 'Maximum Iterations', 'min': 100, 'max': 1000},
    algorithm = {'label':'Algorithm', 'choices': ['lloyd', 'elkan']},
    isolate = {'label': 'Isolate Layers'}
)
def kmeans_video_widget(video=None, n_clusters:int=2, init:str='k-means++',max_iter:int=100, 
                        algorithm:str='lloyd', gauss_sigma:float=1.0, isolate:bool=False): 
    if video is None:
        return
    
    video_data = video.data

    segmented_frames, centroids_list = kmeans_video(video_data, n_clusters=n_clusters, gauss_sigma=gauss_sigma, max_iter=max_iter,
                                           init=init, algorithm=algorithm, isolate=isolate)
    ref_center = centroids_list[0] #Ground truth

    relabelled_frames  = hungarian_video_labeling(segmented_frames, centroids_list, ref_center)

    stacked_frames = np.stack(relabelled_frames)

    viewer.add_image(stacked_frames, name=f"Segmented & Relabelled video using {n_clusters}", colormap='jet')

    if isolate:
        iso_clus = []

        for frame in relabelled_frames:
            clusters = [(frame == i).astype(np.uint8) for i in range(n_clusters)]
            iso_clus.append(clusters)

        clusters_over_time = list(zip(*iso_clus)) #Shape:(n_clusters, n_frames)

        #Stack each cluster mask into 3D array (frames, height, width)
        cluster_videos = [np.stack(cluster_masks) for cluster_masks in clusters_over_time]

        #Add each cluster as a separate label layer to the viewer
        for i, cluster_stack in enumerate(cluster_videos):
            viewer.add_labels(cluster_stack, name=f"Cluster {i + 1}")

dock_machine_f = viewer.window.add_dock_widget(kmeans_video_widget, name="KMeans Video", 
                                               add_vertical_stretch=True, area='right')
dock_machine_f.setVisible(False)

kmeans_video_widget.n_clusters.tooltip="Number of clusters used in kmeans segmentation"
kmeans_video_widget.init.tooltip="Control how algorithm intialises parameters before iterative optimisation"
kmeans_video_widget.max_iter.tooltip="Maximum number of iterations the model will perform for optimisation"
kmeans_video_widget.algorithm.tooltip="Underlying solver/computational method used in kmeans"
kmeans_video_widget.isolate.tooltip="Isolate segmented clusters into discrete labels layers"
kmeans_video_widget.gauss_sigma.tooltip="Strength of Gaussian filter used - can help with reducing noise"
#endregion

#Toggle Machine Learning Group
machine_widgets = [dock_machine_a, dock_machine_b, dock_machine_c, dock_machine_d, dock_machine_e, dock_machine_f]
#control_tab_group(dock_machine_a, machine_widgets, menu_name="Machine Learning")
control_each_widget(machine_widgets, 'Machine Learning')
#endregion

#region Measuring
#region Measure Circularity
#Bounding Box Generation Function
def make_bbox(bbox_extents):
    minr = bbox_extents[0]
    minc = bbox_extents[1]
    maxr = bbox_extents[2]
    maxc = bbox_extents[3]

    bbox_rect = np.array(
        [[minr, minc], [maxr, minc], [maxr, maxc], [minr, maxc]]
    )
    bbox_rect = np.moveaxis(bbox_rect, 2, 0)

    return bbox_rect
#Measure Circularity Function
def circularity(perimeter, area):
    circularity = 4 * np.pi * area / (perimeter ** 2)

    return circularity

@magicgui(
    call_button="Measure Circularity",
    auto_call=False,
    layer={'label':'Image', 'choices': lambda w: 
           [layer for layer in viewer.layers]},
    is_hollow={'label': 'Hollow Subject'},
    sigma={'label': '\u03C3 Level', 'min': 1, 'max': 10, 'step': 1},
    remove_objects={'label': 'Remove Small Features'},
    removal_thresh={'label': 'Removal Threshold', 'min': 0, 'max': 2500, 'visible': False},
    connectivity={'label': 'Features are Connected', 'choices': ['---', 'Edges', 'Edges + Diagonals'], 'visible': False}
)
def circle_meaure_widget(layer=None, is_hollow: bool=False, sigma: int=2, 
                         remove_objects: bool=False, removal_thresh: int=0, 
                         connectivity: str='---'):
    if layer is None:
        return 
    
    image = layer.data

    if image.ndim == 3:
        print("Image is RGB, converting to grayscale")
        image = rgb2gray(image)
    if image.ndim == 2:
        print("Image is already grayscale")

    if is_hollow:
        edges = canny(image, sigma=sigma)

        viewer.add_labels(edges, name="Detected Edges")

        binary = binary_fill_holes(edges)
    else:
        if not isinstance(layer.data, Labels):
            thresh = threshold_otsu(image)

            otsu = thresh < image

            binary = binary_fill_holes(otsu)
        else: 
            binary = image

    label_image = label(binary)

    if remove_objects:
        label_image = remove_small_objects(label_image, min_size=removal_thresh, connectivity=connectivity)

    features = regionprops_table(label_image, properties=('label', 'bbox', 'perimeter', 'area'))
    
    features['circularity'] = circularity(features['perimeter'], features['area'])

    bbox_rects = make_bbox([features[f'bbox-{i}'] for i in range(4)])

    text_parameters = {
        'string': 'label: {label}\ncirc: {circularity:.2f}',
        'size': 12,
        'color': 'green',
        'anchor': 'upper_left',
        'translation': [-3, 0]
        }

    shapes_layer = viewer.add_shapes(
        bbox_rects,
        face_color='transparent',
        edge_color='green',
        features=features,
        text=text_parameters,
        name='bounding box'
    )

    viewer.add_labels(label_image, name="Segmentation Mask")

measure_dock_a = viewer.window.add_dock_widget(circle_meaure_widget, add_vertical_stretch=True, 
                              area='right', name="Measure Circularity")
measure_dock_a.setVisible(False)

def toggle_removal(event_or_value):
    show = event_or_value.value if hasattr(event_or_value, 'value') else event_or_value
    circle_meaure_widget.removal_thresh.visible = show
    circle_meaure_widget.connectivity.visible = show

circle_meaure_widget.remove_objects.changed.connect(toggle_removal)

circle_meaure_widget.is_hollow.tooltip="Are the features of interest hollow on the inside?"
circle_meaure_widget.sigma.tooltip="Strength of Gaussian blur"
circle_meaure_widget.remove_objects.tooltip="Indicate whether you want to remove small features"
circle_meaure_widget.removal_thresh.tooltip="If you want to remove small features, what size must they be to be included"
circle_meaure_widget.connectivity.tooltip="Indicate whether the features to remove are connected to eachother.\n# Connectivity 2D # # 1 = 4-connect | 2 = 8-connect (edges, edges + diagonals)"
#endregion 

#region ScaleBar
def scalebar(visible: bool=True, units: str='um', position: str='bottom_right',
             font_size: int=10):
    image_layer = next((layer for layer in viewer.layers if isinstance(layer, Image)), None)
    if image_layer is None:
        print("No image layer found")
        return

    metadata = getattr(image_layer, 'metadata', {})

    pps = metadata.get("physical_pixel_sizes", None)

    if pps:
        scale = (
            getattr(pps, 'Z', 1.0) or 1.0,
            getattr(pps, 'Y', 1.0) or 1.0,
            getattr(pps, 'X', 1.0) or 1.0,
        )
    else:
        scale = (1.0,) * image_layer.ndim

    shape_scale = scale[-2:]

    #assert units in ['um', 'nm']
    if units not in ['um', 'nm']:
        raise ValueError("Unknown unit type")

    viewer.scale_bar.visible = visible
    viewer.scale_bar.unit = units
    viewer.scale_bar.position = position
    viewer.scale_bar.font_size = font_size
   
    for layer in viewer.layers:
        if hasattr(layer, 'scale'):
            layer.scale = shape_scale

@magicgui(
    visible={'label': 'show scale bar'},
    units={'label': 'Units to Use', 'choices': ['um', 'nm']},
    position={'label': 'Position of scalebar', 'choices': ['top_left', 'top_right', 'bottom_left', 'bottom_right']},
    font_size={'min': 1, 'max': 50},
    call_button="Toggle scalebar"
)
def scalebar_widget(visible: bool=True, units: str='um', position: str='bottom_right',
                    font_size: int=10):
    scalebar(visible=visible, units=units, position=position,
    font_size=font_size)

measure_dock_b = viewer.window.add_dock_widget(scalebar_widget, name="Enable scalebar",
                                                area='right', add_vertical_stretch=True)
measure_dock_b.setVisible(False)

scalebar_widget.units.tooltip="The units which will be displayed on the scalebar"
scalebar_widget.position.tooltip="Where the scalebar will appear in Napari"
scalebar_widget.font_size.tooltip="What size the text on the scalebar will be"
#endregion

#region Micro Ruler
def create_ruler_table_widget(viewer=viewer):
    widget = QWidget()
    layout = QVBoxLayout()
    table = QTableWidget()
    table.setColumnCount(2)
    table.setHorizontalHeaderLabels(["Label", "Length (μm)"])
    layout.addWidget(table)

    button = QPushButton("Enable Ruler")
    layout.addWidget(button)
    widget.setLayout(layout)

    def setup_ruler():
        image_layer = next((layer for layer in viewer.layers if isinstance(layer, Image)), None)
        if image_layer is None:
            print("No image layer found")
            return

        metadata = getattr(image_layer, 'metadata', {})
        pps = metadata.get("physical_pixel_sizes", None)

        if pps:
            scale = (
                getattr(pps, 'Z', 1.0) or 1.0,
                getattr(pps, 'Y', 1.0) or 1.0,
                getattr(pps, 'X', 1.0) or 1.0,
            )
        else:
            scale = (1.0,) * image_layer.ndim

        shape_scale = scale[-2:]

        micro_ruler = viewer.add_shapes(
            name="Ruler (μm)",
            shape_type="line",
            edge_color="red",
            edge_width=2,
            scale=shape_scale
        )

        viewer.layers.selection.active = micro_ruler
        micro_ruler.mode = 'add_line'

        micro_ruler.text = {
            'string': [''] * len(micro_ruler.data),
            'anchor': 'center',
            'translation': np.array([0, -10]),
            'color': 'pink',
            'size': 6
        }

        def update_ruler_labels(event):
            table.setRowCount(0)
            lengths = []

            for i, line in enumerate(micro_ruler.data):
                if len(line) == 2:
                    diff = (line[1] - line[0]) * shape_scale
                    length = np.linalg.norm(diff)
                    label = f"Line: {i + 1}"
                    if length >= 1.0:
                        label_text = f"Line: {i+1} {length:.2f} μm"
                    else:
                        label_text = f"Line: {i+1} {length * 1000:.2f} nm"

                    table.insertRow(i)
                    table.setItem(i, 0, QTableWidgetItem(label))
                    table.setItem(i, 1, QTableWidgetItem(f"{length:.2f}")) #label_text
                    lengths.append(label_text)
                else:
                    lengths.append("")

            micro_ruler.text.values = lengths

        micro_ruler.events.data.connect(update_ruler_labels)

    button.clicked.connect(setup_ruler)
    return widget

scale_ruler = create_ruler_table_widget(viewer)
measure_dock_c = viewer.window.add_dock_widget(scale_ruler, name="Scale Ruler", 
                                               area='right', add_vertical_stretch=True)
measure_dock_c.setVisible(False)
#endregion

#region Area Calculator
def create_area_table(viewer=viewer):
    table_widget = QWidget()
    layout = QVBoxLayout()
    table = QTableWidget()
    table.setColumnCount(2)
    table.setHorizontalHeaderLabels(["Label", f"Area ({area_symbol})"])
    layout.addWidget(table)
    table_widget.setLayout(layout)

    button = QPushButton("Enable Area Calculator")
    layout.addWidget(button)
    table_widget.setLayout(layout)

    def setup_area_calc():
        image_layer = next((layer for layer in viewer.layers if
                            isinstance(layer, Image)), None)
        if image_layer is None:
            print("No image layer found")
            return

        metadata = getattr(image_layer, 'metadata', {})

        pps = metadata.get("physical_pixel_sizes", None)

        if pps:
            scale = (
                getattr(pps, 'Z', 1.0) or 1.0,
                getattr(pps, 'Y', 1.0) or 1.0,
                getattr(pps, 'X', 1.0) or 1.0,
            )
        else:
            scale = (1.0,) * image_layer.ndim

        shape_scale = scale[-2:]

        polygon_layer = viewer.add_shapes(
            name=f"Area calculator ({area_symbol})",
            shape_type="polygon",
            edge_color="red",
            edge_width=2,
            face_color='red',
            scale=shape_scale
        )

        viewer.layers.selection.active = polygon_layer
        polygon_layer.mode = 'add_polygon'

        polygon_layer.text = {
            'string': [''] * len(polygon_layer.data),
            'anchor': 'center',
            'translation': np.array([0, -10]),
            'color': 'pink',
            'size': 6
        }

        def update_area_labels(event):
            scale = shape_scale

            areas = []
            table.setRowCount(0)

            for i, area in enumerate(polygon_layer.data):
                scaled_polygon = area * scale
                # Shoelace formula to compute area
                x = scaled_polygon[:, 1]
                y = scaled_polygon[:, 0]
                area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
                if area >= 1.0:
                    label_text = f"Polygon {i + 1}: area: {area:.2f}{area_symbol}"
                else:
                    label_text = f"Polygon {i + 1}: area: {area * 1000:.2f}nm\u00b2"
                # areas.append(f"Polygon {i+1} {area:.2f}{area_symbol}")

                label = f"Polygon {i + 1}"
                areas.append(label_text)

                table.insertRow(i)
                table.setItem(i, 0, QTableWidgetItem(label))
                table.setItem(i, 1, QTableWidgetItem(f"{area:.2f}"))  # {area_symbol}"))

            polygon_layer.text.values = areas

        polygon_layer.events.data.connect(update_area_labels)

    button.clicked.connect(setup_area_calc)
    return table_widget

area_calculator = create_area_table(viewer)
measure_dock_d = viewer.window.add_dock_widget(area_calculator, area='right', 
                                               name=f"Measurements ({area_symbol})", add_vertical_stretch=True)
measure_dock_d.setVisible(False)
#endregion

#region Pixel Ruler
def create_pixel_ruler_table(viewer=viewer):
    pixel_widget = QWidget()
    pixel_layout = QVBoxLayout()
    pixel_table = QTableWidget()
    pixel_table.setColumnCount(2)
    pixel_table.setHorizontalHeaderLabels(["Label", "Length (px)"])
    pixel_layout.addWidget(pixel_table)

    pixel_widget.setLayout(pixel_layout)
    button = QPushButton("Enable Ruler")
    pixel_layout.addWidget(button)
    pixel_widget.setLayout(pixel_layout)

    def setup_ruler():
        image_layer = next((layer for layer in viewer.layers if
                            isinstance(layer, Image)), None)
        if image_layer is None:
            print("No image layer found")
            return

        shapes_layer = viewer.add_shapes(name='Ruler[px]', shape_type='line',
                                            edge_color='blue', scale=(1.0,1.0),
                                            affine=None)
        shapes_layer.mode = 'add_line'

        viewer.layers.selection.active = shapes_layer
        shapes_layer.mode = 'add_line'

        shapes_layer.text = {
            'string': [''] * len(shapes_layer.data),
            'anchor': 'center',
            'translation': np.array([0, -10]),
            'color': 'cyan',
            'size': 6
        }

        def update_lengths(event):
            pixel_lengths = []
            pixel_table.setRowCount(0)
            for i, shape in enumerate(shapes_layer.data):
                if len(shape) == 2:
                    p1, p2 = shape
                    length = np.linalg.norm(p2 - p1)
                    label = f"Line: {i + 1}"
                    pixel_lengths.append(f"Line: {i + 1}: length: {length:.2f} px")

                    # Add to table
                    pixel_table.insertRow(i)
                    pixel_table.setItem(i, 0, QTableWidgetItem(label))
                    pixel_table.setItem(i, 1, QTableWidgetItem(f"{length:.2f}"))

                else:
                    pixel_lengths.append("")

            shapes_layer.text.values = pixel_lengths

        shapes_layer.events.data.connect(update_lengths)

    #viewer.window.add_dock_widget(table_widget, area='left',
                                    #name="Measurements (px)")
    button.clicked.connect(setup_ruler)
    return pixel_widget

pixel_ruler = create_pixel_ruler_table(viewer)
measure_dock_e = viewer.window.add_dock_widget(pixel_ruler, name="Pixel Ruler", 
                                        area='right', add_vertical_stretch=True)
measure_dock_e.setVisible(False)

#Toggle Measure Widget Group
measure_widgets = [measure_dock_a, measure_dock_b, measure_dock_c, measure_dock_d, measure_dock_e]
control_each_widget(measure_widgets, 'Measurement')
#endregion

#region Denoising 
#region Rolling Ball
@magicgui(
    call_button="Remove Background",
    auto_call=False,
    image={'label': 'Image', 'choices': lambda w: 
           [layer for layer in viewer.layers if isinstance(layer, Image)]}
    )
def roll_ball_widget(image=None, viewer=viewer):
    if image is None:
        return

    image_data = get_current_slice(image.data, viewer)
    
    removed_background, background = roll_ball(layer=image_data)

    viewer.add_image(removed_background, name="Image Without Background")

    viewer.add_image(background, name="Estimated Background Intensity")

noise_dock_a = viewer.window.add_dock_widget(roll_ball_widget, add_vertical_stretch=True, 
                                             name="Rolling Ball", area='right')
noise_dock_a.setVisible(False)
#endregion 

#region Bilateral Denoising 
@magicgui(
    call_button="Bilateral Denoise",
    auto_call=False,
    image={'label': 'Image', 'choices': lambda w: 
           [layer for layer in viewer.layers if isinstance(layer, Image)]},
    sigma_color={'label':'Sigma Colour', 'min':0.0, 'max': 1.0},
    sigma_spatial={'label':'Sigma Spatial', 'min':1, 'max': 10}
)
def bilat_widget(image=None, sigma_color: float=0.05, sigma_spatial: int=5):
    if image is None:
        return
    
    image_data = get_current_slice(image.data, viewer)
  
    denoised = bilat_denoise(layer=image_data, sigma_color=sigma_color, sigma_spatial=sigma_spatial)

    viewer.add_image(denoised, name="Bilateral Denoise")

noise_dock_b = viewer.window.add_dock_widget(bilat_widget, add_vertical_stretch=True, 
                                             name="Bilateral Denoising", area='right')
noise_dock_b.setVisible(False)

bilat_widget.sigma_color.tooltip="Controls how significant the difference in colour is"
bilat_widget.sigma_spatial.tooltip="Controls how significant distance is - lower means only nearby pixels effect one another"
#endregion 

#region TV Denoising
@magicgui(
    call_button="TV Denoise",
    auto_call=False,
    image={'label': 'Image', 'choices': lambda w: 
           [layer for layer in viewer.layers if isinstance(layer, Image)]},
    tv_type={'label': 'Type of TV Denoising', 'choices': ['---', 'Bregman', 'Chambolle']},
    colourspace={'label': 'Colourspace', 'choices':['---', 'Greyscale', 'RGB']},
    weight={'label': 'Strength', 'min': 0.0 ,'max': 1.0}
)
def tv_widget(image=None, colourspace: str='---', tv_type: str='---', weight: float=0.1):
    if image is None:
        return 
    
    image_data = get_current_slice(image.data, viewer)

    denoised = tv_denoising(image_data, tv_type=tv_type, colourspace=colourspace, weight=weight)

    viewer.add_image(denoised, name=f"{tv_type} TV Denoised Image")

noise_dock_c = viewer.window.add_dock_widget(tv_widget, add_vertical_stretch=True,
                                             name="TV Denoising", area='right')
noise_dock_c.setVisible(False)

tv_widget.colourspace.tooltip="What colourspace the input image is"
tv_widget.tv_type.tooltip="Which TV denoising algorithm to use.\nBregman - iterative regularisation: slower but reduced contrast loss.\nChambolle - prime-dual algorithm: potential contrast loss, but fast"
tv_widget.weight.tooltip="Control strength of total variation penalty, relative to data fidelity"
#endregion 

#region Wavelet Denoising
@magicgui(
    call_button="Wavelet Denoise",
    auto_call=False,
    image={'label': 'Image', 'choices': lambda w: 
           [layer for layer in viewer.layers if isinstance(layer, Image)]},
    colourspace={'label': 'Colourspace', 'choices':['---', 'Greyscale', 'RGB']}
)
def wavelet_widget(image=None, colourspace: str='---'):
    if image is None:
        return 
    
    image_data = get_current_slice(image.data, viewer)

    denoised_img = wavelet_denoise(image_data, colourspace=colourspace)

    viewer.add_image(denoised_img, name="Wavelet Denoised")

noise_dock_d = viewer.window.add_dock_widget(wavelet_widget, add_vertical_stretch=True,
                                             name="Wavelet Denoising", area='right')
noise_dock_d.setVisible(False)

wavelet_widget.colourspace.tooltip="What colourspace the input image is"
#endregion 

#region Non-Local Means Denoising 
@magicgui(
    call_button="Non-Local Means Denoise",
    auto_call=False,
    image={'label': 'Image', 'choices': lambda w: 
           [layer for layer in viewer.layers if isinstance(layer, Image)]},
    colourspace={'label': 'Colourspace', 'choices':['---', 'Greyscale', 'RGB']}
)
def nl_widget(image=None, colourspace: str='---'):
    if image is None:
        return 

    image_data = get_current_slice(image.data, viewer)
    
    denoised_img = nl_denoise(image_data, colourspace=colourspace)

    viewer.add_image(denoised_img, name="Non-Local Denoised")

noise_dock_e = viewer.window.add_dock_widget(nl_widget, add_vertical_stretch=True,
                                             name="Non-Local Means Denoising", area='right')
noise_dock_e.setVisible(False)

nl_widget.colourspace.tooltip="What colourspace the input image is"
#endregion 

#region Video Denoising frame-by-frame
@magicgui(
    call_button="Denoise Video",
    auto_call=False, 
    video={'label': 'Video', 'choices': lambda w:
           [layer for layer in viewer.layers if isinstance(layer, Image)]},
    colourspace={'label': 'Video Colourspace', 'choices': ['---', 'Greyscale', 'RGB']},
    filter_strength={'label': 'Filter Strength', 'min': 0, 'max': 40},
    template_size={'label': 'Template Size', 'min': 0, 'max': 10},
    search_window={'label': 'Search Window', 'min': 0, 'max': 51},
    colour_filter_strength={'label': 'Colour Filter Strength (RGB only)', 'min': 0, 'max': 25}
)
def video_denoising_widget(video=None, colourspace: str="---", filter_strength: int=10,
                           template_size: int=7, search_window: int=10, 
                           colour_filter_strength: int=10):
    if video is None:
        return
    
    video_data = np.array(video.data)

    denoised_video = video_denoising(video_data, colourspace=colourspace, filter_strength=filter_strength,
                    template_size=template_size, search_window=search_window, colour_filter_strength=colour_filter_strength)

    viewer.add_image(denoised_video, name="Denoised Video")

noise_dock_c = viewer.window.add_dock_widget(video_denoising_widget, add_vertical_stretch=True,
                                             name="Video Denoising", area='right')
noise_dock_c.setVisible(False)

video_denoising_widget.colourspace.tooltip="What colourspace the input video is"
video_denoising_widget.filter_strength.tooltip="How strong the filter is when denoising"
video_denoising_widget.template_size.tooltip="The size of pixels patches - each are compared with eachother"
video_denoising_widget.search_window.tooltip="The size of the window around each pixel by which to search for similarity"
video_denoising_widget.colour_filter_strength.tooltip="Controls how significant the difference in colour is"
#endregion 

#region Toggle Denoising Group
noise_widgets = [noise_dock_a, noise_dock_b, noise_dock_c, noise_dock_d, noise_dock_e]
control_each_widget(noise_widgets, 'Denoising')
#endregion 

#region Tracking
#region Single Feature Tracking
@magicgui(
    call_button="Locate Single Feature",
    auto_call=False,
    video={'label': 'Video', 'choices': lambda w: viewer.layers},
    bypass={'label': 'Bypass Intensity Input', 'visible': False},
    diameter={'label':'Diameter', 'visible': True},
    diameter_y={'label': 'Diameter Y', 'visible': False},
    diameter_x={'label': 'Diameter X', 'visible': False},
    use_separate_diameters={'label': 'Use separate X/Y diameters'},
    invert={'label': 'Invert video colourspace'},
    original_vid={'label': 'Original Video', 'choices': lambda w: [layer for layer in viewer.layers
                                                            if isinstance(layer, Image)], 'visible':  False},
    minmass={'label': 'Minimum Mass', 'min': 0, 'max': 100000, 'step': 10},
    maxsize={'label': 'Maximum Size', 'min': 0, 'max': 100},
    smooth_size={'label': 'Smoothing Size', 'min': 0.0, 'max': 5.0, 'step': 0.5},
    threshold={'label': 'Threshold', 'min': 0.0, 'max': 5.0, 'step': 0.5},
    topn={'label': 'Top Brightness of N Features', 'min': 0, 'max': 100},
    preprocess={'label': 'Pre-processing'},
    max_iter={'label': 'Maximum Number of Iterations', 'min': 1, 'max': 150},
    percentile={'label': 'Percentile', 'min': 0.0, 'max': 1.0}
)
def locate_single_feature_widget(video=None, bypass: bool=False, invert: bool=False, original_vid= None,
                                 diameter: int = 11, diameter_x: int = 11, 
                                 diameter_y: int = 11, use_separate_diameters: bool = False, 
                                 viewer=viewer, minmass: int=5, 
                                 maxsize: int=10, smooth_size: float=0.0, 
                                 threshold: float=0.0, percentile: float=0.0,
                                 topn: int=0, preprocess: bool=False, max_iter: int=1): 
    if video is None:
        return
    
    diameter = None if diameter == 0 else diameter
    diameter_x = None if diameter_x == 0 else diameter_x
    diameter_y = None if diameter_y == 0 else diameter_y
    maxsize = None if maxsize == 0 else maxsize
    minmass = None if minmass == 0 else minmass
    smooth_size = None if smooth_size == 0 else smooth_size
    threshold = None if threshold == 0 else threshold
    topn = None if topn == 0 else topn

    if use_separate_diameters:
        diameter_tuple = (diameter_x, diameter_y)
    else:
        diameter_tuple = (diameter, diameter)

    video_data = video.data
    
    if not bypass and isinstance(video, Labels):
        original_data = original_vid.data
        video_data = np.where(video_data == 1, original_data, 0)

    locate_single_feat(video_data, diameter=diameter_tuple, invert=invert, viewer=viewer,
                       minmass=minmass, maxsize=maxsize, smooth_size=smooth_size,
                       threshold=threshold, percentile=percentile, topn=topn, preprocess=preprocess,
                       max_iter=max_iter)

locate_single_feature_widget.video.tooltip="Select either a whole video or isolated cluster from a segmented video.\nEnsure this is a binary label input if you intend to use an intensity image alongside!"
locate_single_feature_widget.diameter.tooltip="The general diameter of features within input video"
locate_single_feature_widget.diameter_y.tooltip="Diameter in Y axis"
locate_single_feature_widget.diameter_x.tooltip="Diameter in X axis"
locate_single_feature_widget.invert.tooltip="Invert input colourspace"
locate_single_feature_widget.minmass.tooltip="Minimum mass of included tracked features"
locate_single_feature_widget.maxsize.tooltip="Maximum size of included tracked features"
locate_single_feature_widget.use_separate_diameters.tooltip="Insted of one general diameter use X & Y values"
locate_single_feature_widget.smooth_size.tooltip="The size of the sides used in the boxcar smoothing square kernel"
locate_single_feature_widget.threshold.tooltip="Clip bandpass results below the input value"
locate_single_feature_widget.percentile.tooltip="Percentile of pixels with desired peak brightness"
locate_single_feature_widget.topn.tooltip="Brightest number of pixels"
locate_single_feature_widget.preprocess.tooltip="Run bandpass filter"
locate_single_feature_widget.max_iter.tooltip="Maximum number of iterations for refinement"

def toggle_diameter_fields(event_or_value):
    show = event_or_value.value if hasattr(event_or_value, 'value') else event_or_value
    locate_single_feature_widget.diameter_x.visible = show
    locate_single_feature_widget.diameter_y.visible = show
    locate_single_feature_widget.diameter.visible = not show

locate_single_feature_widget.use_separate_diameters.changed.connect(toggle_diameter_fields)

def toggle_orig_vid_visibility(layer):
    if isinstance(layer, Labels): 
        locate_single_feature_widget.original_vid.visible = True
        locate_single_feature_widget.bypass.visible = True    
    else:
        locate_single_feature_widget.original_vid.visible = False
        locate_single_feature_widget.bypass.visible = False


locate_single_feature_widget.video.changed.connect(toggle_orig_vid_visibility)

track_dock_a = viewer.window.add_dock_widget(locate_single_feature_widget, name="Locate Features in Single Frame", 
                                             add_vertical_stretch=True, area='right')
track_dock_a.setVisible(False)
#endregion

#region Batch locate
located_features = None

@magicgui(
    call_button="Search all frames",
    auto_call=False,
    video={'label': 'Video', 'choices': lambda w: viewer.layers},
    bypass={'label': 'Bypass Intensity Input', 'visible': False},
    diameter={'label':'Diameter', 'visible': True},
    use_separate_diameters={'label': 'Use Separate Diameters'},
    diameter_y={'label': 'Diameter Y', 'visible': False},
    diameter_x={'label': 'Diameter X', 'visible': False},  
    invert={'label': 'Invert Video Colourspace'},
    minmass={'label': 'Minimum Mass', 'min': 0, 'max': 100000, 'step': 10},
    quiet={'label': 'Supress Console'},
    original_vid={'label': 'Original Video', 'choices': lambda w: [layer for layer in viewer.layers
                                                            if isinstance(layer, Image)], 'visible':  False},
    maxsize={'label': 'Maximum Size', 'min': 0, 'max': 100},
    separation={'label': 'Separation', 'min': 0, 'max': 50},
    smooth_size={'label': 'Smoothing Size', 'min': 0.0, 'max': 5.0, 'step': 0.5},
    threshold={'label': 'Threshold', 'min': 0.0, 'max': 5.0, 'step': 0.5},
    topn={'label': 'Top Brightness of N Features', 'min': 0, 'max': 100},
    preprocess={'label': 'Pre-processing'},
    max_iter={'label': 'Maximum Number of Iterations', 'min': 1, 'max': 150},
    percentile={'label': 'Percentile', 'min': 0.0, 'max': 1.0}
)
def batch_locate_widget(video=None, bypass: bool=False, original_vid=None,
                        diameter: int=11, diameter_x: int=11, 
                        diameter_y: int=11, use_separate_diameters: bool=False,
                        invert: bool=False, quiet: bool=False, minmass: int=5, maxsize: int=10, 
                        separation: int=5,  smooth_size: float=0.0, threshold: float=0.0, 
                        percentile: float=0.0, topn: int=0, preprocess: bool=False, max_iter: int=1): 
    if video is None:
        return
    
    diameter = None if diameter == 0 else diameter
    diameter_x = None if diameter_x == 0 else diameter_x
    diameter_y = None if diameter_y == 0 else diameter_y
    maxsize = None if maxsize == 0 else maxsize
    minmass = None if minmass == 0 else minmass
    smooth_size = None if smooth_size == 0 else smooth_size
    threshold = None if threshold == 0 else threshold
    topn = None if topn == 0 else topn

    if use_separate_diameters:
        diameter_tuple = (diameter_x, diameter_y)
    else:
        diameter_tuple = (diameter, diameter)

    video_data = video.data

    if not bypass and isinstance(video, Labels):
            original_data = original_vid.data
            video_data = np.where(video_data == 1, original_data, 0)
    #else:
    #    video_data = video.data

    #if not is_volume:
    #    if isinstance(video, Labels):
    #        original_vid = original_vid.data
    #        video_data = np.where(video_data > 0, original_vid, 0).astype(np.uint8)
        #Mask over original video for intensity data, diregarding everything that is not a label i.e. pixel values of 0
  
    global located_features
    located_features = batch_locate(video_data, diameter=diameter_tuple, invert=invert, quiet=quiet,
                                    minmass=minmass, maxsize=maxsize, separation=separation, 
                                    smooth_size=smooth_size, max_iter=max_iter, threshold=threshold, 
                                    percentile=percentile, topn=topn, preprocess=preprocess)
    
batch_locate_widget.video.tooltip="Select either a whole video or isolated cluster from a segmented video"
batch_locate_widget.diameter.tooltip="The general diameter of features within input video"
batch_locate_widget.diameter_y.tooltip="Diameter in Y axis"
batch_locate_widget.diameter_x.tooltip="Diameter in X axis"
batch_locate_widget.invert.tooltip="Invert input colourspace"
batch_locate_widget.minmass.tooltip="Minimum mass of included tracked features"
batch_locate_widget.quiet.tooltip="Supress outputs to Python console"
batch_locate_widget.maxsize.tooltip="Maximum size of included tracked features"
batch_locate_widget.separation.tooltip="Separation between detected features"
batch_locate_widget.use_separate_diameters.tooltip="Insted of one general diameter use X & Y values"
batch_locate_widget.original_vid.tooltip="Original video before segmentation - this is appearing because\nyour original input is a label and requires intensity data. However,\ndata will only be taken from areas that appear in labeled regions"
batch_locate_widget.smooth_size.tooltip="The size of the sides used in the boxcar smoothing square kernel"
batch_locate_widget.threshold.tooltip="Clip bandpass results below the input value"
batch_locate_widget.percentile.tooltip="Percentile of pixels with desired peak brightness"
batch_locate_widget.topn.tooltip="Brightest number of pixels"
batch_locate_widget.preprocess.tooltip="Run bandpass filter"
batch_locate_widget.max_iter.tooltip="Maximum number of iterations for refinement"

def toggle_diameter_fields(event_or_value):
    show = event_or_value.value if hasattr(event_or_value, 'value') else event_or_value
    batch_locate_widget.diameter_x.visible = show
    batch_locate_widget.diameter_y.visible = show
    batch_locate_widget.diameter.visible = not show

batch_locate_widget.use_separate_diameters.changed.connect(toggle_diameter_fields)

def toggle_orig_vid_visibility(layer):
    batch_locate_widget.original_vid.visible = isinstance(layer, Labels)  
    batch_locate_widget.bypass.visible = True
    
batch_locate_widget.video.changed.connect(toggle_orig_vid_visibility)

track_dock_b = viewer.window.add_dock_widget(batch_locate_widget, name="Batch locate", 
                                              add_vertical_stretch=True, area='right')
track_dock_b.setVisible(False)
#endregion

#region Link Trajectories
trajectories = None

@magicgui(
    call_button="Link Trajectories",
    auto_call=False,
    search_range={'label': 'Search Range', 'min': 1, 'max': 15},
    memory={'label': 'Memory', 'min': 1, 'max': 15},
    tail_width={'label': 'Tail Width', 'min': 2, 'max': 10},
    tail_length={'label': 'Tail Length', 'min': 30, 'max': 300},
    is_volume={'label': 'Input is Volume'}
)
def traj_link_widget(search_range: int=5, memory: int=3, tail_width: int=2, tail_length: int=100,
                     is_volume: bool=False):
    global located_features
    if located_features is None:
        print("Error, no features detected, run batch locate!")
        return

    global trajectories
    trajectories = link_to_traj(located_features, search_range=search_range, memory=memory, is_volume=is_volume)

    if is_volume: 
        tracks = trajectories[['particle', 't', 'z', 'y', 'x']].to_numpy() #Add t and z (same thing) to show depth
        #print("Head of Tracks Data table:", tracks)
    else: 
        tracks = trajectories[['particle', 'frame', 'y', 'x']].to_numpy()
        #print("Head of Tracks Data table:", tracks)

    viewer.add_tracks(tracks, name='Trajectories', tail_length=tail_length, tail_width=tail_width)

track_dock_c = viewer.window.add_dock_widget(traj_link_widget, name="Link Trajectories of detected features", 
                                             add_vertical_stretch=True, area='right')
track_dock_c.setVisible(False)

traj_link_widget.memory.tooltip="Maximum number of frames features can disappear for to be considered\nthe same feature"
traj_link_widget.search_range.tooltip="Maximum distance features can travel to be considerd the same feature"
traj_link_widget.tail_width.tooltip="Width of tail in Napari tracks"
traj_link_widget.tail_length.tooltip="Length of tail in Napari tracks"
#endregion

#region Filter Trajectories
ft = None

@magicgui(
    call_button="Filter Trajectories",
    auto_call=False,
    threshold={'label': 'Threshold', 'min':1, 'max':100},
    is_volume={'label': 'Input is Volume'},
    tail_width={'label': 'Tail Width', 'min': 2, 'max': 10},
    tail_length={'label': 'Tail Length', 'min': 30, 'max': 300}
)
def filter_traj_widget(threshold: int=25, is_volume: bool=False, tail_width: int=2, tail_length: int=100):
    global trajectories
    if trajectories is None:
        print("Error, no trajectories, run link trajectories")
        return

    global ft
    ft = filter_trajs(trajectories, threshold=threshold, is_volume=is_volume)

    if is_volume: 
        tracks = trajectories[['particle', 't', 'z', 'y', 'x']].to_numpy() 
    else:
        tracks = ft[['particle', 'frame', 'y', 'x']].to_numpy()

    viewer.add_tracks(tracks, name='Filtered Trajectories', tail_length=tail_length ,tail_width=tail_width)

track_dock_d = viewer.window.add_dock_widget(filter_traj_widget, name="Filter Trajectories", 
                                               add_vertical_stretch=True, area='right')
track_dock_d.setVisible(False)

filter_traj_widget.threshold.tooltip="Minimum number of frames features must appear in to remain"
filter_traj_widget.is_volume.tooltip="Indicate whether the input data is volumetric"
filter_traj_widget.tail_width.tooltip="Width of tail in Napari tracks"
filter_traj_widget.tail_length.tooltip="Length of tail in Napari tracks"
#endregion 

#region Mean Displacement
displacement_sources = {
        'Filtered Results': 'ft',
        'Trajectories': 'trajectories'
    }
@magicgui(
        call_button="Plot Displacement",
        auto_call=False,
        source={'label': 'Data Source', 'choices': list(displacement_sources.keys())},
    )
def mean_displacement_widget(source: str):

    variable_name = displacement_sources[source]

    data = globals().get(variable_name)

    if data is None:
        print(f"Error: Data source '{variable_name}' not found.")
        return
    
    plot_mean_displacement(df=data)

track_dock_e = viewer.window.add_dock_widget(mean_displacement_widget, add_vertical_stretch=True, 
                                               name="Plot Displacement", area='right')
track_dock_e.setVisible(False)

mean_displacement_widget.source.tooltip = "Data Source to plot displacement"
#endregion 

#region Kalman Filter
data_sources ={
        'Filtered Results': 'ft',
        'Trajectories': 'trajectories'
    }
@magicgui(
    call_button="Predict next position(s)",
    source={'label': 'Data Source', 'choices': list(data_sources.keys())},
    auto_call=False,
    dt={'label':'Delta Time', 'min': 0.033,'max': 1.0, 'step': 0.001}, #delta time
    uncertainty={'label': 'Uncertainty', 'min':0, 'max':1000, 'step':50},
    measurement_uncer={'label': 'Measurement Uncertainity', 'min': 1, 'max': 100},
    process_uncer={'label': 'Process Uncertainity', 'min':0.1, 'max': 10.0}
)
def kalman_widget(source: str, dt: float=1, uncertainty: int=1000,
                  measurement_uncer: int=5, process_uncer: float=0.1, viewer=viewer):
    variable_name = data_sources[source]

    data = globals().get(variable_name)

    if data is None:
        print(f"Error: Data source '{variable_name}' not found.")
        return

    final_frame = data['frame'].max()
    particle_in_final = data[data['frame'] == final_frame]['particle'].unique()
    filtered_df = data[data['particle'].isin(particle_in_final)]

    predictions = [kalman(data=group, dt=dt, uncertainty=uncertainty,
                            measurement_uncer=measurement_uncer, process_uncer=process_uncer)
                    for _, group in filtered_df.groupby('particle')]

    predicted_df = pd.DataFrame([p for p in predictions if p is not None])

    final_positions = filtered_df[filtered_df['frame'] == final_frame][['particle', 'y', 'x']]
    merged = pd.merge(final_positions, predicted_df, on='particle')

    print("Merged predictions:", merged)

    viewer.add_points(merged[['y_next', 'x_next']].values, name='Predicted', face_color='red')

    viewer.add_points(final_positions[['y', 'x']].values, name='Final positions', face_color='green')
    
track_dock_f = viewer.window.add_dock_widget(kalman_widget, name="Predict next posistion(s)", 
                                               add_vertical_stretch=True, area='right')
track_dock_f.setVisible(False)

kalman_widget.source.tooltip = "Data source to use in posistion prediction"
kalman_widget.dt.tooltip = "Time step"
kalman_widget.uncertainty.tooltip = "Intial uncertainity where 0 is low and 1000 is high"
kalman_widget.measurement_uncer.tooltip = "Measurement noise covariance (how noisy measurements are)\nuncertainity or error in sensor measurement"
kalman_widget.process_uncer.tooltip = "Process noise covariance (uncertainity in model)\nuncertainty in model of system dyanmics"
#endregion 

#Toggle Tracking Group
tracking_widgets = [track_dock_a, track_dock_b, track_dock_c, track_dock_d, track_dock_e, track_dock_f]
control_tab_group(track_dock_a, tracking_widgets, menu_name="Tracking")
#endregion

#region Start Napari Event Loop
napari.run()
#endregion