#region Package Import 
import time
import numpy as np
import pandas as pd 
from skimage.color import rgb2gray
from functools import wraps
from napari.layers import Image
#endregion

#region Auto-Greyscale
def convert2grey(image):
    try: 
        if image.ndim == 3:
            print(f"Image is RGB - got dims: {image.ndim}\nConverting to greyscale")
            grey = rgb2gray(image)
            return grey
        elif image.ndim <= 2:
            return np.array(image) #Need to return as array otherwise will return as Image object
    except Exception as e:
        print(f"An Error Occured: {e}")
#endregion 

#region Auto-Greyscale Video
def check_dims(frame):
    if frame.ndim == 3:
        return True
    elif frame.ndim <= 2:
        return False
#endregion

#region Timing Decorator
def timing(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        t1 = time.time()
        result = func(*args, **kwargs)
        t2 = time.time() - t1
        print(f"{func.__name__} ran for {t2:.2f} seconds")
        return result
    return wrapper
#endregion

#region Metadata Functions
#Check if lif File
def check_lif_image(layer: Image) -> bool:
    return hasattr(layer, 'metadata') and 'filename' in layer.metadata and layer.metadata['filename'].endswith('.lif')
#Get Current Image in Viewer - connects with files that have multiple slices
def get_current_slice(image: np.ndarray, viewer) -> np.array:
    step = viewer.dims.current_step

    if image.ndim == 2:
        return image 
    
    if image.ndim == 3 and image.shape[-1] in (3,4): #Check if image is RGB (-1 check if last c dim is 3 for regular RGB and 4 is RGBA)
        return image       

    slicing = tuple(step[:image.ndim - 2]) + (slice(None), slice(None))
    image = image[slicing]
    return image
#endregion 

#region Split Video Function
def split_video(video, viewer=None):
    if video is None or viewer is None:
        return

    right_frames = []
    left_frames = []

    for t in range(video.dims.T):
        frame = video.get_image_data("YX", T=t)

        y, x = frame.shape
        mid_point = x // 2

        left_img = frame[:, :mid_point] #:mid_point is 0-mid
        right_img = frame[:, mid_point:] #mid - terminal point

        right_frames.append(right_img)
        left_frames.append(left_img)

    left_array = np.stack(left_frames, axis=0)
    right_array = np.stack(right_frames, axis=0)

    return left_array, right_array
#endregion