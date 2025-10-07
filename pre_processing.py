#region Packge Import 
import numpy as np
from skimage.util import img_as_float
from convenience_funcs import convert2grey
from skimage.morphology import disk, white_tophat, black_tophat
from cv2 import fastNlMeansDenoising, fastNlMeansDenoisingColored
from napari.utils import progress
from skimage.restoration import denoise_wavelet, denoise_nl_means, denoise_tv_chambolle, denoise_tv_bregman, rolling_ball, denoise_bilateral
#endregion 

#region Video Denoising - frame-by-frame
def video_denoising(video, colourspace: str="---", filter_strength: int=10,
                    template_size: int=7, search_window: int=10, 
                    colour_filter_strength: int=10):
    denoised_frames = []
    if colourspace == 'Greyscale':
        if video.ndim == 4 and video.shape[-1] == 1:
            video = video.squeeze(-1)
        assert video.ndim == 3 #(t, y, x)
        for frame in progress(video, desc="Denoising Greyscale Video"):
            frame = frame.astype(np.uint8)
            denoised = fastNlMeansDenoising(frame, None, h=search_window,
                                                templateWindowSize=template_size, 
                                                searchWindowSize=search_window)
            if denoised is None:
                raise RuntimeError("Video Denoising Failed")
            denoised_frames.append(denoised)

    elif colourspace == 'RGB':
        assert video.shape[-1] == 3 #(t,y,x) remove c channel (-1)
        for frame in progress(video, desc="Denoising RGB Video"):
            frame = frame.astype(np.uint8)
            denoised = fastNlMeansDenoisingColored(frame, None, h=search_window, hColor=colour_filter_strength,
                                                       templateWindowSize=template_size, 
                                                       searchWindowSize=search_window)
            if denoised is None:
                raise RuntimeError("Video Denoising Failed")
            denoised_frames.append(denoised)
    
    else: 
        raise ValueError("Input Has Unsupported Colourspace")
    denoised_vid = np.stack(denoised_frames, axis=0)

    return denoised_vid
#endregion 

#Region Rolling Ball
def roll_ball(layer):
    grey_image = convert2grey(layer)

    background = rolling_ball(grey_image)

    new_img = grey_image - background

    return new_img, background
#endregion

#region Bilateral Denoising
def bilat_denoise(layer, sigma_color: float=0.05, sigma_spatial: int=5):
    grey_image = convert2grey(layer)

    floating_image = img_as_float(grey_image)
    denoised = denoise_bilateral(floating_image, sigma_color=sigma_color,
                                           sigma_spatial=sigma_spatial)

    return denoised
#endregion

#region Wavelet Denoising
def wavelet_denoise(layer, colourspace: str="---"):
    if colourspace == 'Greyscale':
        grey_image = convert2grey(layer)
        floating_img = img_as_float(grey_image)

        denoised = denoise_wavelet(grey_image, rescale_sigma=True)
    elif colourspace == 'RGB':
        assert layer.ndim == 3

        floating_img = img_as_float(layer)
        denoised = denoise_wavelet(floating_img, rescale_sigma=True, channel_axis=-1)

    return denoised
#endregion 

#region Non-Local Means Denoising 
def nl_denoise(layer, colourspace: str='---'):
    if colourspace == 'Greyscale':
        grey_img = convert2grey(layer)
        floating_img = img_as_float(grey_img)
        denoised = denoise_nl_means(floating_img)
    elif colourspace == 'RGB':
        assert layer.ndim == 3
        floating_img = img_as_float(layer)
        denoised = denoise_nl_means(floating_img, channel_axis=-1)

    return denoised
#endregion 

#region TV Denoising
def tv_denoising(layer, colourspace: str='---' ,tv_type: str='---', weight: float=0.1):
    if colourspace == 'Greyscale':
        grey_image = convert2grey(layer)
        floating_img = img_as_float(grey_image)
        if tv_type == 'Bregman':
            denoised = denoise_tv_bregman(floating_img, weight=weight)
        elif tv_type == 'Chambolle':
            denoised = denoise_tv_chambolle(floating_img, weight=weight)
    elif colourspace == 'RGB':
        if layer.ndim != 3:
            raise ValueError("Error, Image Is Not RGB")

        floating_img = img_as_float(layer)
        if tv_type == 'Bregman':
            denoised = denoise_tv_bregman(floating_img, channel_axis=-1, weight=weight)
        elif tv_type == 'Chambolle':
            denoised = denoise_tv_chambolle(floating_img, channel_axis=-1, weight=weight)
    
    return denoised
#endregion 

#region White-Hat
def white_hat(layer, disk_size: int=1):
    image = np.array(layer.data)
    grey_img = convert2grey(image)

    footprint = disk(disk_size)
    w_tophat = white_tophat(grey_img, footprint)

    return w_tophat
#endregion

#region Black-Hat
def black_hat(layer, disk_size: int=1):
    image = np.array(layer)
    grey_img = convert2grey(image)

    footprint = disk(disk_size)
    b_tophat = black_tophat(grey_img, footprint)

    return b_tophat
#endregion 