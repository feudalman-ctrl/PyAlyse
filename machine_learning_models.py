#region Package Import
import pandas as pd
import numpy as np
import torch
import cupy as cp
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from convenience_funcs import convert2grey, check_lif_image, get_current_slice, timing
from skimage.color import rgb2hsv, gray2rgb
from skimage.filters import gaussian, sobel
from napari.layers import Image
from skimage.color import rgb2gray
from skimage.util import img_as_ubyte
from skimage.feature import graycomatrix, graycoprops
from sklearn.preprocessing import LabelEncoder
from napari.utils import progrange
from skimage import img_as_float
#endregion 

#region Machine Learning Models
#region GMM & BGMM
@timing
def gaussian_models(image, viewer=None, n_components: int=2,
                    covariance_type: str='full', init: str='kmeans',
                    is_bayes: bool=False, tol: float=1e-3, max_iter: int=100):
    try:
        if check_lif_image(image):
            image = get_current_slice(image, viewer)
        else:
            image = image.data
    except AttributeError:
        pass

    image = convert2grey(image)
    original_shape = image.shape
    reshaped = image.reshape(-1,1) 
    #Flatten image by automatically figuring out the dimension (-1)
    #the 1 denotes one column, essetntially the data is flattened
    if not is_bayes:
        gmm = GaussianMixture(n_components=n_components, random_state=42,
                            covariance_type=covariance_type, init_params=init,
                            tol=tol, max_iter=max_iter)
        gmm.fit(reshaped)

        labels = gmm.predict(reshaped)

        segmented_img = np.take(gmm.means_.flatten(), labels).reshape(original_shape)
    else:
        bgmm = BayesianGaussianMixture(n_components=n_components, random_state=42,
                                       covariance_type=covariance_type, max_iter=max_iter,
                                       tol=tol, init_params=init)
        bgmm.fit(reshaped)

        labels = bgmm.predict(reshaped)

        segmented_img = np.take(bgmm.means_.flatten(), labels).reshape(original_shape)

    return segmented_img
#endregion

#region Forest Models
#region Prep-Functions 
def glcm_texture(image, distances=[1], angles=[0], levels=256):
    #Fundamental Features
    blurred = gaussian(image, sigma=0.5)
    edges = sobel(blurred)

    #Rescale to 8-bit
    img_uint8 = img_as_ubyte(image)

    #GLCM
    glcm = graycomatrix(img_uint8, distances=distances, angles=angles,
                        symmetric=True, normed=True)
    
    #Extract common textures 
    contrast = graycoprops(glcm, 'contrast').ravel()
    dissimilarity = graycoprops(glcm, 'dissimilarity').ravel()
    homogeneity = graycoprops(glcm, 'homogeneity').ravel()
    energy = graycoprops(glcm, 'energy').ravel()
    correlation = graycoprops(glcm, 'correlation').ravel()
    asm = graycoprops(glcm, 'ASM').ravel()

    #Features
    feature_stack = [image.ravel(), blurred.ravel(), edges.ravel(),
                     np.repeat(contrast.mean(), image.size),
                     np.repeat(homogeneity.mean(), image.size),
                     np.repeat(energy.mean(), image.size)]
    
    return np.asarray(feature_stack)

def generate_feature_stack(image, sigma_level: int=1):
    #image = convert2gray(image)
    blurred = gaussian(image, sigma = sigma_level) # might need to change blur level
    edges = sobel(blurred) # perhaps try diff algorithm

    feature_stack = [
    image.ravel(),
    blurred.ravel(),
    edges.ravel()
    ]

    return np.asarray(feature_stack)

def format_data(feature_stack, annotation):
    X = feature_stack.T
    y = annotation.ravel()

    mask = y > 0
    X = X[mask]
    y = y[mask]

    return X, y

def extract_labels(labels):
    label_data = labels.data 

    if label_data is None:
        raise ValueError("Error - No Label Data Found")
    
    if label_data.ndim == 2:
        if np.any(label_data != 0):
            return np.expand_dims(label_data, axis=0)
        else:
            raise ValueError("No labels found in the 2D label layer.")

    slices_with_labels = [i for i in range(label_data.shape[0]) if np.any(label_data[i] != 0)] #Extract slice number for anything that does not equal 0

    print("Slices with Labels:", slices_with_labels) #See which ones contain labels, allows to show if need
    print(f"Total Number of Label Slices: {len(slices_with_labels)}")

    return np.stack(label_data[slices_with_labels])
#endregion 

#region Forest Classifier 
@timing
def randextraforest(image, annotation, max_depth: int=2, sigma_level: int=1, 
                 is_vid_vol: bool=False, n_estimators: int=300, algorithm: str="---"):
    if image.ndim > 3: #Volumes can be large so add extra check to see if convert needed
        image = convert2grey(image)

    annotation = extract_labels(annotation)

    if image.ndim == 2:
        image = np.expand_dims(image, axis=0)

    X_list = []
    y_list = []

    with progrange(annotation.shape[0]) as shp:
        for j in shp: 
            ref_frame = image[j]
            anno_frame = annotation[j]
            
            feature_stack = generate_feature_stack(ref_frame, sigma_level=sigma_level)
            X, y = format_data(feature_stack, anno_frame)

            print(f"Frame {j} - Unique labels in y:", np.unique(y))

            X_list.append(X)
            y_list.append(y)

        X_full = np.vstack(X_list)
        y_full = np.hstack(y_list)

        if algorithm == 'RandomForest':
            classifier = RandomForestClassifier(max_depth=max_depth, random_state=0, n_estimators=n_estimators)
        elif algorithm == 'ExtraTrees':
            classifier = ExtraTreesClassifier(max_depth=max_depth, random_state=0, n_estimators=n_estimators)
        
        classifier.fit(X_full, y_full)

    if is_vid_vol:
        pred_labels = []

        with progrange(image.shape[0]) as vshp:
            for z in vshp: 
                ref_frame = image[z]

                feature_stack = generate_feature_stack(ref_frame, sigma_level=sigma_level)
                X = feature_stack.T

                y_pred = classifier.predict(X)
                pred_mask = y_pred.reshape(ref_frame.shape)
            
                pred_labels.append(pred_mask)

            return np.stack(pred_labels)
    
    else:         
        result_1d = classifier.predict(feature_stack.T)

        return result_1d.reshape(ref_frame.shape)        
#endregion 

#region Gradient Boosting 

@timing
def gradient_boost(image, annotation, max_depth: int = 2, sigma_level: int = 1, is_vid_vol: bool = False):
    if image.ndim > 3:
        image = convert2grey(image)

    annotation = extract_labels(annotation)

    if image.ndim == 2:
        image = np.expand_dims(image, axis=0)

    X_list = []
    y_list = []

    with progrange(annotation.shape[0]) as shp:
        for j in shp:
            ref_frame = image[j]
            anno_frame = annotation[j]

            pixel_features = glcm_texture(ref_frame)
            X, y = format_data(pixel_features, anno_frame)

            print(f"Frame {j} - Unique labels in y:", np.unique(y))

            X_list.append(X)
            y_list.append(y)

        X_full = np.vstack(X_list)
        y_full = np.hstack(y_list)

        print("Final training labels:", np.unique(y_full))

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_full)

        assert_gpu = torch.cuda.is_available()

    if assert_gpu:
        print("Using GPU:", torch.cuda.get_device_name())

        # Convert to NumPy before creating DMatrix
        dtrain = xgb.DMatrix(cp.asnumpy(X_full.astype(np.float32)), label=cp.asnumpy(y_encoded))
        params = {
            'max_depth': max_depth,
            'device': 'cuda',
            'objective': 'multi:softmax',
            'num_class': len(np.unique(y_encoded))
        }
        classifier = xgb.train(params, dtrain, num_boost_round=10)
    else:
        dtrain = xgb.DMatrix(X_full.astype(np.float32), label=y_encoded)
        params = {
            'max_depth': max_depth,
            'device': 'cpu',
            'objective': 'multi:softmax',
            'num_class': len(np.unique(y_encoded))
        }
        classifier = xgb.train(params, dtrain, num_boost_round=10)

    if is_vid_vol:
        pred_labels = []

        with progrange(image.shape[0]) as vshp:
            for z in vshp:
                ref_frame = image[z]

                pixel_features = glcm_texture(ref_frame)
                X = pixel_features.T

                dtest = xgb.DMatrix(cp.asnumpy(X.astype(np.float32)) if assert_gpu else X.astype(np.float32))
                y_pred_encode = classifier.predict(dtest)
                y_pred = label_encoder.inverse_transform(y_pred_encode.astype(int))
                pred_mask = y_pred.reshape(ref_frame.shape)

                pred_labels.append(pred_mask)

            return np.stack(pred_labels)

    else:
        pixel_features = glcm_texture(image[0])
        X_final = pixel_features.T
        dtest = xgb.DMatrix(cp.asnumpy(X_final.astype(np.float32)) if assert_gpu else X_final.astype(np.float32))
        result_1d = classifier.predict(dtest)
        return label_encoder.inverse_transform(result_1d.astype(int)).reshape(image[0].shape)
#endregion 

#region Kmeans 
@timing
def kmeans_hsv_grey(image, viewer=None, colourspace: str="", n_clusters: int=2, init: str='k-means++',
                     max_iter: int=300, algorithm: str='lloyd', 
                     gauss_sigma: int=1, isolate: bool=False, channel_combo: str='hv'):
    if check_lif_image(image):
        image = get_current_slice(image, viewer)
    elif hasattr(image, 'data'):
        image = np.array(image.data)
    else:
        image = np.array(image)

    if colourspace == 'Greyscale':
        image = convert2grey(image)

        blurred = gaussian(image, sigma=gauss_sigma)
        flat_img = blurred.reshape(-1, 1)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42,
                        init=init, max_iter=max_iter, algorithm=algorithm,
                        n_init='auto').fit(flat_img)

        labels = kmeans.labels_
        centers = kmeans.cluster_centers_

        label_image = labels.reshape(image.shape[:2])
                                                 
        isolated_clusters = []
        if isolate:
            for i in range(n_clusters):
                cluster_mask = (label_image == i).astype(np.uint8)
                isolated_clusters.append(cluster_mask)

    elif colourspace == 'HSV':
        if image.ndim == 3:
            image = rgb2hsv(image)
        elif image.ndim <= 2:
            print(f"Error: Image is 2D - Got Dims: {image.ndim}")
            rgb = gray2rgb(image)
            image = rgb2hsv(rgb)

        blurred = gaussian(image, sigma=gauss_sigma)
        
        #Access colour channel - cycle through h,s and v via 0-2
        h_channel = blurred[:,:,0]
        s_channel = blurred[:,:,1]
        v_channel = blurred[:,:,2]

        hs = np.stack((h_channel, s_channel), axis = -1)
        sv = np.stack((s_channel, v_channel), axis = -1)
        hv = np.stack((h_channel, v_channel), axis = -1)

        combo_choice = {
            'hs': hs,
            'sv': sv,
            'hv': hv
        }

        channel_data = combo_choice[channel_combo] 

        channel_data = channel_data.reshape((-1, 2))

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, init=init,
                        max_iter=max_iter, algorithm=algorithm, n_init='auto').fit(channel_data)

        labels = kmeans.labels_
        centers = kmeans.cluster_centers_

        label_image = labels.reshape(image.shape[:2])
                                                    
        isolated_clusters = []
        if isolate:
            for i in range(n_clusters):
                cluster_mask = (label_image == i).astype(np.uint8)
                isolated_clusters.append(cluster_mask)

    return label_image, isolated_clusters
#endregion 

#region Kmeans Grey
def check_colspace_dims(image):
    if len(image.shape) == 3:
        return True
    return False

def convert2grey_video(image, verbose=True):
    try:
        if check_colspace_dims(image):
            if verbose:
                print(f"Error input must be grayscale, got dims: {image.shape}\n")
            gray = rgb2gray(image)
            if verbose:
                print(f"New dims: {gray.shape}")
            return gray
        else:
            if verbose:
                print("Image is already grayscale")
            return image
    except Exception as e:
        if verbose:
            print(f"An error occurred: {e}")
        return image
@timing
def kmeans_greyscale(layer:Image, n_clusters: int=2, init: str='k-means++',
                     max_iter: int=300, algorithm: str='lloyd', gauss_sigma: int=1, isolate: bool=False,
                     viewer=None):
    image = np.array(layer.data) 

    if viewer is not None and layer is not None and check_lif_image(layer):
        image = get_current_slice(image, viewer)
        image = np.array(image) 

    image = convert2grey_video(image, verbose=False)

    original_shape = image.shape 

    blurred = gaussian(image, sigma=gauss_sigma)
    flat_img = blurred.reshape(-1, 1)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42,
                    init=init, max_iter=max_iter, algorithm=algorithm,
                    n_init='auto').fit(flat_img)

    labels = kmeans.labels_
    centers = kmeans.cluster_centers_

    label_image = labels.reshape(original_shape)

    return label_image, centers
#endregion