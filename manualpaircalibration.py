# conducts the stereo calibration with 

import cv2 as cv
import numpy as np
import os
import yaml 
import glob

calibration_settings = {}

def parse_settings(filename):
    global calibration_settings
    
    print(f'Using calibration settings from: {filename}')
    with open(filename, 'r') as f:
        calibration_settings = yaml.safe_load(f)

    print("settings loaded")

def load_camera_intrinsics(camera_name):
    
    filepath = os.path.join('camera_parameters', f'{camera_name}_intrinsics.dat')
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
    
    mtx = []
    dist = []
    
    # Parse the intrinsic matrix
    # Assuming 'intrinsic:' is followed by 3 lines of matrix data
    intrinsic_start_idx = lines.index('intrinsic:\n')
    for i in range(1, 4): # Read 3 lines for 3x3 matrix
        mtx.append(list(map(float, lines[intrinsic_start_idx + i].strip().split())))
    mtx = np.array(mtx, dtype=np.float32)

    # Parse the distortion coefficients
    # Assuming 'distortion:' is followed by 1 line of distortion data
    distortion_start_idx = lines.index('distortion:\n')
    dist = np.array(list(map(float, lines[distortion_start_idx + 1].strip().split())), dtype=np.float32).reshape(1, -1)
    
    print(f"Loaded intrinsics for {camera_name}:")
    print("Matrix:\n", mtx)
    print("Distortion:\n", dist)

    return mtx, dist

# Function to save stereo calibration results (R and T)
def save_stereo_calibration_parameters(R, T, camera0_name='camera0', camera1_name='camera1'):
    # Create folder if it does not exist
    if not os.path.exists('camera_parameters'):
        os.mkdir('camera_parameters')

    # Save R and T for camera0 to camera1 transformation
    stereo_cal_filename = os.path.join('camera_parameters', f'{camera1_name}_rot_trans.dat')
    with open(stereo_cal_filename, 'w') as outf:
        outf.write('R:\n')
        for l in R:
            for en in l:
                outf.write(str(en) + ' ')
            outf.write('\n')

        outf.write('T:\n')
        for l in T:
            for en in l:
                outf.write(str(en) + ' ')
            outf.write('\n')
    print(f"Stereo calibration (R, T from {camera0_name} to {camera1_name}) saved to {stereo_cal_filename}")


# open paired calibration frames and stereo calibrate for cam0 to cam1 coorindate transformations
def stereo_calibrate(mtx0, dist0, mtx1, dist1, frames_prefix_c0, frames_prefix_c1):
    # read the synched frames
    c0_images_names = sorted(glob.glob(frames_prefix_c0))
    c1_images_names = sorted(glob.glob(frames_prefix_c1))

    if not c0_images_names or not c1_images_names:
        print(f"Error: No image files found for prefixes: {frames_prefix_c0} and {frames_prefix_c1}.")
        print("Please ensure the 'frames_pair' directory exists and contains images like 'camera0_X.png' and 'camera1_X.png'.")
        return None, None

    # open images and filter out any that couldn't be loaded
    c0_images = []
    c1_images = []
    
    # Ensure we only process pairs that successfully load
    for imname0, imname1 in zip(c0_images_names, c1_images_names):
        img0 = cv.imread(imname0, 1)
        img1 = cv.imread(imname1, 1)
        if img0 is not None and img1 is not None:
            c0_images.append(img0)
            c1_images.append(img1)

    if not c0_images or not c1_images:
        print("No valid image pairs found after loading. Cannot perform stereo calibration.")
        return None, None

    # change this if stereo calibration not good.
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 300, 0.0001)

    # calibration pattern settings
    rows = calibration_settings['checkerboard_rows']
    columns = calibration_settings['checkerboard_columns']
    world_scaling = calibration_settings['checkerboard_box_size_scale']

    # coordinates of squares in the checkerboard world space
    objp = np.zeros((rows*columns,3), np.float32)
    objp[:,:2] = np.mgrid[0:rows,0:columns].T.reshape(-1,2)
    objp = world_scaling * objp

    # frame dimensions. Frames should be the same size.
    # We take the dimensions from the first successfully loaded image
    width = c0_images[0].shape[1]
    height = c0_images[0].shape[0]

    # Pixel coordinates of checkerboards
    imgpoints0 = [] # 2d points in image plane for camera 0
    imgpoints1 = [] # 2d points in image plane for camera 1

    # coordinates of the checkerboard in checkerboard world space.
    objpoints = [] # 3d point in real world space

    print("\n Starting Stereo calibration process")

    for frame0, frame1 in zip(c0_images, c1_images):
        gray1 = cv.cvtColor(frame0, cv.COLOR_BGR2GRAY)
        gray2 = cv.cvtColor(frame1, cv.COLOR_BGR2GRAY)
        #cv.imshow('camera0', gray1)
        
        c_ret1, corners1 = cv.findChessboardCorners(gray1, (rows, columns), None)
        c_ret2, corners2 = cv.findChessboardCorners(gray2, (rows, columns), None)

        if c_ret1 == True and c_ret2 == True:

            #corners1 = cv.cornerSubPix(gray1, corners1, (11, 11), (-1, -1), criteria)
            #corners2 = cv.cornerSubPix(gray2, corners2, (11, 11), (-1, -1), criteria)

            # draw corners and origin for visualization
            p0_c1 = corners1[0,0].astype(np.int32)
            p0_c2 = corners2[0,0].astype(np.int32)

            cv.putText(frame0, 'O', (p0_c1[0], p0_c1[1]), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 1)
            cv.drawChessboardCorners(frame0, (rows,columns), corners1, c_ret1)
            cv.imshow('camera0', frame0)

            cv.putText(frame1, 'O', (p0_c2[0], p0_c2[1]), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 1)
            cv.drawChessboardCorners(frame1, (rows,columns), corners2, c_ret2)
            cv.imshow('camera1', frame1)
            k = cv.waitKey(0)

            if k & 0xFF == ord('s'):
                print("Skipping")
                cv.destroyAllWindows()
                continue

            objpoints.append(objp)
            imgpoints0.append(corners1)
            imgpoints1.append(corners2)
            print("object points (first 7 row):\n", objp[:7])
            print("image points (first 7 rows):\ncamera 1:\n", corners1[:7], "\ncamera 2\n")
            print(corners2[:7])
            
            cv.destroyAllWindows()


    # Perform stereo calibration
    # CALIB_FIX_INTRINSIC flag means we are using pre-calibrated intrinsic matrices
    stereocalibration_flags = cv.CALIB_FIX_INTRINSIC 
    ret, CM0, distC0, CM1, distC1, R, T, E, F = cv.stereoCalibrate(objpoints, imgpoints0, imgpoints1, mtx0, dist0,
                                                                 mtx1, dist1, (width, height), criteria = criteria, flags = stereocalibration_flags)

    print('\nStereo calibration RMSE: ', ret)
    print('Rotation matrix (R):\n', R)
    print('Translation vector (T):\n', T)

    cv.destroyAllWindows()
    return R, T

# Converts Rotation matrix R and Translation vector T into a homogeneous representation matrix
def _make_homogeneous_rep_matrix(R, t):
    P = np.zeros((4,4))
    P[:3,:3] = R
    P[:3, 3] = t.reshape(3)
    P[3,3] = 1
    return P

# Turn camera calibration data into projection matrix
def get_projection_matrix(cmtx, R, T):
    P = cmtx @ _make_homogeneous_rep_matrix(R, T)[:3,:]
    return P


if __name__ == '__main__':
    
    settings_file = 'calibration_settings.yaml' 
    parse_settings(settings_file)

    print("\n loading intrinsic params")
    mtx0, dist0 = load_camera_intrinsics('camera0')
    mtx1, dist1 = load_camera_intrinsics('camera1')

    frames_prefix_c0 = os.path.join('frames_pair', 'camera0_*.png')
    frames_prefix_c1 = os.path.join('frames_pair', 'camera1_*.png')

    print("\n Starting stereo calibration")
    R, T = stereo_calibrate(mtx0, dist0, mtx1, dist1, frames_prefix_c0, frames_prefix_c1)

    if R is not None and T is not None:
        print("\n stereo calibration done")
        save_stereo_calibration_parameters(R, T)