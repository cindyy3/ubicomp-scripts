# conducts the intrinsic calibration with given files

import cv2 as cv
import numpy as np
import os
import yaml 


calibration_settings = {}

def parse_settings(filename):
    global calibration_settings
    if not os.path.exists(filename):
        print('File does not exist:', filename)
        quit()
    
    print(f'Using calibration settings from: {filename}')
    with open(filename, 'r') as f:
        calibration_settings = yaml.safe_load(f)

    print("settings loaded")


def calibrate_camera_from_images(image_paths):

    #read all frames
    images = [cv.imread(imname, 1) for imname in image_paths]
    

    #criteria used by checkerboard pattern detector. same as calib.py
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 0.001)

    # getting and storing all settings
    rows = calibration_settings['checkerboard_rows']
    columns = calibration_settings['checkerboard_columns']
    world_scaling = calibration_settings['checkerboard_box_size_scale']

    # coordinates of squares in the checkerboard world space. same as calib.py
    objp = np.zeros((rows * columns, 3), np.float32)
    objp[:, :2] = np.mgrid[0:rows, 0:columns].T.reshape(-1, 2)
    objp = world_scaling* objp

    # lists to store obj points and img points
    # oordinates of the checkerboard in checkerboard world space.
    objpoints = []  # 3D points in real world space
    # pixel coordinates of checkerboards
    imgpoints = []  # 2D points in image plane

    # Determine image size from the first valid loaded image
    # used for cv.calibrateCamera
    img_width = images[0].shape[0]
    img_height = images[0].shape[1]

    print("\n Starting Checkerboard Detection for Calibration")
    print(f"processing images of size: {img_width}x{img_height}")

    for i, frame in enumerate(images):

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) # converts to grayscale bc most cv algorithms only need lightness/darkness info

        # find the checkerboard
        ret, corners = cv.findChessboardCorners(gray, (rows, columns), None)

        if ret == True:
            #Convolution size used to improve corner detection. Don't make this too large.
            conv_size = (11, 11)

            #opencv can attempt to improve the checkerboard coordinates
            # (algorithm to make sure all the centers of the corners are found more precisely)
            corners = cv.cornerSubPix(gray, corners, conv_size, (-1, -1), criteria)
            cv.drawChessboardCorners(frame, (rows,columns), corners, ret) # visualization
            cv.putText(frame, 'If detected points are poor, press "s" to skip this sample', (25, 25), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 1)

            cv.imshow('img', frame)
            k = cv.waitKey(0)

            if k & 0xFF == ord('s'):
                print('skipping')
                continue

            objpoints.append(objp)
            imgpoints.append(corners)

            print(f"\n Data for Image: {os.path.basename(image_paths[i] if i < len(image_paths) else f'Frame {i}')}")
            print("object points first 7 rows:\n", objp[:7])
            print("image points first 7 rows:\n", corners[:7]) # only some of the rows bc printing all 70 coords might be too much
        else:
            print("couldn't find checkerboard")

    cv.destroyAllWindows()

    print("performing the calibrateCamera function")
    
    # built in function
    ret, cmtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, (img_width, img_height), None, None) # main part

    print('\n Calibration Results')
    print('RMSE:', ret)
    print('Camera Matrix (cmtx):\n', cmtx)
    print('Distortion Coefficients (dist):\n', dist)

    return cmtx, dist

def save_camera_intrinsics(camera_matrix, distortion_coefs, camera_name):

    #create folder if it does not exist
    if not os.path.exists('camera_parameters'):
        os.mkdir('camera_parameters')

    out_filename = os.path.join('camera_parameters', camera_name + '_intrinsics.dat')
    print(f"Saving intrinsics for {camera_name} to {out_filename}")
    with open(out_filename, 'w') as outf:
        outf.write('intrinsic:\n')
        for l in camera_matrix:
            for en in l:
                outf.write(str(en) + ' ')
            outf.write('\n')

        outf.write('distortion:\n')
        for en in distortion_coefs[0]: # dist is usually a (1, N) array, so [0] gets the inner array
            outf.write(str(en) + ' ')
        outf.write('\n')

if __name__ == '__main__':
    
    settings_file = 'calibration_settings.yaml' 

    parse_settings(settings_file)
    
    image_files_to_calibrate = [
    ]

    for i in range(10):
        filename = f"camera1_{i}.png"
        full_path = os.path.join('frames', filename)
        image_files_to_calibrate.append(full_path)

    cmtx, dists = calibrate_camera_from_images(image_files_to_calibrate)

    if cmtx is not None and dists is not None:
        save_camera_intrinsics(cmtx, dists, 'camera1')

    if cmtx is not None:
        print("calibration done")
    else:
        print("fail")