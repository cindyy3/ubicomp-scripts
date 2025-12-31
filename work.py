import cv2 as cv
import glob
import numpy as np
import sys
from scipy import linalg
import yaml
import os
import time # Ensure time module is imported for capture interval

#This will contain the calibration settings from the calibration_settings.yaml file
calibration_settings = {}

#Given Projection matrices P1 and P2, and pixel coordinates point1 and point2, return triangulated 3D point.
def DLT(P1, P2, point1, point2):

    A = [point1[1]*P1[2,:] - P1[1,:],
         P1[0,:] - point1[0]*P1[2,:],
         point2[1]*P2[2,:] - P2[1,:],
         P2[0,:] - point2[0]*P2[2,:]
        ]
    A = np.array(A).reshape((4,4))

    B = A.transpose() @ A
    U, s, Vh = linalg.svd(B, full_matrices = False)

    #print('Triangulated point: ')
    #print(Vh[3,0:3]/Vh[3,3])
    return Vh[3,0:3]/Vh[3,3]


#Open and load the calibration_settings.yaml file
def parse_calibration_settings_file(filename):
    
    global calibration_settings

    if not os.path.exists(filename):
        print('File does not exist:', filename)
        quit()
    
    print('Using for calibration settings: ', filename)

    with open(filename) as f:
        calibration_settings = yaml.safe_load(f)

    #rudimentray check to make sure correct file was loaded
    if 'camera0' not in calibration_settings.keys():
        print('camera0 key was not found in the settings file. Check if correct calibration_settings.yaml file was passed')
        quit()


# Load camera intrinsic parameters from file
def load_camera_intrinsics(camera_name):
    """
    Loads camera intrinsic matrix and distortion coefficients from a .dat file.
    """
    in_filename = os.path.join('camera_parameters', camera_name + '_intrinsics.dat')
    
    if not os.path.exists(in_filename):
        print(f"Error: Intrinsic calibration file '{in_filename}' not found.")
        print("Please ensure you have run intrinsic calibration for this camera and the file exists.")
        quit()

    cmtx = []
    dist = []
    with open(in_filename, 'r') as f:
        reading_intrinsic = False
        reading_distortion = False
        for line in f:
            line = line.strip()
            if line == 'intrinsic:':
                reading_intrinsic = True
                reading_distortion = False
                continue
            if line == 'distortion:':
                reading_distortion = True
                reading_intrinsic = False
                continue

            if reading_intrinsic and line:
                cmtx.append([float(x) for x in line.split()])
            elif reading_distortion and line:
                dist.append([float(x) for x in line.split()])
    
    cmtx = np.array(cmtx, dtype=np.float32)
    dist = np.array(dist, dtype=np.float32)

    print(f'Loaded intrinsic parameters for {camera_name}:')
    print('Camera Matrix:\n', cmtx)
    print('Distortion Coeffs:\n', dist)
    return cmtx, dist


#open both cameras and take calibration frames
def save_frames_two_cams(camera0_name, camera1_name):

    #create frames directory
    if not os.path.exists('frames_pair'):
        os.mkdir('frames_pair')
        print("Created 'frames_pair' directory for stereo calibration images.")

    #settings for taking data
    view_resize = calibration_settings['view_resize']
    cooldown_time = calibration_settings['cooldown']    
    number_to_save = calibration_settings['stereo_calibration_frames']

    #open the video streams
    cap0 = cv.VideoCapture(calibration_settings[camera0_name])
    cap1 = cv.VideoCapture(calibration_settings[camera1_name])

    #set camera resolutions
    width = calibration_settings['frame_width']
    height = calibration_settings['frame_height']
    cap0.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap0.set(cv.CAP_PROP_FRAME_HEIGHT, height)
    cap1.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap1.set(cv.CAP_PROP_FRAME_HEIGHT, height)

    # Get the actual resolution the cameras are providing (they might not exactly match request)
    actual_cap0_width = int(cap0.get(cv.CAP_PROP_FRAME_WIDTH))
    actual_cap0_height = int(cap0.get(cv.CAP_PROP_FRAME_HEIGHT))
    actual_cap1_width = int(cap1.get(cv.CAP_PROP_FRAME_WIDTH))
    actual_cap1_height = int(cap1.get(cv.CAP_PROP_FRAME_HEIGHT))

    print(f"Camera 0 actual capture resolution: {actual_cap0_width}x{actual_cap0_height}")
    print(f"Camera 1 actual capture resolution: {actual_cap1_width}x{actual_cap1_height}")


    cooldown = cooldown_time
    start = False
    saved_count = 0
    last_capture_time = time.time() # For automatic capture timing
    
    print(f"\nReady to capture {number_to_save} paired frames for stereo calibration.")
    print("Press SPACEBAR to START automatic capture. Press ESC to quit.")
    print(f"Images will be saved at camera's capture resolution ({actual_cap0_width}x{actual_cap0_height}).")


    while True:

        ret0, frame0 = cap0.read()
        ret1, frame1 = cap1.read()

        if not ret0 or not ret1:
            print('Cameras not returning video data. Exiting...')
            break # Use break for clean exit

        # It's important to resize frames consistently before processing,
        # even if not for saving, to ensure they match resolution used in calibration.
        frame0 = cv.resize(frame0, (width, height))
        frame1 = cv.resize(frame1, (width, height))
        frame0_small = cv.resize(frame0, None, fx=1./view_resize, fy=1./view_resize)
        frame1_small = cv.resize(frame1, None, fx=1./view_resize, fy=1./view_resize)

        # Display instructions and progress
        current_time = time.time()
        should_capture = False

        if not start:
            cv.putText(frame0_small, "Make sure both cameras can see the pattern", (25,50), cv.FONT_HERSHEY_COMPLEX, 0.7, (0,0,255), 1)
            cv.putText(frame0_small, "Press SPACEBAR to START collection", (25,100), cv.FONT_HERSHEY_COMPLEX, 0.7, (0,0,255), 1)
            cv.putText(frame1_small, "Make sure both cameras can see the pattern", (25,50), cv.FONT_HERSHEY_COMPLEX, 0.7, (0,0,255), 1)
            cv.putText(frame1_small, "Press SPACEBAR to START collection", (25,100), cv.FONT_HERSHEY_COMPLEX, 0.7, (0,0,255), 1)
        else: # If capturing has started
            remaining_time = max(0, int(cooldown_time - (current_time - last_capture_time)))
            cv.putText(frame0_small, f"Collecting... Saved: {saved_count}/{number_to_save}", (25,50), cv.FONT_HERSHEY_COMPLEX, 0.7, (0,255,0), 1)
            cv.putText(frame0_small, f"Next in: {remaining_time}s", (25,100), cv.FONT_HERSHEY_COMPLEX, 0.7, (255,255,0), 1)
            cv.putText(frame1_small, f"Collecting... Saved: {saved_count}/{number_to_save}", (25,50), cv.FONT_HERSHEY_COMPLEX, 0.7, (0,255,0), 1)
            cv.putText(frame1_small, f"Next in: {remaining_time}s", (25,100), cv.FONT_HERSHEY_COMPLEX, 0.7, (255,255,0), 1)


        cv.imshow('Camera 0 Live Feed', frame0_small)
        cv.imshow('Camera 1 Live Feed', frame1_small)
        k = cv.waitKey(1)
        
        if k == 27: # ESC key
            print("ESC pressed. Exiting frame capture.")
            break

        if not start and k == 32: # Initial SPACEBAR press to start automatic capture
            start = True
            should_capture = True
            print("Automatic capture started for stereo calibration. Move chessboard through the volume.")
        elif start and saved_count < number_to_save and (current_time - last_capture_time) >= cooldown_time:
            should_capture = True
        
        if should_capture and saved_count < number_to_save:
            print(f"Capturing paired frame {saved_count+1}...")
            
            savename0 = os.path.join('frames_pair', camera0_name + '_' + str(saved_count) + '.png')
            cv.imwrite(savename0, frame0)

            savename1 = os.path.join('frames_pair', camera1_name + '_' + str(saved_count) + '.png')
            cv.imwrite(savename1, frame1)

            saved_count += 1
            last_capture_time = current_time # Reset timer for next capture

        if saved_count >= number_to_save:
            print(f"Successfully captured {number_to_save} paired frames.")
            break

    cap0.release()
    cap1.release()
    cv.destroyAllWindows()


#open paired calibration frames and stereo calibrate for cam0 to cam1 coorindate transformations
def stereo_calibrate(mtx0, dist0, mtx1, dist1, frames_prefix_c0, frames_prefix_c1):
    #read the synched frames
    c0_images_names = sorted(glob.glob(frames_prefix_c0))
    c1_images_names = sorted(glob.glob(frames_prefix_c1))

    if len(c0_images_names) == 0 or len(c1_images_names) == 0:
        print("No stereo image pairs found. Please capture frames using save_frames_two_cams first.")
        quit()
    if len(c0_images_names) != len(c1_images_names):
        print("Mismatched number of stereo images between cameras. Ensure same number of frames.")
        quit()


    #open images
    c0_images = [cv.imread(imname, 1) for imname in c0_images_names]
    c1_images = [cv.imread(imname, 1) for imname in c1_images_names]

    #change this if stereo calibration not good.
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 0.001)

    #calibration pattern settings
    rows = calibration_settings['checkerboard_rows']
    columns = calibration_settings['checkerboard_columns']
    world_scaling = calibration_settings['checkerboard_box_size_scale']

    #coordinates of squares in the checkerboard world space
    objp = np.zeros((rows*columns,3), np.float32)
    objp[:,:2] = np.mgrid[0:rows,0:columns].T.reshape(-1,2)
    objp = world_scaling* objp

    #frame dimensions. Frames should be the same size.
    width = c0_images[0].shape[1]
    height = c0_images[0].shape[0]

    #Pixel coordinates of checkerboards
    imgpoints_left = [] # 2d points in image plane.
    imgpoints_right = []

    #coordinates of the checkerboard in checkerboard world space.
    objpoints = [] # 3d point in real world space

    print("\nDetecting chessboard corners in stereo image pairs. Press 's' to skip bad samples.")
    for i, (frame0, frame1) in enumerate(zip(c0_images, c1_images)):
        gray1 = cv.cvtColor(frame0, cv.COLOR_BGR2GRAY)
        gray2 = cv.cvtColor(frame1, cv.COLOR_BGR2GRAY)
        c_ret1, corners1 = cv.findChessboardCorners(gray1, (rows, columns), None)
        c_ret2, corners2 = cv.findChessboardCorners(gray2, (rows, columns), None)

        if c_ret1 == True and c_ret2 == True:

            corners1 = cv.cornerSubPix(gray1, corners1, (11, 11), (-1, -1), criteria)
            corners2 = cv.cornerSubPix(gray2, corners2, (11, 11), (-1, -1), criteria)

            p0_c1 = corners1[0,0].astype(np.int32)
            p0_c2 = corners2[0,0].astype(np.int32)

            display_frame0 = frame0.copy()
            display_frame1 = frame1.copy()

            cv.putText(display_frame0, 'O', (p0_c1[0], p0_c1[1]), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 1)
            cv.drawChessboardCorners(display_frame0, (rows,columns), corners1, c_ret1)
            cv.putText(display_frame0, f'Sample {i+1}. Press "s" to skip if detection is poor.', (25, 25), cv.FONT_HERSHEY_COMPLEX, 0.7, (0,0,255), 1)
            cv.imshow('Camera 0 - Corner Check', display_frame0)

            cv.putText(display_frame1, 'O', (p0_c2[0], p0_c2[1]), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 1)
            cv.drawChessboardCorners(display_frame1, (rows,columns), corners2, c_ret2)
            cv.putText(display_frame1, f'Sample {i+1}. Press "s" to skip if detection is poor.', (25, 25), cv.FONT_HERSHEY_COMPLEX, 0.7, (0,0,255), 1)
            cv.imshow('Camera 1 - Corner Check', display_frame1)
            
            k = cv.waitKey(0)

            if k & 0xFF == ord('s'):
                print(f'Skipping sample {i+1} due to poor detection.')
                continue

            objpoints.append(objp)
            imgpoints_left.append(corners1)
            imgpoints_right.append(corners2)
        else:
            print(f"Skipping sample {i+1}: Chessboard not detected in both images of the pair.")


    if not objpoints:
        print("No valid chessboard detections found for stereo calibration. Please ensure the chessboard is visible in both cameras for captured frames.")
        quit()

    stereocalibration_flags = cv.CALIB_FIX_INTRINSIC
    ret, CM1, dist0, CM2, dist1, R, T, E, F = cv.stereoCalibrate(objpoints, imgpoints_left, imgpoints_right, mtx0, dist0,
                                                                 mtx1, dist1, (width, height), criteria = criteria, flags = stereocalibration_flags)

    print('\nStereo Calibration RMSE: ', ret)
    print('Rotation (R) from Camera 0 to Camera 1:\n', R)
    print('Translation (T) from Camera 0 to Camera 1:\n', T)
    cv.destroyAllWindows()
    return R, T

#Converts Rotation matrix R and Translation vector T into a homogeneous representation matrix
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

# After calibrating, we can see shifted coordinate axes in the video feeds directly
def check_calibration(camera0_name, camera0_data, camera1_name, camera1_data, _zshift = 50.):
    
    cmtx0 = np.array(camera0_data[0])
    dist0 = np.array(camera0_data[1])
    R0 = np.array(camera0_data[2])
    T0 = np.array(camera0_data[3])
    cmtx1 = np.array(camera1_data[0])
    dist1 = np.array(camera1_data[1])
    R1 = np.array(camera1_data[2])
    T1 = np.array(camera1_data[3])

    P0 = get_projection_matrix(cmtx0, R0, T0)
    P1 = get_projection_matrix(cmtx1, R1, T1)

    #define coordinate axes in 3D space. These are just the usual coorindate vectors
    coordinate_points = np.array([[0.,0.,0.],
                                  [1.,0.,0.],
                                  [0.,1.,0.],
                                  [0.,0.,1.]])
    z_shift = np.array([0.,0.,_zshift]).reshape((1, 3))
    #increase the size of the coorindate axes and shift in the z direction
    draw_axes_points = 5 * coordinate_points + z_shift

    #project 3D points to each camera view manually. This can also be done using cv.projectPoints()
    #Note that this uses homogenous coordinate formulation
    pixel_points_camera0 = []
    pixel_points_camera1 = []
    for _p in draw_axes_points:
        X = np.array([_p[0], _p[1], _p[2], 1.])
        
        #project to camera0
        uv = P0 @ X
        uv = np.array([uv[0], uv[1]])/uv[2]
        pixel_points_camera0.append(uv)

        #project to camera1
        uv = P1 @ X
        uv = np.array([uv[0], uv[1]])/uv[2]
        pixel_points_camera1.append(uv)

    #these contain the pixel coorindates in each camera view as: (pxl_x, pxl_y)
    pixel_points_camera0 = np.array(pixel_points_camera0)
    pixel_points_camera1 = np.array(pixel_points_camera1)

    #open the video streams
    cap0 = cv.VideoCapture(calibration_settings[camera0_name])
    cap1 = cv.VideoCapture(calibration_settings[camera1_name])

    #set camera resolutions
    width = calibration_settings['frame_width']
    height = calibration_settings['frame_height']
    cap0.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap0.set(cv.CAP_PROP_FRAME_HEIGHT, height)
    cap1.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap1.set(cv.CAP_PROP_FRAME_HEIGHT, height)

    print("\nDisplaying live feed with projected coordinate axes to check calibration.")
    print("Look for the projected axes. They should align with the real-world axes on your chessboard.")
    print("Press ESC to exit this view.")

    while True:

        ret0, frame0 = cap0.read()
        ret1, frame1 = cap1.read()

        if not ret0 or not ret1:
            print('Video stream not returning frame data. Exiting...')
            break

        frame0 = cv.resize(frame0, (width, height))
        frame1 = cv.resize(frame1, (width, height))
        #follow RGB colors to indicate XYZ axes respectively
        colors = [(0,0,255), (0,255,0), (255,0,0)] # BGR format
        #draw projections to camera0
        origin = tuple(pixel_points_camera0[0].astype(np.int32))
        for col, _p in zip(colors, pixel_points_camera0[1:]):
            _p = tuple(_p.astype(np.int32))
            cv.line(frame0, origin, _p, col, 2)
        
        #draw projections to camera1
        origin = tuple(pixel_points_camera1[0].astype(np.int32))
        for col, _p in zip(colors, pixel_points_camera1[1:]):
            _p = tuple(_p.astype(np.int32))
            cv.line(frame1, origin, _p, col, 2)

        cv.imshow('Camera 0 - Live Check', frame0)
        cv.imshow('Camera 1 - Live Check', frame1)

        k = cv.waitKey(1)
        if k == 27: break

    cv.destroyAllWindows()
    cap0.release()
    cap1.release()


def get_world_space_origin(cmtx, dist, img_path):
    # This function is retained for completeness but is NOT called in the main execution block by default.
    print("get_world_space_origin not called by default in this script.")
    frame = cv.imread(img_path, 1)

    #calibration pattern settings
    rows = calibration_settings['checkerboard_rows']
    columns = calibration_settings['checkerboard_columns']
    world_scaling = calibration_settings['checkerboard_box_size_scale']

    #coordinates of squares in the checkerboard world space
    objp = np.zeros((rows*columns,3), np.float32)
    objp[:,:2] = np.mgrid[0:rows,0:columns].T.reshape(-1,2)
    objp = world_scaling* objp

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    ret, corners = cv.findChessboardCorners(gray, (rows, columns), None)

    cv.drawChessboardCorners(frame, (rows,columns), corners, ret)
    cv.putText(frame, "If you don't see detected points, try with a different image", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 1)
    cv.imshow('img', frame)
    cv.waitKey(0)

    ret, rvec, tvec = cv.solvePnP(objp, corners, cmtx, dist)
    R, _  = cv.Rodrigues(rvec) #rvec is Rotation matrix in Rodrigues vector form

    return R, tvec

def get_cam1_to_world_transforms(cmtx0, dist0, R_W0, T_W0, 
                                 cmtx1, dist1, R_01, T_01,
                                 image_path0,
                                 image_path1):
    # This function is retained for completeness but is NOT called in the main execution block by default.
    print("get_cam1_to_world_transforms not called by default in this script.")
    frame0 = cv.imread(image_path0, 1)
    frame1 = cv.imread(image_path1, 1)

    unitv_points = 5 * np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], dtype = 'float32').reshape((4,1,3))
    #axes colors are RGB format to indicate XYZ axes.
    colors = [(0,0,255), (0,255,0), (255,0,0)]

    #project origin points to frame 0
    points, _ = cv.projectPoints(unitv_points, R_W0, T_W0, cmtx0, dist0)
    points = points.reshape((4,2)).astype(np.int32)
    origin = tuple(points[0])
    for col, _p in zip(colors, points[1:]):
        _p = tuple(_p.astype(np.int32))
        cv.line(frame0, origin, _p, col, 2)

    #project origin points to frame1
    R_W1 = R_01 @ R_W0
    T_W1 = R_01 @ T_W0 + T_01
    points, _ = cv.projectPoints(unitv_points, R_W1, T_W1, cmtx1, dist1)
    points = points.reshape((4,2)).astype(np.int32)
    origin = tuple(points[0])
    for col, _p in zip(colors, points[1:]):
        _p = tuple(_p.astype(np.int32))
        cv.line(frame1, origin, _p, col, 2)

    cv.imshow('frame0', frame0)
    cv.imshow('frame1', frame1)
    cv.waitKey(0)

    return R_W1, T_W1


def save_extrinsic_calibration_parameters(R0, T0, R1, T1, prefix = ''):
    
    #create folder if it does not exist
    if not os.path.exists('camera_parameters'):
        os.mkdir('camera_parameters')

    camera0_rot_trans_filename = os.path.join('camera_parameters', prefix + 'camera0_rot_trans.dat')
    outf = open(camera0_rot_trans_filename, 'w')

    outf.write('R:\n')
    for l in R0:
        for en in l:
            outf.write(str(en) + ' ')
        outf.write('\n')

    outf.write('T:\n')
    for l in T0:
        for en in l:
            outf.write(str(en) + ' ')
        outf.write('\n')
    outf.close()

    #R1 and T1 are just stereo calibration returned values
    camera1_rot_trans_filename = os.path.join('camera_parameters', prefix + 'camera1_rot_trans.dat')
    outf = open(camera1_rot_trans_filename, 'w')

    outf.write('R:\n')
    for l in R1:
        for en in l:
            outf.write(str(en) + ' ')
        outf.write('\n')

    outf.write('T:\n')
    for l in T1:
        for en in l:
            outf.write(str(en) + ' ')
        outf.write('\n')
    outf.close()

    return R0, T0, R1, T1

if __name__ == '__main__':

    if len(sys.argv) != 2:
        print('Call with settings filename: "python3 calibrate.py calibration_settings.yaml"')
        quit()
    
    #Open and parse the settings file
    parse_calibration_settings_file(sys.argv[1])

    # --- Step 1: Load pre-existing intrinsic parameters ---
    print("\n--- Step 1: Loading Intrinsic Parameters ---")
    cmtx0, dist0 = load_camera_intrinsics('camera0') 
    cmtx1, dist1 = load_camera_intrinsics('camera1')

    # --- Step 2: Save calibration frames for both cameras simultaneously (Live Capture) ---
    print("\n--- Step 2: Capturing Paired Stereo Calibration Frames ---")
    save_frames_two_cams('camera0', 'camera1') #save simultaneous frames

    # --- Step 3: Use paired calibration pattern frames to obtain camera0 to camera1 rotation and translation ---
    print("\n--- Step 3: Performing Stereo Calibration ---")
    frames_prefix_c0 = os.path.join('frames_pair', 'camera0*')
    frames_prefix_c1 = os.path.join('frames_pair', 'camera1*')
    R, T = stereo_calibrate(cmtx0, dist0, cmtx1, dist1, frames_prefix_c0, frames_prefix_c1)


    # --- Step 4: Save calibration data where camera0 defines the world space origin. ---
    print("\n--- Step 4: Saving Extrinsic Parameters ---")
    #camera0 rotation and translation is identity matrix and zeros vector (World origin at Camera 0)
    R0 = np.eye(3, dtype=np.float32)
    T0 = np.array([0., 0., 0.]).reshape((3, 1))

    save_extrinsic_calibration_parameters(R0, T0, R, T) #this will write R and T to disk
    R1 = R; T1 = T #to avoid confusion, camera1 R and T are labeled R1 and T1
    
    # --- Step 5: Check your calibration makes sense with live view ---
    print("\n--- Step 5: Checking Calibration (Live View) ---")
    camera0_data = [cmtx0, dist0, R0, T0]
    camera1_data = [cmtx1, dist1, R1, T1]
    check_calibration('camera0', camera0_data, 'camera1', camera1_data, _zshift = 60.)


    """Optional. Define a different origin point and save the calibration data"""
    # To use this section, uncomment it. Ensure you provide valid image paths.
    # print("\n--- Optional: Defining a different world origin and saving transforms ---")
    # #get the world to camera0 rotation and translation
    # # You need to specify a sample image where the chessboard is visible for this.
    # R_W0, T_W0 = get_world_space_origin(cmtx0, dist0, os.path.join('frames_pair', 'camera0_0.png')) 
    # #get rotation and translation from world directly to camera1
    # R_W1, T_W1 = get_cam1_to_world_transforms(cmtx0, dist0, R_W0, T_W0,
    #                                           cmtx1, dist1, R1, T1, # Note: R1, T1 here are R_01, T_01
    #                                           os.path.join('frames_pair', 'camera0_0.png'),
    #                                           os.path.join('frames_pair', 'camera1_0.png'),)

    # #save rotation and translation parameters to disk
    # save_extrinsic_calibration_parameters(R_W0, T_W0, R_W1, T_W1, prefix = 'world_to_')