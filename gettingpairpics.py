# takes pictures every 5 seconds after the spacebar is pressed to start the process (extrinsic)

import cv2 as cv
import os
import time

calibration_settings = {
    'camera0': 1,  
    'camera1': 0,  
    'frame_width': 1280,
    'frame_height': 720,
    'view_resize': 1.5
}


def take_paired_calibration_frames_on_keypress(camera0_name, camera1_name, num_frames_to_save=10):

    cap0 = cv.VideoCapture(calibration_settings[camera0_name])
    cap1 = cv.VideoCapture(calibration_settings[camera1_name])

    # Check if cameras opened successfully
    if not cap0.isOpened():
        print(f"Could not open camera {camera0_name} (device ID: {calibration_settings[camera0_name]})")
        return False
    if not cap1.isOpened():
        print(f"Could not open camera {camera1_name} (device ID: {calibration_settings[camera1_name]})")
        return False

    # Set camera resolutions
    width = calibration_settings['frame_width']
    height = calibration_settings['frame_height']
    cap0.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap0.set(cv.CAP_PROP_FRAME_HEIGHT, height)
    cap1.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap1.set(cv.CAP_PROP_FRAME_HEIGHT, height)

    saved_count = 0
    capturing_started = False  # Flag to indicate if automatic capture has started
    last_capture_time = time.time() # Initialize with current time

    print(f"\nReady to capture {num_frames_to_save} paired frames.")
    print("Press SPACEBAR to START automatic capture. Press ESC to quit.")

    while True:
        ret0, frame0 = cap0.read()
        ret1, frame1 = cap1.read()

        if not ret0 or not ret1:
            print('Cameras not returning video data. Exiting capture loop.')
            break 

        # Resize for display
        view_resize = calibration_settings['view_resize']
        frame0_small = cv.resize(frame0, None, fx=1./view_resize, fy=1./view_resize)
        frame1_small = cv.resize(frame1, None, fx=1./view_resize, fy=1./view_resize)

        # Display instructions and progress
        if not capturing_started:
            cv.putText(frame0_small, f"Saved: {saved_count}/{num_frames_to_save}", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
            cv.putText(frame0_small, "Press SPACE to START", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (255,255,0), 1)
            cv.putText(frame1_small, f"Saved: {saved_count}/{num_frames_to_save}", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
            cv.putText(frame1_small, "Press SPACE to START", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (255,255,0), 1)
        else:
            cv.putText(frame0_small, f"Capturing... Saved: {saved_count}/{num_frames_to_save}", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
            cv.putText(frame0_small, f"Next in: {5 - int(time.time() - last_capture_time)}s", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (255,255,0), 1)
            cv.putText(frame1_small, f"Capturing... Saved: {saved_count}/{num_frames_to_save}", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
            cv.putText(frame1_small, f"Next in: {5 - int(time.time() - last_capture_time)}s", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (255,255,0), 1)
        
        cv.imshow(f'{camera0_name} - Live Feed', frame0_small)
        cv.imshow(f'{camera1_name} - Live Feed', frame1_small)
        
        k = cv.waitKey(1) & 0xFF 

        if k == 27: # ESC key
            print("ESC pressed. Exiting frame capture.")
            break

        if not capturing_started and k == 32: # Initial SPACEBAR press to start automatic capture
            capturing_started = True
            print("Automatic capture started. Moving chessboard through the volume.")
            # Capture the first frame immediately upon spacebar press
            if saved_count < num_frames_to_save:
                print(f"Capturing frame {saved_count+1} (initial)...")
                savename0 = os.path.join('frames_pair', camera0_name + '_' + str(saved_count) + '.png')
                cv.imwrite(savename0, frame0)
                savename1 = os.path.join('frames_pair', camera1_name + '_' + str(saved_count) + '.png')
                cv.imwrite(savename1, frame1)
                saved_count += 1
                last_capture_time = time.time() # Reset timer for next capture
        
        # Automatic capture logic
        if capturing_started and saved_count < num_frames_to_save and (time.time() - last_capture_time) >= 5.0:
            print(f"Capturing frame {saved_count+1}...")
            savename0 = os.path.join('frames_pair', camera0_name + '_' + str(saved_count) + '.png')
            cv.imwrite(savename0, frame0)
            savename1 = os.path.join('frames_pair', camera1_name + '_' + str(saved_count) + '.png')
            cv.imwrite(savename1, frame1)
            saved_count += 1
            last_capture_time = time.time() # Reset timer for next capture

        if saved_count >= num_frames_to_save:
            print(f"Successfully captured {num_frames_to_save} paired frames.")
            break

    cap0.release() 
    cap1.release()
    cv.destroyAllWindows() 
    
    return saved_count == num_frames_to_save 


if __name__ == '__main__':
    cam0_name = 'camera0'
    cam1_name = 'camera1'

    if take_paired_calibration_frames_on_keypress(cam0_name, cam1_name, num_frames_to_save=15): 
        print("\nPaired image capture complete.")
    else:
        print("\nPaired image capture incomplete or failed.")