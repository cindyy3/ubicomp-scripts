# each time spacebar is pressed, it starts a 5 second countdown and then takes the picture at the end
# (pair calibration)

import cv2 as cv
import os
import time

calibration_settings = {
    'camera0': 0,  
    'camera1': 1,  
    'frame_width': 1280,
    'frame_height': 720,
    'view_resize': 1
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
    countdown_active = False
    countdown_start_time = 0

    print(f"\nReady to capture {num_frames_to_save} paired frames.")
    print("Press SPACEBAR to start countdown for capture. Press ESC to quit.")

    while True:
        ret0, frame0 = cap0.read()
        ret1, frame1 = cap1.read()

        if not ret0 or not ret1:
            print('Cameras not returning video data. Exiting capture loop.')
            break 

        frame0 = cv.rotate(frame0, cv.ROTATE_90_CLOCKWISE)
        frame1 = cv.rotate(frame1, cv.ROTATE_90_CLOCKWISE)
        # Resize for display
        view_resize = calibration_settings['view_resize']
        frame0_small = cv.resize(frame0, None, fx=1./view_resize, fy=1./view_resize)
        frame1_small = cv.resize(frame1, None, fx=1./view_resize, fy=1./view_resize)

        # Display instructions and progress
        cv.putText(frame0_small, f"Saved: {saved_count}/{num_frames_to_save}", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
        cv.putText(frame1_small, f"Saved: {saved_count}/{num_frames_to_save}", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)

        if not countdown_active:
            cv.putText(frame0_small, "Press SPACE to capture", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (255,255,0), 1)
            cv.putText(frame1_small, "Press SPACE to capture", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (255,255,0), 1)
        else:
            remaining_time = int(3 - (time.time() - countdown_start_time))
            if remaining_time > 0:
                cv.putText(frame0_small, f"Capturing in: {remaining_time}s", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (255,255,0), 1)
                cv.putText(frame1_small, f"Capturing in: {remaining_time}s", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (255,255,0), 1)
            else:
                cv.putText(frame0_small, "Capturing NOW!", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 2)
                cv.putText(frame1_small, "Capturing NOW!", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (0,0,255), 2)
        
        cv.imshow(f'{camera0_name} - Live Feed', frame0_small)
        cv.imshow(f'{camera1_name} - Live Feed', frame1_small)
        
        k = cv.waitKey(1) & 0xFF 

        if k == 27:
            print("ESC pressed. Exiting frame capture.")
            break

        if k == 32 and not countdown_active: # SPACEBAR press to start countdown
            countdown_active = True
            countdown_start_time = time.time()
            print("Countdown started...")
        
        # Capture logic after countdown
        if countdown_active and (time.time() - countdown_start_time) >= 5.0:
            if saved_count < num_frames_to_save:
                print(f"Capturing frame {saved_count+1}...")
                savename0 = os.path.join('frames_pair', camera0_name + '_' + str(saved_count) + '.png')
                cv.imwrite(savename0, frame0)
                savename1 = os.path.join('frames_pair', camera1_name + '_' + str(saved_count) + '.png')
                cv.imwrite(savename1, frame1)
                saved_count += 1
                countdown_active = False
            else:
                print(f"Successfully captured {num_frames_to_save} paired frames.")
                break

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

    if take_paired_calibration_frames_on_keypress(cam0_name, cam1_name, num_frames_to_save=10): 
        print("\ndone")