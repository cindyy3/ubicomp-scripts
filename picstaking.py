# TAKES PICTURES EVERY TIME SPACEBAR IS PRESSED (pair calibration)

import cv2 as cv
import os
import time # Needed for time.sleep()


calibration_settings = {
    'camera0': 0,  
    'camera1': 1,  
    'frame_width': 1280,
    'frame_height': 720,
    'view_resize': 2
}


def take_paired_calibration_frames_on_keypress(camera0_name, camera1_name, num_frames_to_save=10):

    # Open the video streams
    cap0 = cv.VideoCapture(calibration_settings[camera0_name])
    cap1 = cv.VideoCapture(calibration_settings[camera1_name])

    # Set camera resolutions
    width = calibration_settings['frame_width']
    height = calibration_settings['frame_height']
    cap0.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap0.set(cv.CAP_PROP_FRAME_HEIGHT, height)
    cap1.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap1.set(cv.CAP_PROP_FRAME_HEIGHT, height)

    saved_count = 0
    print(f"\nReady to capture {num_frames_to_save} paired frames.")
    print("Press SPACEBAR to capture a pair of frames. Press ESC to quit.")

    while True:
        ret0, frame0 = cap0.read()
        ret1, frame1 = cap1.read()

        frame0 = cv.rotate(frame0, cv.ROTATE_90_CLOCKWISE)
        frame1 = cv.rotate(frame1, cv.ROTATE_90_CLOCKWISE)
        view_resize = calibration_settings['view_resize']
        frame0_small = cv.resize(frame0, None, fx=1./view_resize, fy=1./view_resize)
        frame1_small = cv.resize(frame1, None, fx=1./view_resize, fy=1./view_resize)

        # Display instructions and progress
        cv.putText(frame0_small, f"Saved: {saved_count}/{num_frames_to_save}", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
        cv.putText(frame0_small, "Press SPACE to Capture", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (255,255,0), 1)
        cv.putText(frame1_small, f"Saved: {saved_count}/{num_frames_to_save}", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
        cv.putText(frame1_small, "Press SPACE to Capture", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (255,255,0), 1)
        
        cv.imshow(f'{camera0_name} - Live Feed', frame0_small)
        cv.imshow(f'{camera1_name} - Live Feed', frame1_small)
        
        # Wait for a key press (1ms delay)
        k = cv.waitKey(1) & 0xFF # Use & 0xFF for cross-platform consistency

        if k == 27: # ESC key
            print("ESC pressed. Exiting frame capture.")
            break

        if k == 32: # SPACEBAR key
            if saved_count < num_frames_to_save:
                print(f"Capturing frame {saved_count+1}...")
                savename0 = os.path.join('frames_pair', camera0_name + '_' + str(saved_count) + '.png')
                cv.imwrite(savename0, frame0)

                savename1 = os.path.join('frames_pair', camera1_name + '_' + str(saved_count) + '.png')
                cv.imwrite(savename1, frame1)

                saved_count += 1
                # Add a short delay to prevent accidental rapid multiple captures
                time.sleep(0.5) 
            else:
                print(f"Already saved {num_frames_to_save} frames. Press ESC to quit.")

        if saved_count >= num_frames_to_save:
            print(f"Successfully captured {num_frames_to_save} paired frames.")
            break

    cap0.release() # Release camera resources
    cap1.release()
    cv.destroyAllWindows() # Close all OpenCV windows
    
    return saved_count == num_frames_to_save # Return True if target count was reached


if __name__ == '__main__':
    cam0_name = 'camera0'
    cam1_name = 'camera1'

    if take_paired_calibration_frames_on_keypress(cam0_name, cam1_name, num_frames_to_save=10):
        print("\nPaired image capture complete.")
    else:
        print("\nPaired image capture incomplete or failed.")