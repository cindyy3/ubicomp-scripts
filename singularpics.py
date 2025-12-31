import cv2 as cv
import os
import time

calibration_settings = {
    'camera_id': 1,      
    'frame_width': 1280, 
    'frame_height': 720,
    'view_resize': 1 
}

def take_calibration_frames_on_keypress(camera_name, num_frames_to_save=10, capture_interval_sec=5.0):
    
    # Open the video stream
    cap = cv.VideoCapture(calibration_settings['camera_id'])

    # Check if camera opened successfully
    if not cap.isOpened():
        print(f"Error: Could not open camera {camera_name} (device ID: {calibration_settings['camera_id']})")
        return False

    # Set camera capture resolutions
    cap_width = calibration_settings['frame_width']
    cap_height = calibration_settings['frame_height']
    cap.set(cv.CAP_PROP_FRAME_WIDTH, cap_width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, cap_height)

    # Get the actual resolution the camera is providing (it might not exactly match request)
    actual_cap_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    actual_cap_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera actual capture resolution: {actual_cap_width}x{actual_cap_height}")

    saved_count = 0
    capturing_started = False  # Flag to indicate if automatic capture has started
    last_capture_time = time.time() # Initialize with current time

    print(f"\nReady to capture {num_frames_to_save} frames for {camera_name}.")
    print("Press SPACEBAR to START automatic capture. Press ESC to quit.")
    print(f"Images will be saved at camera's capture resolution ({actual_cap_width}x{actual_cap_height}).")

    while True:
        ret, frame = cap.read()

        if not ret:
            print('Camera not returning video data. Exiting capture loop.')
            break 

        if camera_name == 'camera0':
            frame = cv.rotate(frame, cv.ROTATE_90_COUNTERCLOCKWISE)
        else:
            frame = cv.rotate(frame, cv.ROTATE_90_CLOCKWISE)
        
        view_resize = calibration_settings['view_resize']
        frame_display = cv.resize(frame, None, fx=1./view_resize, fy=1./view_resize)

        cv.putText(frame_display, f"Saved: {saved_count}/{num_frames_to_save}", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
        cv.putText(frame_display, "Press SPACE to TAKE PHOTO", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (255,255,0), 1)
        '''
        if not capturing_started:
            cv.putText(frame_display, f"Saved: {saved_count}/{num_frames_to_save}", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
            cv.putText(frame_display, "Press SPACE to TAKE PHOTO", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (255,255,0), 1)
        else:
            remaining_time = max(0, int(capture_interval_sec - (time.time() - last_capture_time)))
            cv.putText(frame_display, f"Capturing... Saved: {saved_count}/{num_frames_to_save}", (50,50), cv.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 1)
            cv.putText(frame_display, f"Next in: {remaining_time}s", (50,100), cv.FONT_HERSHEY_COMPLEX, 1, (255,255,0), 1)
        '''
        
        cv.imshow(f'{camera_name}', frame_display)
        k = cv.waitKey(1) & 0xFF 

        if k == 27:
            print("quitting")
            break

        if k == 32: # SPACEBAR key
            if saved_count < num_frames_to_save:
                print(f"Capturing frame {saved_count+1}...")
                savename0 = os.path.join('frames', camera_name + '_' + str(saved_count) + '.png')
                cv.imwrite(savename0, frame)

                saved_count += 1
                # Add a short delay to prevent accidental rapid multiple captures
                time.sleep(0.5) 
            else:
                print(f"Already saved {num_frames_to_save} frames. Press ESC to quit.")

        if saved_count >= num_frames_to_save:
            print(f"Successfully captured {num_frames_to_save} paired frames.")
            break

    cap.release() 
    cv.destroyAllWindows() 
    
    return saved_count == num_frames_to_save 


if __name__ == '__main__':
    camera_name = 'camera1'
    
    if take_calibration_frames_on_keypress(camera_name, num_frames_to_save=10, capture_interval_sec=5.0):
        print(f"\nImage capture complete for {camera_name}.")
    else:
        print(f"\nImage capture incomplete or failed for {camera_name}.")