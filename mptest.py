import matplotlib
# Must be called before importing pyplot to ensure it uses a non-interactive backend
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import cv2 # to read and process images
import mediapipe as mp
import numpy as np
import imageio # For saving GIF
from mpl_toolkits.mplot3d import Axes3D # For 3D plotting

# Initializing mediapipe pose class.
mp_pose = mp.solutions.pose
# Setting up the Pose model for images.
pose_img = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5, model_complexity=1)
# Setting up the Pose model for videos.
pose_video = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5,
                          min_tracking_confidence=0.5, model_complexity=1)

# Initializing mediapipe drawing class to draw landmarks on specified image.
mp_drawing = mp.solutions.drawing_utils

def estimPose_img(input_file, pose=pose_img, landmarks_c=(234,63,247), connection_c=(117,249,77),
                   thickness=20, circle_r=10, display=True):

    # Read the input image
    if isinstance(input_file, str) :
        input_img = cv2.imread(input_file)
    else :
        input_img = input_file

    # Create a copy of the input image
    output_img = input_img.copy()

    # Convert the image from BGR into RGB format.
    RGB_img = cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)

    # Perform the Pose Detection.
    results = pose.process(RGB_img)

    # Retrieve the height and width of the input image.
    height, width, _ = input_img.shape

    # Initialize a list to store the detected landmarks.
    landmarks = []

    # Check if any landmarks are detected.
    if results.pose_landmarks:

        # Draw Pose landmarks on the output image.
        mp_drawing.draw_landmarks(output_img, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                  mp_drawing.DrawingSpec(landmarks_c, thickness, circle_r),
                                  mp_drawing.DrawingSpec(connection_c, thickness, circle_r))

        # Iterate over the detected landmarks.
        for landmark in results.pose_landmarks.landmark:
            landmarks.append((int(landmark.x * width), int(landmark.y * height),
                                  (landmark.z * width)))

    # Check if we want to display. This part will use the interactive matplotlib backend
    # only if `matplotlib.use('Agg')` is NOT at the top.
    # For consistent behavior in scripting, it's generally best to keep display=False for estimPose_img
    # and handle all main displays in estimPose_video or separately.
    if display:
        # Display the original input image and the resulting image.
        plt.figure(figsize=[15,15])
        plt.subplot(121);plt.imshow(input_img[:,:,::-1]);plt.title("Original image");plt.axis('off');
        plt.subplot(122);plt.imshow(output_img[:,:,::-1]);plt.title("Output image");plt.axis('off');
        plt.show() # Make sure to show the plot

        # Plot the Pose landmarks in 3D.
        # This will create a separate pop-up window for the 3D plot
        mp_drawing.plot_landmarks(results.pose_world_landmarks, mp_pose.POSE_CONNECTIONS)
        plt.show() # Show the 3D plot too

    # Just get output_img and landmarks
    else:
        # Return the output image, the found 2D landmarks, and the 3D world landmarks
        return output_img, landmarks, results.pose_world_landmarks

def estimPose_video(input_file, pose_video=pose_video, landmarks_c=(234,63,247), connection_c=(117,249,77),
                 thickness=5, circle_r=5, display=True, nrows_frames=4, ncols_frames=3,
                 output_2d_gif_path="pose_2d_animation.gif", output_3d_gif_path="pose_3d_animation.gif"):

    video = cv2.VideoCapture(input_file)

    if not video.isOpened():
        print(f"Error: Could not open video file {input_file}")
        return

    fps = video.get(cv2.CAP_PROP_FPS) # Get frames per second for GIF animation
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Total frames in video: {total_frames}")

    processed_2d_frames = [] # To store the 2D processed video frames for GIF
    all_world_landmarks = [] # To store 3D world landmarks for GIF

    for i in range(total_frames):
        ok, frame = video.read()

        if not ok:
            print(f"Warning: Could not read frame {i}. Breaking loop.")
            break

        # Get the width and height of the frame
        frame_height, frame_width, _ =  frame.shape
        # Resize the frame while keeping the aspect ratio.
        frame = cv2.resize(frame, (int(frame_width * (640 / frame_height)), 640))
        # Modify the call to estimPose_img to also get world landmarks
        processed_frame, _, world_landmarks = estimPose_img(frame, pose_video, landmarks_c, connection_c, thickness,
                              circle_r, display=False)

        # Convert BGR to RGB for imageio.mimsave and matplotlib display
        processed_2d_frames.append(cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB))
        all_world_landmarks.append(world_landmarks) # Store world landmarks for GIF generation

        if (i + 1) % 50 == 0: # Print progress every 50 frames
            print(f"Processed {i + 1}/{total_frames} frames.")

    video.release() # Release the video object

    # --- Display a grid of 2D frames (as before) ---
    if display :
        print(f"Attempting to display {len(processed_2d_frames)} frames.")
        if len(processed_2d_frames) > 0:
            fig, axarr = plt.subplots(nrows_frames,ncols_frames,figsize=[15, 15])
            k=0
            for i in range(nrows_frames):
                for j in range(ncols_frames):
                    if k < len(processed_2d_frames):
                        axarr[i,j].imshow(processed_2d_frames[k]);axarr[i,j].axis('off')
                        k+=1
                    else:
                        axarr[i,j].axis('off') # Turn off empty subplots
            plt.tight_layout() # Adjust subplot params for a tight layout.
            plt.show()
        else:
            print("No frames were processed to display.")

    # --- Save the 2D processed video frames as a GIF using imageio ---
    if len(processed_2d_frames) > 0:
        print(f"Saving 2D pose animation to {output_2d_gif_path} using imageio...")
        try:
            imageio.mimsave(output_2d_gif_path, processed_2d_frames, duration=fps)
            print(f"2D pose animation saved successfully to {output_2d_gif_path}!")
        except Exception as e:
            print(f"Error saving 2D GIF with imageio: {e}")

    # --- Generate and save the 3D landmark GIF using imageio ---
    if len(all_world_landmarks) > 0 and any(lmk is not None for lmk in all_world_landmarks): # Check if any valid landmarks were found
        print(f"Generating 3D pose animation to {output_3d_gif_path} using imageio...")

        # Create a list to hold the rendered 3D frames
        rendered_3d_frames = []

        # Create a single figure and axes for 3D plotting that we'll update and render
        fig_3d = plt.figure(figsize=(10, 10))
        ax_3d = fig_3d.add_subplot(111, projection='3d')

        # To prevent the plot from showing interactively during rendering
        # plt.ioff() # This is handled by matplotlib.use('Agg') now

        # Define a consistent camera angle (elevation and azimuth)
        # You can adjust these values to get the desired view
        fixed_elev = 10 # Example: 10 degrees elevation
        fixed_azim = -90 # Example: -90 degrees azimuth (looking from the side for a clear view)

        # Define the limits for the axes after transformation
        # These might need adjustment based on the actual range of your data
        x_lim_3d = [-1.0, 1.0]
        y_lim_3d = [-1.0, 1.0] # MediaPipe's Z will become Matplotlib's Y (depth)
        z_lim_3d = [-1.0, 1.0] # MediaPipe's Y will become Matplotlib's Z (height)

        for frame_idx, world_landmarks in enumerate(all_world_landmarks):
            ax_3d.cla() # Clear the current axes for new plot

            # Set consistent view limits for better animation
            ax_3d.set_xlim3d(x_lim_3d)
            ax_3d.set_ylim3d(y_lim_3d)
            ax_3d.set_zlim3d(z_lim_3d)

            ax_3d.set_xlabel('X')
            ax_3d.set_ylabel('Depth (Y)') # Indicate that this is depth from camera
            ax_3d.set_zlabel('Height (Z)') # Indicate that this is height

            ax_3d.set_title(f'3D Pose Estimation - Frame {frame_idx + 1}')

            # --- Crucial: Set the camera angle for each frame ---
            ax_3d.view_init(elev=fixed_elev, azim=fixed_azim)


            if world_landmarks:
                # Extract coordinates from MediaPipe world landmarks
                mp_xs = [lmk.x for lmk in world_landmarks.landmark]
                mp_ys = [lmk.y for lmk in world_landmarks.landmark] # This is vertical (downwards) in MediaPipe's system
                mp_zs = [lmk.z for lmk in world_landmarks.landmark] # This is depth (forward) in MediaPipe's system

                # --- TRANSFORM THE COORDINATES FOR PLOTTING ---
                # To make the person stand upright in the Matplotlib plot:
                # Matplotlib X = MediaPipe X
                # Matplotlib Y (depth) = MediaPipe Z
                # Matplotlib Z (height) = -MediaPipe Y (negated because MediaPipe Y is downwards)
                plot_xs = mp_xs
                plot_ys = mp_zs # MediaPipe's Z becomes Matplotlib's Y (depth)
                plot_zs = [-y for y in mp_ys] # MediaPipe's Y (down) becomes Matplotlib's Z (up) and is negated

                # Plot points
                ax_3d.scatter(plot_xs, plot_ys, plot_zs, c='red', marker='o', s=20, depthshade=True)

                # Plot connections
                for connection in mp_pose.POSE_CONNECTIONS:
                    start_node = connection[0]
                    end_node = connection[1]

                    # Check if landmarks exist for the connection
                    if start_node < len(world_landmarks.landmark) and end_node < len(world_landmarks.landmark):
                        x_coords = [world_landmarks.landmark[start_node].x, world_landmarks.landmark[end_node].x]
                        y_coords = [world_landmarks.landmark[start_node].y, world_landmarks.landmark[end_node].y]
                        z_coords = [world_landmarks.landmark[start_node].z, world_landmarks.landmark[end_node].z]

                        # Apply the same transformation for connections
                        conn_plot_xs = x_coords
                        conn_plot_ys = z_coords # MediaPipe Z for depth
                        conn_plot_zs = [-y for y in y_coords] # Negated MediaPipe Y for height

                        ax_3d.plot(conn_plot_xs, conn_plot_ys, conn_plot_zs, color='blue', linewidth=2)

            # --- Render the 3D plot to an image buffer ---
            fig_3d.canvas.draw()
            img_3d = np.frombuffer(fig_3d.canvas.tostring_rgb(), dtype='uint8')
            img_3d = img_3d.reshape(fig_3d.canvas.get_width_height()[::-1] + (3,))
            rendered_3d_frames.append(img_3d)

        plt.close(fig_3d) # Close the 3D plot figure after rendering all frames

        # Debugging: Print number of frames before saving GIF
        print(f"Number of 3D rendered frames for GIF: {len(rendered_3d_frames)}")

        # Save the animation as a GIF using imageio
        try:
            imageio.mimsave(output_3d_gif_path, rendered_3d_frames, duration=fps)
            print(f"3D pose animation saved successfully to {output_3d_gif_path}!")
        except Exception as e:
            print(f"Error saving 3D GIF with imageio: {e}. Make sure you have the necessary imageio plugins.")

    else:
        print("No valid 3D pose data available to generate GIF.")

    return processed_2d_frames # Still return frames if needed elsewhere

estimPose_video("one_pers_dance_3.mp4", display=True,
                output_3d_gif_path="one_pers_dance_3dpose.gif") 