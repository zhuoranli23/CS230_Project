import cv2
import os
import json


TARGET_VIDEOS = [] # means processing all videos in the data_dir, DO NOT CHANGE IT

def from_mmss_to_seconds(mmss: str):
    return int(mmss.split(":")[0]) * 60 + int(mmss.split(":")[1])

def manual_contact_annotation(data_dir, output_name="manual_contact_annotation", new_fps=20, downsample_video_fps=3, compress_video_crf=30):
    """
    Manual annotation function for hand-object and object-object contact segmentation with full video playback controls.
    
    Args:
        data_dir: Path to the directory containing video files (_processed folders)
        output_name: Name of the manual contact annotation folder
        new_fps: FPS for the processed video files
        downsample_video_fps: Downsampled FPS for compressed videos
        compress_video_crf: Compression quality factor
    
    The function processes each video and allows users to:
    Contact annotation:
    - Press 's' to mark the start of a contact
    - Press 'e' to mark the end of a contact (pauses video and asks for contact information)
    - Contact information input (multi-step):
      Step 1: Enter contact type ('ho' for hand-object, 'oo' for object-object)
      Step 2: Enter object name(s) in format "{object_1}, {object_2}, ..., {object_n}"
      Step 3: If hand-object contact, enter hand label ('l' for left, 'r' for right)
    - During contact information input: Press ESCAPE to cancel, ENTER to confirm, BACKSPACE/DELETE to delete chars
    
    Video playback controls:
    - Press SPACE to pause/resume video
    - Press '1' for normal speed (100%)
    - Press '2' for slow speed (50%)
    - Press '3' for fast speed (150%)
    - Press LEFT arrow to rewind 2 seconds
    - Press RIGHT arrow to fast forward 2 seconds
    - Press DELETE to:
      * Abort "waiting_for_e" state if in that state, OR
      * Remove contact annotation (asks for index; ENTER without index removes most recent)
    - Press 'p' to print all current contact annotations (sorted by start time)
    - Press 'q' to quit current video, save annotations, and proceed to next video
    - When video reaches natural end: automatically pauses (press 'q' to save and proceed)
    
    Each contact is saved as a dictionary with "start", "end", "type", "objects", and optionally "hand" keys.
    Contact list is automatically sorted by start time after each addition.
    Video display is resized to 1280px width for better visibility.
    All features work together (can pause, seek, change speed simultaneously).
    """
    import cv2
    import os
    import json
    
    # Ensure output directory exists
    output_dir = os.path.join(data_dir, output_name)
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all video files
    suffix = f"_fps_{new_fps}_downsp_{downsample_video_fps}_compressed_crf_{compress_video_crf}.mp4"
    video_files = [f for f in os.listdir(data_dir) if f.endswith(suffix)]
    
    if not video_files:
        print("No video files found in the data directory.")
        return
    
    print(f"Manual Contact Annotation Interface: Found {len(video_files)} video files to process.")
    
    for video_file in video_files:
        video_base_name = video_file.split(suffix)[0]
        video_path = os.path.join(data_dir, f"{video_base_name}_fps_{new_fps}_downsp_{downsample_video_fps}_compressed_crf_{compress_video_crf}.mp4")
        
        if TARGET_VIDEOS and video_base_name not in TARGET_VIDEOS:
            continue
        
        # Initialize video capture
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error: Cannot open video {video_path}")
            continue
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_seconds = total_frames / fps
        
        contact_list = []
        current_state = "waiting_for_s"  # "waiting_for_s" or "waiting_for_e"
        start_time = None
        
        # Video playback control variables
        is_paused = False
        speed_multiplier = 1.0  # 1.0 = normal speed, 0.5 = 50%, 1.5 = 150%
        
        print(f"\nProcessing video: {video_path}")
        print(f"Video duration: {int(duration_seconds // 60):02d}:{int(duration_seconds % 60):02d}")
        print("Manual Contact Annotation Interface Controls:")
        print("- Press 's' to mark start of contact")
        print("- Press 'e' to mark end of contact") 
        print("- Press 'q' to quit current video, save annotations, and proceed to next")
        print("- Press SPACE to pause/resume video")
        print("- Press '1' for normal speed (100%)")
        print("- Press '2' for slow speed (50%)")
        print("- Press '3' for fast speed (150%)")
        print("- Press LEFT arrow to rewind 2 seconds")
        print("- Press RIGHT arrow to fast forward 2 seconds")
        print("- Press DELETE to:")
        print("  * Abort 'waiting_for_e' state if in that state")
        print("  * Remove contact annotation (prompts for index; ENTER without index removes most recent)")
        print("- Press 'p' to print all current contact annotations (chronologically sorted)")
        print("- Video will pause after pressing 'e' for contact information input (3 steps):")
        print("  Step 1: Contact type ('ho' for hand-object, 'oo' for object-object)")
        print("  Step 2: Object name(s) separated by comma")
        print("  Step 3: Hand label ('l' for left, 'r' for right) if hand-object contact")
        print("- During contact information input: ESCAPE to cancel, ENTER to confirm, BACKSPACE/DELETE to delete chars")
        print("- When video reaches end: automatically pauses (navigate with arrows, press 'q' to finish)")
        
        while True:
            # Only read next frame if not paused
            if not is_paused:
                ret, frame = cap.read()
                if not ret:
                    # Video reached natural end - pause instead of quitting
                    print("Video reached end - PAUSED (press 'q' to quit and save)")
                    is_paused = True
                    # Seek back to last frame so we can display it
                    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
                    ret, frame = cap.read()
                    if not ret:
                        # If we still can't read, break (video file issue)
                        print("Error: Cannot read video frame")
                        break
            else:
                # When paused, get current frame without advancing
                current_frame_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
                cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_pos - 1)
                ret, frame = cap.read()
                if not ret:
                    # If paused and can't read, try to go to last valid frame
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, current_frame_pos - 2))
                    ret, frame = cap.read()
                    if not ret:
                        print("Error: Cannot read video frame")
                        break
            
            # Get current time in MM:SS format
            current_frame = cap.get(cv2.CAP_PROP_POS_FRAMES)
            current_time_seconds = current_frame / fps
            current_time_mmss = f"{int(current_time_seconds // 60):02d}:{int(current_time_seconds % 60):02d}"
            
            # Resize frame for better visibility (target width: 1280 pixels)
            display_frame = frame.copy()
            height, width = display_frame.shape[:2]
            target_width = 1280
            scale_factor = target_width / width
            new_height = int(height * scale_factor)
            display_frame = cv2.resize(display_frame, (target_width, new_height))
            
            # Display frame with time overlay and playback info (adjusted font sizes for larger window)
            cv2.putText(display_frame, f"Time: {current_time_mmss}", (15, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, f"State: {current_state}", (15, 75), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, f"Contacts: {len(contact_list)}", (15, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display playback status
            pause_text = "PAUSED" if is_paused else "PLAYING"
            speed_text = f"Speed: {int(speed_multiplier * 100)}%"
            cv2.putText(display_frame, f"{pause_text} | {speed_text}", (15, 145), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Display end-of-video indicator if at last frame
            if current_frame >= total_frames - 1:
                cv2.putText(display_frame, "VIDEO END - Press 'q' to save and proceed", (15, 180), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 100), 2)
            
            cv2.imshow(f'Video: {video_path}', display_frame)
            
            # Handle keyboard input (wait time adjusted for speed)
            wait_time = int(1000 / (fps * speed_multiplier)) if not is_paused else 30
            key = cv2.waitKey(wait_time) & 0xFF
            
            # Debug: print key code if it's not a common key (for arrow key debugging)
            if key != 255 and key not in [ord('q'), ord('s'), ord('e'), ord('p'), 32, ord('1'), ord('2'), ord('3'), 81, 83, 2, 3, 127]:
                print(f"Key pressed: {key}")
            
            if key == ord('q'):
                print("Quitting current video...")
                break
            elif key == ord('s'):
                if current_state != "waiting_for_s":
                    print("Warning: 's' pressed but expecting 'e'. Please press 'e' to end the current contact first.")
                else:
                    start_time = current_time_mmss
                    current_state = "waiting_for_e"
                    print(f"Contact starts at {start_time}")
            elif key == ord('e'):
                if current_state != "waiting_for_e":
                    print("Warning: 'e' pressed but expecting 's'. Please press 's' to start a new contact first.")
                else:
                    end_time = current_time_mmss
                    print(f"Contact ends at {end_time}")
                    
                    # Multi-step contact information input
                    contact_type = ""
                    object_names = ""
                    hand_label = ""
                    input_step = 1  # 1: contact type, 2: object names, 3: hand label (if needed)
                    cancelled = False
                    
                    while input_step <= 3 and not cancelled:
                        # Resize frame for better visibility
                        input_display_frame = frame.copy()
                        height, width = input_display_frame.shape[:2]
                        target_width = 1280
                        scale_factor = target_width / width
                        new_height = int(height * scale_factor)
                        input_display_frame = cv2.resize(input_display_frame, (target_width, new_height))
                        
                        # Display current frame with input prompt (adjusted font sizes)
                        cv2.putText(input_display_frame, f"Time: {current_time_mmss}", (15, 40), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(input_display_frame, f"Contact: {start_time} - {end_time}", (15, 75), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        if input_step == 1:
                            # Step 1: Contact type input
                            cv2.putText(input_display_frame, f"Step 1: Contact type: {contact_type}", (15, 110), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                            cv2.putText(input_display_frame, "Enter 'ho' for hand-object or 'oo' for object-object", (15, 145), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        elif input_step == 2:
                            # Step 2: Object names input
                            cv2.putText(input_display_frame, f"Step 2: Object name(s): {object_names}", (15, 110), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                            cv2.putText(input_display_frame, "Enter object name(s) separated by comma", (15, 145), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        elif input_step == 3:
                            # Step 3: Hand label input (only for hand-object contact)
                            cv2.putText(input_display_frame, f"Step 3: Hand label: {hand_label}", (15, 110), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                            cv2.putText(input_display_frame, "Enter 'l' for left hand or 'r' for right hand", (15, 145), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        
                        cv2.putText(input_display_frame, "ENTER: confirm, ESC: cancel, BACKSPACE/DELETE: delete chars", (15, 180), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        cv2.imshow(f'Video: {video_path}', input_display_frame)
                        
                        input_key = cv2.waitKey(0) & 0xFF
                        
                        if input_key == 13:  # Enter key
                            if input_step == 1:
                                if contact_type.lower().strip() in ['ho', 'oo']:
                                    input_step = 2
                                else:
                                    print("Contact type must be 'ho' or 'oo'. Please try again.")
                            elif input_step == 2:
                                if object_names.strip():
                                    if contact_type.lower().strip() == 'ho':
                                        input_step = 3
                                    else:
                                        # Skip step 3 for object-object contact
                                        input_step = 4  # Exit loop
                                else:
                                    print("Object name(s) cannot be empty. Please type name(s) or press ESC to cancel.")
                            elif input_step == 3:
                                if hand_label.lower().strip() in ['l', 'r']:
                                    input_step = 4  # Exit loop
                                else:
                                    print("Hand label must be 'l' or 'r'. Please try again.")
                        elif input_key == 27:  # Escape key
                            cancelled = True
                            print("Contact information input cancelled")
                        elif input_key == 8 or input_key == 127:  # Backspace or Delete
                            if input_step == 1 and contact_type:
                                contact_type = contact_type[:-1]
                            elif input_step == 2 and object_names:
                                object_names = object_names[:-1]
                            elif input_step == 3 and hand_label:
                                hand_label = hand_label[:-1]
                        elif input_key >= 32 and input_key <= 126:  # Printable ASCII characters
                            if input_step == 1:
                                contact_type += chr(input_key)
                            elif input_step == 2:
                                object_names += chr(input_key)
                            elif input_step == 3:
                                hand_label += chr(input_key)
                    
                    if not cancelled:
                        # Parse object names (split by comma)
                        objects_list = [obj.strip() for obj in object_names.split(',') if obj.strip()]
                        
                        # Save contact info
                        contact_dict = {
                            "start": start_time,
                            "end": end_time,
                            "type": "hand-object" if contact_type.lower().strip() == 'ho' else "object-object",
                            "objects": objects_list
                        }
                        
                        # Add hand label for hand-object contact
                        if contact_type.lower().strip() == 'ho':
                            contact_dict["hand"] = "left" if hand_label.lower().strip() == 'l' else "right"
                        
                        contact_list.append(contact_dict)
                        
                        # Sort contact list by start time
                        contact_list.sort(key=lambda x: from_mmss_to_seconds(x["start"]))
                        
                        # Print confirmation
                        if contact_dict["type"] == "hand-object":
                            print(f"Contact recorded: {start_time} - {end_time} ({contact_dict['type']}, objects: {objects_list}, hand: {contact_dict['hand']})")
                        else:
                            print(f"Contact recorded: {start_time} - {end_time} ({contact_dict['type']}, objects: {objects_list})")
                    else:
                        print(f"Contact annotation cancelled: {start_time} - {end_time}")
                    
                    current_state = "waiting_for_s"
            
            # Video playback controls
            elif key == 32:  # Spacebar
                is_paused = not is_paused
                print(f"Video {'paused' if is_paused else 'resumed'}")
            elif key == ord('1'):
                speed_multiplier = 1.0
                print(f"Speed set to 100%")
            elif key == ord('2'):
                speed_multiplier = 0.5
                print(f"Speed set to 50%")
            elif key == ord('3'):
                speed_multiplier = 1.5
                print(f"Speed set to 150%")
            elif key == 81 or key == 2:  # Left arrow key (different systems)
                # Rewind 5 seconds
                current_frame_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
                rewind_frames = int(2 * fps)
                new_frame_pos = max(0, current_frame_pos - rewind_frames)
                cap.set(cv2.CAP_PROP_POS_FRAMES, new_frame_pos)
                new_time = new_frame_pos / fps
                print(f"Rewound 2 seconds to {int(new_time // 60):02d}:{int(new_time % 60):02d}")
            elif key == 83 or key == 3:  # Right arrow key (different systems)
                # Fast forward 5 seconds
                current_frame_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
                forward_frames = int(2 * fps)
                new_frame_pos = min(total_frames - 1, current_frame_pos + forward_frames)
                cap.set(cv2.CAP_PROP_POS_FRAMES, new_frame_pos)
                new_time = new_frame_pos / fps
                print(f"Fast forwarded 2 seconds to {int(new_time // 60):02d}:{int(new_time % 60):02d}")
            elif key == 127:  # Delete key
                # Delete the most recent contact annotation OR abort "waiting_for_e" state
                if current_state == "waiting_for_e":
                    # Abort the current "waiting_for_e" state
                    print(f"Aborting 'waiting_for_e' state. Contact start at {start_time} discarded.")
                    current_state = "waiting_for_s"
                    start_time = None
                elif contact_list:
                    # Ask user which annotation to remove
                    index_input = ""
                    input_mode = True
                    cancelled_delete = False
                    
                    # Print current annotations for reference
                    print(f"\nCurrent contact annotations ({len(contact_list)} total):")
                    for i, contact in enumerate(contact_list, 1):
                        contact_info = f"{contact['type']}, objects: {contact['objects']}"
                        if contact['type'] == "hand-object":
                            contact_info += f", hand: {contact['hand']}"
                        print(f"{i}. {contact['start']} - {contact['end']} ({contact_info})")
                    print()
                    
                    while input_mode:
                        # Resize frame for better visibility
                        delete_display_frame = frame.copy()
                        height, width = delete_display_frame.shape[:2]
                        target_width = 1280
                        scale_factor = target_width / width
                        new_height = int(height * scale_factor)
                        delete_display_frame = cv2.resize(delete_display_frame, (target_width, new_height))
                        
                        # Display current frame with input prompt (adjusted font sizes)
                        cv2.putText(delete_display_frame, f"Time: {current_time_mmss}", (15, 40), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.putText(delete_display_frame, f"Delete annotation - Enter index (1-{len(contact_list)}): {index_input}", (15, 75), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                        cv2.putText(delete_display_frame, "ENTER without number: remove most recent", (15, 110), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        cv2.putText(delete_display_frame, "ENTER with number: remove specific annotation", (15, 145), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        cv2.putText(delete_display_frame, "ESC: cancel deletion", (15, 180), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        cv2.imshow(f'Video: {video_path}', delete_display_frame)
                        
                        delete_key = cv2.waitKey(0) & 0xFF
                        
                        if delete_key == 13:  # Enter key
                            input_mode = False
                            if index_input.strip():
                                # User entered an index number
                                try:
                                    idx = int(index_input.strip())
                                    if 1 <= idx <= len(contact_list):
                                        removed_contact = contact_list.pop(idx - 1)  # Convert to 0-based index
                                        contact_info = f"{removed_contact['type']}, objects: {removed_contact['objects']}"
                                        if removed_contact['type'] == "hand-object":
                                            contact_info += f", hand: {removed_contact['hand']}"
                                        print(f"Contact {idx} removed: {removed_contact['start']} - {removed_contact['end']} ({contact_info})")
                                    else:
                                        print(f"Invalid index {idx}. Must be between 1 and {len(contact_list)}.")
                                except ValueError:
                                    print(f"Invalid input '{index_input}'. Must be a number.")
                            else:
                                # User pressed ENTER without entering number - remove most recent
                                removed_contact = contact_list.pop()
                                contact_info = f"{removed_contact['type']}, objects: {removed_contact['objects']}"
                                if removed_contact['type'] == "hand-object":
                                    contact_info += f", hand: {removed_contact['hand']}"
                                print(f"Most recent contact removed: {removed_contact['start']} - {removed_contact['end']} ({contact_info})")
                        elif delete_key == 27:  # Escape key
                            cancelled_delete = True
                            input_mode = False
                            print("Deletion cancelled")
                        elif delete_key == 8 or delete_key == 127:  # Backspace or Delete
                            if index_input:
                                index_input = index_input[:-1]
                        elif delete_key >= ord('0') and delete_key <= ord('9'):  # Only accept digits
                            index_input += chr(delete_key)
                else:
                    print("No manual annotation of contact existing, the contact list is empty")
            elif key == ord('p'):  # Print all contacts
                # Print all current contact annotations
                if contact_list:
                    print(f"\nCurrent contact annotations ({len(contact_list)} total):")
                    for i, contact in enumerate(contact_list, 1):
                        contact_info = f"{contact['type']}, objects: {contact['objects']}"
                        if contact['type'] == "hand-object":
                            contact_info += f", hand: {contact['hand']}"
                        print(f"{i}. {contact['start']} - {contact['end']} ({contact_info})")
                    print()
                else:
                    print("No contact annotations recorded yet.")
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Check if we're in a valid state (should be waiting_for_s when video ends)
        if current_state == "waiting_for_e":
            print("Warning: Video ended while waiting for 'e' key. Last contact start will be discarded.")
        
        # Save contacts to JSON
        output_file = os.path.join(output_dir, f"{video_base_name}_contact_manual.json")
        
        # Check if file already exists and ask for user confirmation
        should_save = True
        if os.path.exists(output_file):
            print(f"\nWarning: File '{output_file}' already exists!")
            while True:
                overwrite = input("Do you want to overwrite the existing file? (y/n): ").lower().strip()
                if overwrite in ['y', 'yes']:
                    print("Overwriting existing file...")
                    should_save = True
                    break
                elif overwrite in ['n', 'no']:
                    print("Keeping existing file. Current annotations will be discarded.")
                    print(f"Skipping save for {video_base_name}")
                    should_save = False
                    break
                else:
                    print("Please enter 'y' for yes or 'n' for no.")
        
        if should_save:
            with open(output_file, 'w') as f:
                json.dump(contact_list, f, indent=4)
            print(f"Saved {len(contact_list)} contacts to {output_file}")
        else:
            print(f"Annotations for {video_base_name} were not saved (existing file preserved)")
        
        print(f"Finished processing {video_path}")
    
    print(f"\nCompleted processing all videos. Annotations saved to {output_dir}")


if __name__ == "__main__":
    new_fps = 20 # slowing down the video
    downsample_video_fps = 3 # after slowing down, downsample
    crf = 24 # crf for video compressing
    data_dir = "/path/to/data/domain/videos"
    manual_contact_version_name = "manual_contact_annotation" # name of the manual contact annotation folder, saved as `data_dir/manual_contact_annotation`
    manual_contact_annotation(data_dir=data_dir, output_name=manual_contact_version_name, new_fps=new_fps, downsample_video_fps=downsample_video_fps, compress_video_crf=crf)