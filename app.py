import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import time
from PIL import Image
from realtime_detection import WeaponDetector
import platform

# Set page configuration
st.set_page_config(
    page_title="Weapon Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    color: #1E88E5;
    text-align: center;
    margin-bottom: 1rem;
}
.sub-header {
    font-size: 1.5rem;
    color: #424242;
    margin-bottom: 1rem;
}
.info-text {
    font-size: 1rem;
    color: #616161;
}
.warning-text {
    color: #FF5252;
    font-weight: bold;
}
.success-text {
    color: #4CAF50;
    font-weight: bold;
}
stButton>button {
    background-color: #1E88E5;
    color: white;
    font-weight: bold;
    border-radius: 5px;
    padding: 0.5rem 1rem;
    border: none;
}
stButton>button:hover {
    background-color: #1565C0;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model(model_path, conf_threshold):
    """Load the weapon detection model."""
    return WeaponDetector(model_path, conf_threshold)

def process_image(detector, image, conf_threshold):
    """Process a single image with the detector."""
    # Convert PIL Image to OpenCV format
    img_array = np.array(image)
    img_rgb = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

    # Run detection
    annotated_img, detections = detector.detect_image(img_rgb)

    # Convert back to RGB for display
    annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

    return annotated_img_rgb, detections

def process_video(detector, video_file, conf_threshold):
    """Process a video file with the detector and display key frames."""
    # Read the video file
    cap = cv2.VideoCapture(video_file)
    if not cap.isOpened():
        st.error("Error opening video file")
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Process each frame
    frame_count = 0
    start_time = time.time()

    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()

    # Store key frames (every second)
    key_frames = []
    frame_interval = int(fps)  # Capture one frame per second

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Process every Nth frame to save time
            if frame_count % frame_interval == 0:
                # Run detection
                annotated_frame, detections = detector.detect_image(frame)

                # Convert to RGB for display
                annotated_frame_rgb = cv2.cvtColor(
                    annotated_frame, cv2.COLOR_BGR2RGB)

                # Add to key frames
                key_frames.append((annotated_frame_rgb, detections))

            # Update progress
            frame_count += 1
            progress = min(frame_count / total_frames, 1.0)
            progress_bar.progress(progress)
            status_text.text(
                f"Processing frame {frame_count}/{total_frames}")

        elapsed_time = time.time() - start_time
        fps_processing = frame_count / elapsed_time

        status_text.text(
            f"Processed {frame_count} frames in "
            f"{elapsed_time:.2f} seconds ({fps_processing:.2f} FPS)")

        # Display key frames in a grid
        if key_frames:
            st.subheader("Key Frames with Detections")

            # Display in rows of 3
            cols_per_row = 3
            for i in range(0, len(key_frames), cols_per_row):
                cols = st.columns(cols_per_row)
                for j in range(cols_per_row):
                    if i + j < len(key_frames):
                        frame, detections = key_frames[i + j]
                        cols[j].image(
                            frame,
                            caption=f"Frame {(i+j)*frame_interval}",
                            use_column_width=True)
                        if detections:
                            for det in detections:
                                cols[j].text(
                                    f"{det['class']}: "
                                    f"{det['confidence']:.2f}")

        return True

    except Exception as e:
        st.error(f"Error processing video: {str(e)}")
        cap.release()
        return None

def main():
    st.markdown(
        '<h1 class="main-header">Weapon Detection System</h1>',
        unsafe_allow_html=True)

    # Sidebar for configuration
    st.sidebar.markdown(
        '<h2 class="sub-header">Configuration</h2>',
        unsafe_allow_html=True)

    # Model selection
    model_path = st.sidebar.selectbox(
        "Select Model",
        ["models/weapon_detector.pt"],
        index=0
    )

    # Confidence threshold
    conf_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.05
    )

    # Load the model
    with st.spinner("Loading model..."):
        detector = load_model(model_path, conf_threshold)

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        '<p class="info-text">This application detects weapons '
        '(guns and knives) in images and videos.</p>',
        unsafe_allow_html=True)
    st.sidebar.markdown(
        '<p class="warning-text">Note: This is a demonstration '
        'and should not be used as a sole security measure.</p>',
        unsafe_allow_html=True)

    # Main content tabs
    tab1, tab2, tab3 = st.tabs(
        ["Image Upload", "Video Upload", "Real-time Detection"])

    # Image Upload Tab
    with tab1:
        st.markdown(
            '<h2 class="sub-header">Upload an Image</h2>',
            unsafe_allow_html=True)
        uploaded_image = st.file_uploader(
            "Choose an image...",
            type=["jpg", "jpeg", "png"])

        if uploaded_image is not None:
            image = Image.open(uploaded_image)
            st.image(image, caption="Uploaded Image",
                     use_column_width=True)

            if st.button("Detect Weapons", key="detect_image"):
                with st.spinner("Processing..."):
                    annotated_img, detections = process_image(
                        detector, image, conf_threshold)

                    st.image(annotated_img,
                             caption="Detection Result",
                             use_column_width=True)

                    if detections:
                        st.markdown(
                            '<p class="warning-text">⚠️ '
                            'Weapons detected!</p>',
                            unsafe_allow_html=True)
                        for i, det in enumerate(detections):
                            st.markdown(
                                f"**Detection {i+1}:** "
                                f"{det['class']} "
                                f"(Confidence: "
                                f"{det['confidence']:.2f})")
                    else:
                        st.markdown(
                            '<p class="success-text">✅ '
                            'No weapons detected</p>',
                            unsafe_allow_html=True)

    # Video Upload Tab
    with tab2:
        st.markdown(
            '<h2 class="sub-header">Upload a Video</h2>',
            unsafe_allow_html=True)
        uploaded_video = st.file_uploader(
            "Choose a video...",
            type=["mp4", "avi", "mov"])

        if uploaded_video is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_video.read())
            tfile_name = tfile.name
            tfile.close()

            st.video(tfile_name)

            if st.button("Detect Weapons", key="detect_video"):
                with st.spinner(
                        "Processing video... This may take a while."):
                    result = process_video(
                        detector, tfile_name, conf_threshold)

                    if result:
                        st.markdown(
                            '<p class="success-text">✅ '
                            'Video processing complete!</p>',
                            unsafe_allow_html=True)

    # Real-time Detection Tab
    with tab3:
        st.markdown(
            '<h2 class="sub-header">Real-time Weapon Detection</h2>',
            unsafe_allow_html=True)
        st.markdown(
            '<p class="info-text">This feature uses your webcam '
            'for real-time weapon detection.</p>',
            unsafe_allow_html=True)

        if 'webcam_running' not in st.session_state:
            st.session_state.webcam_running = False

        if st.button("Toggle Webcam", key="toggle_webcam"):
            st.session_state.webcam_running = \
                not st.session_state.webcam_running

        webcam_placeholder = st.empty()

        if st.session_state.webcam_running:
            try:
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    st.error(
                        "Could not open webcam. "
                        "Please check your camera connection.")
                else:
                    st.markdown(
                        '<p class="success-text">✅ Webcam started. '
                        'Press Toggle Webcam to stop.</p>',
                        unsafe_allow_html=True)

                    while st.session_state.webcam_running:
                        ret, frame = cap.read()
                        if not ret:
                            break

                        annotated_frame, detections = \
                            detector.detect_image(frame)
                        annotated_frame_rgb = cv2.cvtColor(
                            annotated_frame, cv2.COLOR_BGR2RGB)

                        webcam_placeholder.image(
                            annotated_frame_rgb,
                            channels="RGB",
                            use_column_width=True)

                        time.sleep(0.01)

                    cap.release()

            except Exception as e:
                st.error(f"Error accessing webcam: {str(e)}")
        else:
            webcam_placeholder.markdown(
                '<p class="info-text">Click Toggle Webcam to '
                'start real-time detection.</p>',
                unsafe_allow_html=True)

    def cleanup_temp_files():
        """Clean up temporary files safely."""
        if 'temp_files' in st.session_state:
            for file_path in st.session_state.temp_files:
                try:
                    if os.path.exists(file_path):
                        os.unlink(file_path)
                except Exception as e:
                    print(f"Error removing temporary file "
                          f"{file_path}: {e}")

    st.session_state.on_session_end = cleanup_temp_files

if __name__ == "__main__":
    main()
