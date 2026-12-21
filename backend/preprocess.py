import cv2
import numpy as np
from pathlib import Path


# =====================================================
# VIGIL VIDEO PREPROCESSING CONFIGURATION
# =====================================================

MAX_VIDEO_DURATION = None  # No duration limit
MAX_VIDEO_SIZE_MB = 100

ALLOWED_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm"
}

# Sampling configuration:
# Approximately 2 frames per second.
# The number of frames is calculated from video duration.
SAMPLE_RATE = 2

# Safety limit to prevent excessive frame extraction.
MAX_SAMPLED_FRAMES = 30


# =====================================================
# VIDEO VALIDATION
# =====================================================

def validate_video(video_path):

    video_path = Path(video_path)

    if not video_path.exists():
        raise ValueError("Video file does not exist.")

    if video_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported video format.")

    file_size_mb = video_path.stat().st_size / (1024 * 1024)

    if file_size_mb > MAX_VIDEO_SIZE_MB:
        raise ValueError("Video size exceeds 100 MB.")

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError("Unable to open video file.")

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if fps <= 0 or total_frames <= 0:
            raise ValueError("Invalid video information.")

        duration = total_frames / fps

        if duration <= 0:
            raise ValueError("Video duration is invalid.")

        if MAX_VIDEO_DURATION is not None and duration > MAX_VIDEO_DURATION:
            raise ValueError(
                f"Video duration must not exceed {MAX_VIDEO_DURATION} seconds."
            )

        if width <= 0 or height <= 0:
            raise ValueError("Invalid video resolution.")

        return {
            "duration": round(duration, 3),
            "fps": round(fps, 3),
            "total_frames": total_frames,
            "width": width,
            "height": height,
            "resolution": f"{width}x{height}",
            "file_size_mb": round(file_size_mb, 2)
        }

    finally:
        capture.release()


# =====================================================
# ADAPTIVE FRAME EXTRACTION
# =====================================================

def calculate_sample_count(duration, sample_rate=SAMPLE_RATE):

    if duration <= 0:
        return 0

    count = max(1, int(np.ceil(duration * sample_rate)))

    return min(count, MAX_SAMPLED_FRAMES)


def extract_frames(video_path, num_frames=None):

    video_path = Path(video_path)

    if not video_path.exists():
        raise ValueError("Video file does not exist.")

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise ValueError("Unable to open video.")

    extracted_frames = []

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)

        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0 or total_frames <= 0:
            raise ValueError("Invalid video information.")

        duration = total_frames / fps

        # Calculate frames dynamically unless specified.
        if num_frames is None:
            num_frames = calculate_sample_count(duration)

        if num_frames <= 0:
            raise ValueError("No frames requested.")

        num_frames = min(num_frames, total_frames)

        frame_indices = np.linspace(
            0,
            total_frames - 1,
            num=num_frames,
            dtype=int
        )

        for sample_index, frame_index in enumerate(frame_indices):

            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(frame_index)
            )

            success, frame = capture.read()

            if not success:
                continue

            timestamp = frame_index / fps

            extracted_frames.append({
                "sample_number": sample_index + 1,
                "frame_number": int(frame_index),
                "timestamp": round(timestamp, 3),
                "frame": frame
            })

        if not extracted_frames:
            raise ValueError("Unable to extract video frames.")

        return extracted_frames

    finally:
        capture.release()


# =====================================================
# SAVE EXTRACTED FRAMES
# =====================================================

def save_extracted_frames(frames, output_directory):

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    saved_files = []

    for item in frames:

        frame_number = item["frame_number"]

        filename = (
            f"frame_{frame_number:06d}.jpg"
        )

        output_path = output_directory / filename

        success = cv2.imwrite(
            str(output_path),
            item["frame"]
        )

        if success:
            saved_files.append(str(output_path))

    return saved_files


# =====================================================
# VIDEO INFORMATION
# =====================================================

def get_video_information(video_path):

    information = validate_video(video_path)

    return information


# =====================================================
# FRAME PREPROCESSING
# =====================================================

def preprocess_frame(frame, image_size=224):

    if frame is None:
        raise ValueError("Invalid frame.")

    resized = cv2.resize(
        frame,
        (image_size, image_size)
    )

    rgb_frame = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    normalized = rgb_frame.astype(
        np.float32
    ) / 255.0

    return normalized


# =====================================================
# TEST MODULE
# =====================================================

if __name__ == "__main__":

    print("VIGIL Video Preprocessing Module")
    print("--------------------------------")
    print("Maximum video duration: No limit")
    print("Sampling rate:", SAMPLE_RATE, "frames per second")
    print("Maximum sampled frames:", MAX_SAMPLED_FRAMES)
    print("Adaptive frame extraction is ready.")