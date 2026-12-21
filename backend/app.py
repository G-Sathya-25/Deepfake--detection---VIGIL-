import os
import sys
import uuid
import re
import secrets
from pathlib import Path
from datetime import timedelta

# Ensure project root and backend dir are always in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_BACKEND_DIR = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from flask import (
    Flask, request, jsonify, session,
    send_file, send_from_directory
)
from flask_cors import CORS
from werkzeug.utils import secure_filename

from backend.auth import auth, login_required, admin_required

from backend.database import (
    init_db,
    get_connection,
    create_analysis,
    update_analysis,
    save_frame_results,
    initialize_analysis_steps,
    update_analysis_step
)

from backend.preprocess import (
    validate_video,
    extract_frames,
    save_extracted_frames
)

from backend.model import (
    load_model,
    predict_video,
    generate_gradcam,
    get_model_metrics
)

from backend.report import generate_forensic_report


# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
RESULT_FOLDER = BASE_DIR / "results"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {
    "mp4", "mov", "avi", "mkv", "webm"
}

MAX_VIDEO_SIZE = 100 * 1024 * 1024

app = Flask(__name__)

def _load_secret_key():
    env_key = os.environ.get("VIGIL_SECRET_KEY")
    if env_key:
        return env_key

    secret_path = BASE_DIR / "database" / ".secret_key"
    try:
        if secret_path.is_file():
            stored = secret_path.read_text(encoding="utf-8").strip()
            if stored:
                return stored
        secret_path.parent.mkdir(parents=True, exist_ok=True)
        generated = secrets.token_hex(32)
        secret_path.write_text(generated, encoding="utf-8")
        return generated
    except OSError:
        return secrets.token_hex(32)


def _load_allowed_origins():
    raw = os.environ.get("VIGIL_ALLOWED_ORIGINS", "").strip()
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return re.compile(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$")


app.config.update(
    SECRET_KEY=_load_secret_key(),
    SESSION_COOKIE_NAME="vigil_session",
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=False,
    PERMANENT_SESSION_LIFETIME=timedelta(hours=24),
    MAX_CONTENT_LENGTH=MAX_VIDEO_SIZE
)

CORS(
    app,
    supports_credentials=True,
    origins=_load_allowed_origins()
)


# =====================================================
# 2. DATABASE AND TRAINED MODEL
# =====================================================

init_db()
app.register_blueprint(auth)

print("\nLoading trained VIGIL model...")

VIGIL_MODEL, MODEL_LOADED = load_model()

print("Model loaded:", MODEL_LOADED)


# =====================================================
# 3. HELPER FUNCTIONS
# =====================================================

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def api_error(message, status_code=400):
    return jsonify({
        "success": False,
        "message": message
    }), status_code


def get_current_user_id():
    return session.get("user_id")


def query_database(query, values=()):
    connection = get_connection()
    try:
        rows = connection.execute(
            query, values
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()


def get_database_value(query, values=()):
    connection = get_connection()
    try:
        row = connection.execute(
            query, values
        ).fetchone()
        return row[0] if row else 0
    finally:
        connection.close()


def update_status(analysis_id, status):
    connection = get_connection()
    try:
        connection.execute(
            """
            UPDATE analysis_results
            SET analysis_status = ?
            WHERE analysis_id = ?
            """,
            (status, analysis_id)
        )
        connection.commit()
    finally:
        connection.close()


def serialize_user(user):
    return {
        "user_id": user["user_id"],
        "username": user["username"],
        "email": user["email"],
        "role": user["role"],
        "is_active": user["is_active"],
        "created_at": user["created_at"]
    }


def mark_step(analysis_id, name, status, message):
    update_analysis_step(
        analysis_id, name, status, message
    )


def analysis_access_allowed(analysis_id):
    if session.get("admin_id") or session.get("role") == "admin":
        rows = query_database(
            """
            SELECT analysis_id
            FROM analysis_results
            WHERE analysis_id = ?
            """,
            (analysis_id,)
        )
    else:
        rows = query_database(
            """
            SELECT analysis_id
            FROM analysis_results
            WHERE analysis_id = ?
            AND user_id = ?
            """,
            (analysis_id, get_current_user_id())
        )

    return bool(rows)


def get_image_url(analysis_id, image_path):
    if not image_path:
        return None

    try:
        analysis_dir = (
            RESULT_FOLDER / str(analysis_id)
        ).resolve()

        path = Path(image_path).resolve()

        if not path.is_relative_to(analysis_dir):
            return None

        if not path.is_file():
            return None

        relative = path.relative_to(analysis_dir)

        if not relative.parts:
            return None

        if relative.parts[0] not in (
            "frames", "explainability"
        ):
            return None

        return (
            f"/api/analysis/{analysis_id}/image/"
            f"{relative.as_posix()}"
        )

    except (OSError, ValueError):
        return None


def serialize_frame(analysis_id, frame):
    result = dict(frame)

    result["image_url"] = get_image_url(
        analysis_id,
        frame.get("image_path")
    )

    return result


def serialize_gradcam(analysis_id, attribution):
    attribution = attribution or {}

    original = get_image_url(
        analysis_id,
        attribution.get("original")
    )

    heatmap = get_image_url(
        analysis_id,
        attribution.get("heatmap")
    )

    overlay = get_image_url(
        analysis_id,
        attribution.get("overlay")
    )

    return {
        "original": original,
        "heatmap": heatmap,
        "overlay": overlay,
        "method": attribution.get(
            "method", "Not available"
        ),
        "selected_frame": attribution.get(
            "selected_frame"
        ),
        "explained_class": attribution.get(
            "explained_class"
        ),
        "faces_detected": attribution.get(
            "faces_detected"
        ),
        "available": bool(
            original and heatmap and overlay
        )
    }


# =====================================================
# 4. FRONTEND AND HEALTH CHECK
# =====================================================

@app.route("/", methods=["GET"])
def home():
    return send_from_directory(
        str(BASE_DIR), "index.html"
    )


@app.route("/favicon.ico", methods=["GET"])
def favicon():
    return ("", 204)


@app.route("/<page_name>.html", methods=["GET"])
def frontend_page(page_name):
    allowed_pages = {
        "index", "register",
        "dashboard", "admin",
        "admin_login"
    }

    if page_name not in allowed_pages:
        return api_error("Page not found.", 404)

    return send_from_directory(
        str(BASE_DIR),
        f"{page_name}.html"
    )


@app.route("/api/health", methods=["GET"])
def health_check():
    device = (
        str(VIGIL_MODEL.device)
        if hasattr(VIGIL_MODEL, "device")
        else "cpu"
    )

    return jsonify({
        "success": True,
        "server": "running",
        "database": "initialized",
        "analysis_mode": "AI",
        "trained_model": MODEL_LOADED,
        "device": device
    })


# =====================================================
# 5. CURRENT USER PROFILE
# =====================================================

@app.route("/api/profile", methods=["GET"])
@login_required
def user_profile():
    users = query_database(
        """
        SELECT user_id, username, email,
               role, is_active, profile_pic, created_at
        FROM users
        WHERE user_id = ?
        """,
        (get_current_user_id(),)
    )

    if not users:
        return api_error(
            "User account not found.", 404
        )

    return jsonify({
        "success": True,
        "user": serialize_user(users[0])
    })


@app.route("/api/user/profile-picture", methods=["POST", "GET"])
@login_required
def user_profile_picture():
    user_id = get_current_user_id()
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        image_data = data.get("image")

        if not image_data and "file" in request.files:
            file = request.files["file"]
            if file and file.filename:
                import base64
                mimetype = file.mimetype or "image/png"
                image_data = f"data:{mimetype};base64," + base64.b64encode(file.read()).decode("utf-8")

        if not image_data:
            return api_error("No image data provided.", 400)

        from backend.database import update_user_profile_pic
        update_user_profile_pic(user_id, image_data)

        return jsonify({
            "success": True,
            "message": "Profile picture updated successfully.",
            "profile_pic": image_data
        })
    else:
        users = query_database(
            "SELECT profile_pic FROM users WHERE user_id = ?",
            (user_id,)
        )
        pic = users[0]["profile_pic"] if users else None
        return jsonify({
            "success": True,
            "profile_pic": pic
        })


# =====================================================
# 6. SECURE IMAGE DISPLAY
# =====================================================

@app.route(
    "/api/analysis/<int:analysis_id>/image/<path:image_name>",
    methods=["GET"]
)
@login_required
def serve_analysis_image(analysis_id, image_name):

    if not analysis_access_allowed(analysis_id):
        return api_error(
            "Analysis not found or access denied.",
            404
        )

    analysis_dir = (
        RESULT_FOLDER / str(analysis_id)
    ).resolve()

    image_path = (
        analysis_dir / image_name
    ).resolve()

    if not image_path.is_relative_to(analysis_dir):
        return api_error("Invalid image path.", 403)

    relative = image_path.relative_to(analysis_dir)

    if (
        not relative.parts
        or relative.parts[0]
        not in ("frames", "explainability")
    ):
        return api_error("Image access denied.", 403)

    if (
        not image_path.is_file()
        or image_path.suffix.lower()
        not in (".jpg", ".jpeg", ".png", ".webp")
    ):
        return api_error("Image not found.", 404)

    response = send_file(image_path)
    response.headers["Cache-Control"] = "no-store"

    return response


# =====================================================
# 7. VIDEO ANALYSIS
# =====================================================

@app.route("/api/analyze", methods=["POST"])
@login_required
def analyze_video():

    if not MODEL_LOADED:
        return api_error(
            "Trained VIGIL model is not loaded.",
            503
        )

    if "video" not in request.files:
        return api_error("Please select a video.")

    video = request.files["video"]

    compression_level = request.form.get(
        "compression_level", ""
    ).strip().upper()

    if not compression_level or compression_level not in ("C0", "C23", "C40"):
        compression_level = "AUTO"

    if not video.filename:
        return api_error("No video selected.")

    if not allowed_file(video.filename):
        return api_error("Unsupported video format.")

    original_filename = secure_filename(
        video.filename
    )

    unique_filename = (
        str(uuid.uuid4()) + "_" + original_filename
    )

    video_path = UPLOAD_FOLDER / unique_filename
    analysis_id = None

    try:
        # -----------------------------------------
        # STEP 1: SAVE VIDEO
        # -----------------------------------------

        video.save(str(video_path))

        if video_path.stat().st_size > MAX_VIDEO_SIZE:
            video_path.unlink(missing_ok=True)
            return api_error(
                "Maximum video size is 100 MB."
            )

        # -----------------------------------------
        # STEP 2: VALIDATE VIDEO
        # -----------------------------------------

        video_info = validate_video(video_path)

        # -----------------------------------------
        # STEP 3: CREATE ANALYSIS
        # -----------------------------------------

        analysis_id = create_analysis(
            user_id=get_current_user_id(),
            video_name=original_filename,
            compression_level=compression_level,
            duration=video_info["duration"],
            fps=video_info["fps"],
            resolution=video_info["resolution"]
        )

        initialize_analysis_steps(analysis_id)

        mark_step(
            analysis_id,
            "Video Upload",
            "completed",
            "Video uploaded successfully."
        )

        mark_step(
            analysis_id,
            "Video Validation",
            "completed",
            "Video metadata validated."
        )

        # -----------------------------------------
        # STEP 4: EXTRACT FRAMES
        # -----------------------------------------

        mark_step(
            analysis_id,
            "Frame Extraction",
            "running",
            "Extracting sampled video frames."
        )

        analysis_folder = (
            RESULT_FOLDER / str(analysis_id)
        )

        frame_folder = analysis_folder / "frames"

        analysis_folder.mkdir(
            parents=True, exist_ok=True
        )

        extracted_frames = extract_frames(
            video_path,
            num_frames=None
        )

        if not extracted_frames:
            raise ValueError(
                "No video frames were extracted."
            )

        saved_frame_paths = save_extracted_frames(
            extracted_frames,
            frame_folder
        )

        if len(saved_frame_paths) != len(extracted_frames):
            raise RuntimeError(
                "Some extracted frames could not be saved."
            )

        mark_step(
            analysis_id,
            "Frame Extraction",
            "completed",
            f"{len(extracted_frames)} frames extracted."
        )

        # -----------------------------------------
        # STEP 5: PREPROCESSING
        # -----------------------------------------

        mark_step(
            analysis_id,
            "Frame Preprocessing",
            "completed",
            "16 frames sampled internally from the original video."
        )

        # -----------------------------------------
        # STEP 6: TRAINED MODEL PREDICTION
        # -----------------------------------------

        mark_step(
            analysis_id,
            "Real/Fake Classification",
            "running",
            "Analyzing video using trained VIGIL model."
        )

        prediction_result = predict_video(
            VIGIL_MODEL,
            extracted_frames,
            video_path=video_path
        )

        prediction_label = str(
            prediction_result["prediction"]
        ).upper()

        if prediction_label not in ("REAL", "FAKE"):
            raise ValueError(
                "Model returned an invalid classification."
            )

        prediction = (
            "Real"
            if prediction_label == "REAL"
            else "Fake"
        )

        confidence = float(
            prediction_result["confidence"]
        )

        real_probability = float(
            prediction_result["real_probability"]
        )

        fake_probability = float(
            prediction_result["fake_probability"]
        )

        compression_prediction = str(
            prediction_result["compression_prediction"]
        )

        compression_confidence = float(
            prediction_result["compression_confidence"]
        )

        mark_step(
            analysis_id,
            "Real/Fake Classification",
            "completed",
            f"{prediction}: {confidence:.2f}% confidence."
        )

        mark_step(
            analysis_id,
            "Compression Classification",
            "completed",
            f"Predicted compression: {compression_prediction}."
        )

        mark_step(
            analysis_id,
            "Frame-Level Forensic Analysis",
            "completed",
            f"Forgery timeline: {len(prediction_result['timeline']['segments'])} suspicious segment(s) in "
            f"{prediction_result['timeline']['n_windows']} windows."
        )

        # -----------------------------------------
        # STEP 7: SAVE FRAME RESULTS
        # -----------------------------------------

        frame_records = []

        for index, item in enumerate(extracted_frames):

            image_path = saved_frame_paths[index]

            frame_records.append({
                "sample_number": item["sample_number"],
                "frame_number": item["frame_number"],
                "source_frame_number": item["frame_number"],
                "timestamp": item["timestamp"],
                "image_path": str(image_path),
                "prediction": "Included in video analysis",
                "confidence": None,
                "real_probability": None,
                "fake_probability": None
            })

        save_frame_results(
            analysis_id,
            frame_records
        )

        # -----------------------------------------
        # STEP 8: MODEL ATTRIBUTION
        # -----------------------------------------

        attribution_paths = {}
        explanation_method = "Not generated"

        mark_step(
            analysis_id,
            "Grad-CAM Visualization",
            "running",
            "Attempting model-based visual attribution."
        )

        try:
            attribution_paths = generate_gradcam(
                VIGIL_MODEL,
                extracted_frames,
                analysis_folder / "explainability",
                video_path=video_path,
                prediction_result=prediction_result
            ) or {}

            explanation_method = attribution_paths.get(
                "method", "Not generated"
            )

            if (
                attribution_paths.get("heatmap")
                and attribution_paths.get("overlay")
            ):
                mark_step(
                    analysis_id,
                    "Grad-CAM Visualization",
                    "completed",
                    explanation_method
                )
            else:
                mark_step(
                    analysis_id,
                    "Grad-CAM Visualization",
                    "pending",
                    "Visual attribution unavailable."
                )

        except Exception:
            app.logger.exception(
                "Visual attribution generation failed."
            )

            explanation_method = (
                "Unavailable: attribution generation failed"
            )

            mark_step(
                analysis_id,
                "Grad-CAM Visualization",
                "pending",
                "Visual attribution unavailable for this run."
            )

        # -----------------------------------------
        # STEP 9: TEST DATASET METRICS
        # -----------------------------------------

        # Previously reported held-out test metrics.
        # These are NOT calculated on this uploaded video.

        model_metrics = get_model_metrics()

        test_accuracy = model_metrics["accuracy"]
        test_precision = model_metrics["precision"]
        test_recall = model_metrics["recall"]
        test_f1 = model_metrics["f1_score"]
        compression_accuracy = model_metrics["compression_accuracy"]
        confusion_matrix = model_metrics["confusion_matrix"]

        model_performance = {
            "accuracy": test_accuracy,
            "precision": test_precision,
            "recall": test_recall,
            "f1_score": test_f1,
            "compression_accuracy": compression_accuracy,
            "confusion_matrix": confusion_matrix
        }

        # -----------------------------------------
        # STEP 10: PREPARE PDF DATA
        # -----------------------------------------

        report_filename = (
            f"VIGIL_Report_{analysis_id}.pdf"
        )

        report_path = (
            analysis_folder / report_filename
        )

        first_frame_path = (
            str(saved_frame_paths[0])
            if saved_frame_paths
            else None
        )

        report_data = {
            "video_id": str(analysis_id),
            "analysis_id": str(analysis_id),
            "report_id": str(analysis_id),
            "filename": original_filename,

            "file_size": (
                f"{video_info['file_size_mb']} MB"
            ),

            "duration": (
                f"{video_info['duration']} seconds"
            ),

            "resolution": video_info["resolution"],
            "fps": video_info["fps"],
            "frame_count": video_info["total_frames"],
            "format": video_path.suffix.upper(),
            "video_thumbnail": first_frame_path,

            "prediction": prediction,
            "confidence": round(confidence, 2),
            "real_probability": real_probability,
            "fake_probability": fake_probability,

            "compression_level": compression_level,
            "compression_prediction": compression_prediction,
            "compression_confidence": round(
                compression_confidence, 2
            ),

            "model_status": "Trained VIGIL model loaded",

            "accuracy": test_accuracy,
            "precision": test_precision,
            "recall": test_recall,
            "f1_score": test_f1,
            "compression_accuracy": compression_accuracy,
            "confusion_matrix": confusion_matrix,

            "observations": {
                "spatial": "EfficientNet-B0 analysed 16 face crops.",
                "frequency": "Native-resolution DCT statistics used for the compression level.",
                "temporal": "Overlapping windows scored for the forgery timeline.",
                "facial": (
                    "Face detected in the video."
                    if prediction_result.get("face_found")
                    else "No face detected; a centre crop was used."
                ),
                "vision_language": "Not used."
            },

            "gradcam_status": explanation_method,
            "explanation_method": explanation_method,

            "gradcam_original": attribution_paths.get(
                "original"
            ),
            "gradcam_heatmap": attribution_paths.get(
                "heatmap"
            ),
            "gradcam_overlay": attribution_paths.get(
                "overlay"
            ),

            "frames": frame_records,
            "timeline": prediction_result.get("timeline"),
            "reasons": attribution_paths.get("reasons") or [],
            "evidence_panels": attribution_paths.get("panels") or [],
            "decision_threshold": prediction_result.get("threshold"),
            "metrics_threshold": model_metrics.get("metrics_threshold"),
            "test_videos": model_metrics.get("test_videos"),

            "final_assessment": (
                f"The trained VIGIL model classified "
                f"the uploaded video as {prediction} "
                f"with {confidence:.2f}% confidence. "
                f"The predicted compression category "
                f"is {compression_prediction}. "
                f"This is an automated model assessment "
                f"and is not conclusive proof of "
                f"authenticity or manipulation."
            )
        }

        # -----------------------------------------
        # STEP 11: GENERATE PDF
        # -----------------------------------------

        mark_step(
            analysis_id,
            "Forensic Report Generation",
            "running",
            "Generating forensic PDF."
        )

        generate_forensic_report(
            report_data,
            str(report_path)
        )

        if not report_path.is_file():
            raise RuntimeError(
                "PDF report was not created."
            )

        mark_step(
            analysis_id,
            "Forensic Report Generation",
            "completed",
            "Forensic PDF generated successfully."
        )

        # -----------------------------------------
        # STEP 12: SAVE DATABASE RESULT
        # -----------------------------------------

        update_analysis(
            analysis_id,
            prediction=prediction,
            confidence=confidence,
            compression_prediction=compression_prediction,
            compression_confidence=compression_confidence,
            analysis_status="completed",
            report_id=f"{analysis_id}/{report_filename}",
            compression_level=compression_prediction
        )

        mark_step(
            analysis_id,
            "History Saved",
            "completed",
            "Analysis results saved successfully."
        )

        # -----------------------------------------
        # STEP 13: DASHBOARD RESPONSE
        # -----------------------------------------

        dashboard_frames = [
            serialize_frame(analysis_id, frame)
            for frame in frame_records
        ]

        dashboard_gradcam = serialize_gradcam(
            analysis_id,
            attribution_paths
        )

        return jsonify({
            "success": True,
            "demo_mode": False,
            "analysis_id": analysis_id,
            "message": (
                "VIGIL analysis completed successfully."
            ),

            "video_info": video_info,

            "prediction": prediction,
            "confidence": round(confidence, 2),
            "real_probability": real_probability,
            "fake_probability": fake_probability,

            "compression_level_selected": compression_level,
            "compression_prediction": compression_prediction,
            "compression_confidence": round(
                compression_confidence, 2
            ),

            "accuracy": test_accuracy,
            "precision": test_precision,
            "recall": test_recall,
            "f1_score": test_f1,
            "compression_accuracy": compression_accuracy,

            "model_performance": model_performance,

            "frames": dashboard_frames,
            "frames_extracted": len(extracted_frames),

            "gradcam": dashboard_gradcam,

            "timeline": prediction_result.get("timeline"),
            "reasons": attribution_paths.get("reasons") or [],
            "decision_threshold": prediction_result.get("threshold"),
            "metrics_threshold": model_metrics.get("metrics_threshold"),
            "face_found": prediction_result.get("face_found"),
            "compression_probabilities": prediction_result.get(
                "compression_probabilities"
            ),

            "forensic_report": (
                f"/api/report/{analysis_id}"
            ),

            "analysis_status": "completed"
        })

    except (ValueError, FileNotFoundError) as error:

        app.logger.exception(
            "VIGIL analysis validation failed."
        )

        if analysis_id is not None:
            update_status(analysis_id, "failed")

        return api_error(str(error))

    except Exception:

        app.logger.exception(
            "VIGIL video analysis failed."
        )

        if analysis_id is not None:
            update_status(analysis_id, "failed")

        return api_error(
            "Video analysis failed. "
            "Check the VS Code terminal.",
            500
        )


# =====================================================
# 8. USER ANALYSIS HISTORY
# =====================================================

@app.route("/api/history", methods=["GET"])
@login_required
def user_history():

    history = query_database(
        """
        SELECT *
        FROM analysis_results
        WHERE user_id = ?
        ORDER BY analyzed_at DESC
        """,
        (get_current_user_id(),)
    )

    return jsonify({
        "success": True,
        "total": len(history),
        "history": history
    })


# =====================================================
# 9. ADMIN STATISTICS
# =====================================================

@app.route("/api/admin/statistics", methods=["GET"])
@admin_required
def admin_statistics():

    statistics = {
        "total_users": get_database_value(
            "SELECT COUNT(*) FROM users WHERE role = 'user'"
        ),

        "total_analyses": get_database_value(
            "SELECT COUNT(*) FROM analysis_results"
        ),

        "real_count": get_database_value(
            """
            SELECT COUNT(*) FROM analysis_results
            WHERE prediction = 'Real'
            """
        ),

        "fake_count": get_database_value(
            """
            SELECT COUNT(*) FROM analysis_results
            WHERE prediction = 'Fake'
            """
        ),

        "c0_count": get_database_value(
            """
            SELECT COUNT(*) FROM analysis_results
            WHERE COALESCE(compression_prediction, compression_level) = 'C0'
            """
        ),

        "c23_count": get_database_value(
            """
            SELECT COUNT(*) FROM analysis_results
            WHERE COALESCE(compression_prediction, compression_level) = 'C23'
            """
        ),

        "c40_count": get_database_value(
            """
            SELECT COUNT(*) FROM analysis_results
            WHERE COALESCE(compression_prediction, compression_level) = 'C40'
            """
        )
    }

    return jsonify({
        "success": True,
        "statistics": statistics
    })


# =====================================================
# 10. ADMIN REGISTERED USERS
# =====================================================

@app.route("/api/admin/users", methods=["GET"])
@admin_required
def admin_users():

    users = query_database(
        """
        SELECT user_id, username, email,
               role, is_active, created_at
        FROM users
        WHERE role = 'user'
        ORDER BY created_at ASC, user_id ASC
        """
    )

    return jsonify({
        "success": True,
        "total": len(users),
        "users": users
    })


# =====================================================
# 11. ADMIN ANALYSIS HISTORY
# =====================================================

@app.route("/api/admin/history", methods=["GET"])
@admin_required
def admin_history():

    history = query_database(
        """
        SELECT a.*, u.username, u.email
        FROM analysis_results AS a
        JOIN users AS u
        ON a.user_id = u.user_id
        ORDER BY a.analyzed_at DESC
        """
    )

    return jsonify({
        "success": True,
        "total": len(history),
        "history": history
    })


# =====================================================
# 12. ADMIN USER HISTORY
# =====================================================

@app.route(
    "/api/admin/users/<int:user_id>/history",
    methods=["GET"]
)
@admin_required
def admin_user_history(user_id):

    users = query_database(
        """
        SELECT user_id, username, email
        FROM users
        WHERE user_id = ?
        """,
        (user_id,)
    )

    if not users:
        return api_error("User not found.", 404)

    history = query_database(
        """
        SELECT *
        FROM analysis_results
        WHERE user_id = ?
        ORDER BY analyzed_at DESC
        """,
        (user_id,)
    )

    return jsonify({
        "success": True,
        "user": users[0],
        "history": history
    })


# =====================================================
# 13. FRAME RESULTS
# =====================================================

@app.route(
    "/api/analysis/<int:analysis_id>/frames",
    methods=["GET"]
)
@login_required
def analysis_frames(analysis_id):

    if not analysis_access_allowed(analysis_id):
        return api_error(
            "Analysis not found or access denied.",
            404
        )

    records = query_database(
        """
        SELECT *
        FROM frame_results
        WHERE analysis_id = ?
        ORDER BY sample_number
        """,
        (analysis_id,)
    )

    frames = [
        serialize_frame(analysis_id, frame)
        for frame in records
    ]

    return jsonify({
        "success": True,
        "frames": frames
    })


# =====================================================
# 14. DOWNLOAD PDF REPORT
# =====================================================

@app.route(
    "/api/report/<int:analysis_id>",
    methods=["GET"]
)
@login_required
def download_report(analysis_id):

    if not analysis_access_allowed(analysis_id):
        return api_error(
            "Analysis not found or access denied.",
            404
        )

    records = query_database(
        """
        SELECT report_id
        FROM analysis_results
        WHERE analysis_id = ?
        """,
        (analysis_id,)
    )

    if not records or not records[0]["report_id"]:
        return api_error(
            "No report available.", 404
        )

    report_path = (
        RESULT_FOLDER / records[0]["report_id"]
    ).resolve()

    if (
        not report_path.is_relative_to(
            RESULT_FOLDER.resolve()
        )
        or not report_path.is_file()
    ):
        return api_error(
            "Report file not found.", 404
        )

    return send_file(
        report_path,
        as_attachment=True,
        download_name=report_path.name
    )


# =====================================================
# 15. LOGOUT
# =====================================================

@app.route("/api/logout", methods=["POST"])
def logout():

    data = request.get_json(silent=True) or {}
    role = data.get("role")

    if role == "admin":
        session.pop("admin_id", None)
        session.pop("admin_username", None)
        session.pop("admin_role", None)
    elif role == "user":
        session.pop("user_id", None)
        session.pop("username", None)
        session.pop("role", None)
        session.pop("user_role", None)
    else:
        session.clear()

    return jsonify({
        "success": True,
        "message": "Logged out successfully."
    })


# =====================================================
# 16. ERROR HANDLERS
# =====================================================

@app.errorhandler(413)
def file_too_large(error):
    return api_error(
        "File too large. Maximum size is 100 MB.",
        413
    )


@app.errorhandler(404)
def not_found(error):
    return api_error(
        "Requested endpoint not found.",
        404
    )


@app.errorhandler(500)
def internal_error(error):
    return api_error(
        "An internal server error occurred.",
        500
    )


# =====================================================
# 17. START SERVER
# =====================================================

if __name__ == "__main__":

    print("\n===================================")
    print("        VIGIL BACKEND SERVER")
    print("===================================")
    print("Server: http://127.0.0.1:5000")
    print("Trained VIGIL Model:", MODEL_LOADED)
    print("Video Classification: Enabled")
    print("Compression Classification: Enabled")
    print("Adaptive Frame Extraction: Enabled")
    print("Forensic PDF Generation: Enabled")
    print("Dashboard Image URLs: Enabled")
    print("===================================\n")

    port = int(os.environ.get("PORT", 5000))
    host = os.environ.get("HOST", "127.0.0.1")

    app.run(
        host=host,
        port=port,
        debug=False
    )