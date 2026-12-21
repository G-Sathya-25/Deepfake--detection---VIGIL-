import sqlite3
from pathlib import Path
from werkzeug.security import generate_password_hash, check_password_hash


# =====================================================
# DATABASE CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATABASE_DIR = BASE_DIR / "database"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = DATABASE_DIR / "deepfake_database.db"


# =====================================================
# DATABASE CONNECTION
# =====================================================

def get_connection():

    connection = sqlite3.connect(str(DATABASE_PATH))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


# =====================================================
# DATABASE MIGRATION
# =====================================================

def migrate_database():

    connection = get_connection()

    try:

        # ---------------- USERS TABLE ----------------

        user_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(users)"
            ).fetchall()
        }

        user_required = {
            "role": "TEXT NOT NULL DEFAULT 'user'",
            "is_active": "INTEGER NOT NULL DEFAULT 1",
            "profile_pic": "TEXT"
        }

        for column, definition in user_required.items():

            if column not in user_columns:

                connection.execute(
                    f"ALTER TABLE users ADD COLUMN {column} {definition}"
                )

                print(f"Added users column: {column}")

        # ---------------- ANALYSIS TABLE ----------------

        analysis_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(analysis_results)"
            ).fetchall()
        }

        analysis_required = {
            "compression_level": "TEXT",
            "duration": "REAL",
            "fps": "REAL",
            "resolution": "TEXT",
            "prediction": "TEXT",
            "confidence": "REAL",
            "compression_prediction": "TEXT",
            "compression_confidence": "REAL",
            "analysis_status": "TEXT DEFAULT 'pending'",
            "report_id": "TEXT",
            "analyzed_at": "TIMESTAMP"
        }

        for column, definition in analysis_required.items():

            if column not in analysis_columns:

                connection.execute(
                    f"ALTER TABLE analysis_results ADD COLUMN {column} {definition}"
                )

                print(f"Added analysis column: {column}")

        connection.commit()

        print("Database migration completed.")

    except Exception as error:

        connection.rollback()
        print("Migration error:", error)
        raise

    finally:

        connection.close()


# =====================================================
# INITIALIZE DATABASE
# =====================================================

def init_db():

    connection = get_connection()

    try:

        connection.executescript("""

        CREATE TABLE IF NOT EXISTS users (

            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

        );


        CREATE TABLE IF NOT EXISTS analysis_results (

            analysis_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            video_name TEXT NOT NULL,
            compression_level TEXT,
            duration REAL,
            fps REAL,
            resolution TEXT,
            prediction TEXT,
            confidence REAL,
            compression_prediction TEXT,
            compression_confidence REAL,
            analysis_status TEXT DEFAULT 'pending',
            report_id TEXT,
            analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY(user_id)
                REFERENCES users(user_id)

        );


        CREATE TABLE IF NOT EXISTS analysis_steps (

            step_id INTEGER PRIMARY KEY AUTOINCREMENT,
            analysis_id INTEGER NOT NULL,
            step_name TEXT NOT NULL,
            step_status TEXT DEFAULT 'pending',
            started_at TIMESTAMP,
            completed_at TIMESTAMP,
            details TEXT,

            FOREIGN KEY(analysis_id)
                REFERENCES analysis_results(analysis_id)
                ON DELETE CASCADE

        );


        CREATE TABLE IF NOT EXISTS frame_results (

            frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
            analysis_id INTEGER NOT NULL,
            sample_number INTEGER,
            source_frame_number INTEGER,
            timestamp REAL,
            prediction TEXT,
            confidence REAL,
            real_probability REAL,
            fake_probability REAL,

            FOREIGN KEY(analysis_id)
                REFERENCES analysis_results(analysis_id)
                ON DELETE CASCADE

        );


        CREATE INDEX IF NOT EXISTS idx_analysis_user
        ON analysis_results(user_id);

        CREATE INDEX IF NOT EXISTS idx_analysis_date
        ON analysis_results(analyzed_at);

        """)

        connection.commit()

    finally:

        connection.close()

    migrate_database()

    print("VIGIL database initialized successfully.")
    print("Database location:", DATABASE_PATH)


# =====================================================
# CREATE USER ACCOUNT
# =====================================================

def create_user(username, email, password):

    username = username.strip()
    email = email.strip().lower()

    if not username or not email or not password:
        return False, "All fields are required."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    connection = get_connection()

    try:

        existing = connection.execute(
            """
            SELECT user_id
            FROM users
            WHERE LOWER(username) = LOWER(?)
               OR LOWER(email) = LOWER(?)
            """,
            (username, email)
        ).fetchone()

        if existing:
            return False, "Username or email already registered."

        password_hash = generate_password_hash(password)

        connection.execute(
            """
            INSERT INTO users
            (username, email, password_hash, role, is_active)
            VALUES (?, ?, ?, 'user', 1)
            """,
            (username, email, password_hash)
        )

        connection.commit()

        return True, "User account created successfully."

    except sqlite3.Error as error:

        connection.rollback()
        print("USER DATABASE ERROR:", error)

        return False, "Unable to create user account."

    finally:

        connection.close()


# =====================================================
# CREATE ADMIN ACCOUNT
# =====================================================

def create_admin(username, email, password):

    username = username.strip()
    email = email.strip().lower()

    if not username or not email or not password:
        return False, "All fields are required."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    connection = get_connection()

    try:

        existing_user = connection.execute(
            """
            SELECT user_id
            FROM users
            WHERE LOWER(username) = LOWER(?)
               OR LOWER(email) = LOWER(?)
            """,
            (username, email)
        ).fetchone()

        if existing_user:
            return False, "Username or email already exists."

        password_hash = generate_password_hash(password)

        connection.execute(
            """
            INSERT INTO users
            (username, email, password_hash, role, is_active)
            VALUES (?, ?, ?, 'admin', 1)
            """,
            (username, email, password_hash)
        )

        connection.commit()

        return True, "Admin account created successfully."

    except sqlite3.Error as error:

        connection.rollback()
        print("ADMIN DATABASE ERROR:", error)

        return False, str(error)

    finally:

        connection.close()


# =====================================================
# VERIFY LOGIN
# =====================================================

def verify_user(username_or_email, password):

    connection = get_connection()

    try:

        user = connection.execute(
            """
            SELECT *
            FROM users
            WHERE LOWER(username) = LOWER(?)
               OR LOWER(email) = LOWER(?)
            """,
            (username_or_email, username_or_email)
        ).fetchone()

        if user is None:
            return None

        if not user["is_active"]:
            return None

        if not check_password_hash(
            user["password_hash"],
            password
        ):
            return None

        return dict(user)

    finally:

        connection.close()


# =====================================================
# GET USER BY ID
# =====================================================

def get_user_by_id(user_id):

    connection = get_connection()

    try:

        user = connection.execute(
            """
            SELECT user_id, username, email, role,
                   is_active, profile_pic, created_at
            FROM users
            WHERE user_id = ?
            """,
            (user_id,)
        ).fetchone()

        return dict(user) if user else None

    finally:

        connection.close()


# =====================================================
# UPDATE PROFILE PICTURE
# =====================================================

def update_user_profile_pic(user_id, profile_pic):

    connection = get_connection()

    try:

        connection.execute(
            """
            UPDATE users
            SET profile_pic = ?
            WHERE user_id = ?
            """,
            (profile_pic, user_id)
        )

        connection.commit()

        return True

    except sqlite3.Error as error:

        connection.rollback()
        print("UPDATE AVATAR ERROR:", error)
        return False

    finally:

        connection.close()


# =====================================================
# RESET USER PASSWORD
# =====================================================

def reset_password(username_or_email, new_password, expected_role=None, allow_admin=True):

    username_or_email = str(username_or_email).strip()

    if not username_or_email or not new_password:
        return False, "Username/email and new password are required."

    if len(new_password) < 8:
        return False, "New password must contain at least 8 characters."

    connection = get_connection()

    try:

        user = connection.execute(
            """
            SELECT user_id, username, email, role, is_active
            FROM users
            WHERE LOWER(username) = LOWER(?)
               OR LOWER(email) = LOWER(?)
            """,
            (username_or_email, username_or_email)
        ).fetchone()

        if user is None:
            return False, "No account found matching that username or email."

        if not user["is_active"]:
            return False, "This account is inactive. Please contact system support."

        if not allow_admin and user["role"] == "admin":
            return False, "Administrator passwords cannot be reset through this form. Contact the server owner or reset locally."

        if expected_role:
            expected_role = str(expected_role).strip().lower()
            if expected_role == "admin" and user["role"] != "admin":
                return False, "Access denied. That account is not an administrator account. Please switch to User Login to reset your password."
            if expected_role == "user" and user["role"] == "admin":
                return False, "That is an administrator account. Please switch to Admin Login to reset your password."

        password_hash = generate_password_hash(new_password)

        connection.execute(
            """
            UPDATE users
            SET password_hash = ?
            WHERE user_id = ?
            """,
            (password_hash, user["user_id"])
        )

        connection.commit()

        return True, "Password has been successfully updated! You can now log in with your new password."

    except sqlite3.Error as error:

        connection.rollback()
        print("RESET PASSWORD DATABASE ERROR:", error)
        return False, "Unable to reset password. Please try again."

    finally:

        connection.close()


# =====================================================
# CREATE VIDEO ANALYSIS
# =====================================================

def create_analysis(
    user_id,
    video_name,
    compression_level="AUTO",
    duration=0,
    fps=0,
    resolution="Unknown"
):

    connection = get_connection()

    try:

        cursor = connection.execute(
            """
            INSERT INTO analysis_results (
                user_id,
                video_name,
                compression_level,
                duration,
                fps,
                resolution,
                analysis_status
            )
            VALUES (?, ?, ?, ?, ?, ?, 'pending')
            """,
            (
                user_id,
                video_name,
                compression_level or "AUTO",
                duration,
                fps,
                resolution
            )
        )

        connection.commit()

        return cursor.lastrowid

    finally:

        connection.close()


# =====================================================
# UPDATE ANALYSIS RESULT
# =====================================================

def update_analysis(
    analysis_id,
    prediction=None,
    confidence=None,
    compression_prediction=None,
    compression_confidence=None,
    analysis_status=None,
    report_id=None,
    compression_level=None
):

    connection = get_connection()

    try:

        resolved_compression = compression_level or compression_prediction

        connection.execute(
            """
            UPDATE analysis_results
            SET prediction = ?,
                confidence = ?,
                compression_level = COALESCE(?, compression_level),
                compression_prediction = ?,
                compression_confidence = ?,
                analysis_status = ?,
                report_id = ?
            WHERE analysis_id = ?
            """,
            (
                prediction,
                confidence,
                resolved_compression,
                compression_prediction,
                compression_confidence,
                analysis_status,
                report_id,
                analysis_id
            )
        )

        connection.commit()

    finally:

        connection.close()


# =====================================================
# SAVE FRAME RESULTS
# =====================================================

def save_frame_results(analysis_id, frames):

    connection = get_connection()

    try:

        for frame in frames:

            connection.execute(
                """
                INSERT INTO frame_results (
                    analysis_id,
                    sample_number,
                    source_frame_number,
                    timestamp,
                    prediction,
                    confidence,
                    real_probability,
                    fake_probability
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis_id,
                    frame.get("sample_number"),
                    frame.get("frame_number"),
                    frame.get("timestamp"),
                    frame.get("prediction"),
                    frame.get("confidence"),
                    frame.get("real_probability"),
                    frame.get("fake_probability")
                )
            )

        connection.commit()

    finally:

        connection.close()


# =====================================================
# ANALYSIS STEPS
# =====================================================

ANALYSIS_STEPS = [
    "Video Upload",
    "Video Validation",
    "Frame Extraction",
    "Frame Preprocessing",
    "Real/Fake Classification",
    "Compression Classification",
    "Frame-Level Forensic Analysis",
    "Grad-CAM Visualization",
    "Forensic Report Generation",
    "History Saved"
]


def initialize_analysis_steps(analysis_id):

    connection = get_connection()

    try:

        for step in ANALYSIS_STEPS:

            connection.execute(
                """
                INSERT INTO analysis_steps
                (analysis_id, step_name, step_status)
                VALUES (?, ?, 'pending')
                """,
                (analysis_id, step)
            )

        connection.commit()

    finally:

        connection.close()


def update_analysis_step(
    analysis_id,
    step_name,
    step_status,
    details=None
):

    connection = get_connection()

    try:

        connection.execute(
            """
            UPDATE analysis_steps
            SET step_status = ?,
                details = ?,
                started_at = CASE
                    WHEN ? = 'running'
                    THEN CURRENT_TIMESTAMP
                    ELSE started_at
                END,
                completed_at = CASE
                    WHEN ? IN ('completed', 'failed')
                    THEN CURRENT_TIMESTAMP
                    ELSE completed_at
                END
            WHERE analysis_id = ?
              AND step_name = ?
            """,
            (
                step_status,
                details,
                step_status,
                step_status,
                analysis_id,
                step_name
            )
        )

        connection.commit()

    finally:

        connection.close()


# =====================================================
# GET ANALYSIS STEPS
# =====================================================

def get_analysis_steps(analysis_id):

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT *
            FROM analysis_steps
            WHERE analysis_id = ?
            ORDER BY step_id
            """,
            (analysis_id,)
        ).fetchall()

        return [dict(row) for row in rows]

    finally:

        connection.close()


# =====================================================
# GET FRAME RESULTS
# =====================================================

def get_frame_results(analysis_id):

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT *
            FROM frame_results
            WHERE analysis_id = ?
            ORDER BY sample_number
            """,
            (analysis_id,)
        ).fetchall()

        return [dict(row) for row in rows]

    finally:

        connection.close()


# =====================================================
# USER ANALYSIS HISTORY
# =====================================================

def get_user_history(user_id):

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT *
            FROM analysis_results
            WHERE user_id = ?
            ORDER BY analyzed_at DESC
            """,
            (user_id,)
        ).fetchall()

        return [dict(row) for row in rows]

    finally:

        connection.close()


# =====================================================
# ADMIN - ALL USERS
# =====================================================

def get_all_users():

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT user_id, username, email,
                   role, is_active, created_at
            FROM users
            ORDER BY created_at DESC
            """
        ).fetchall()

        return [dict(row) for row in rows]

    finally:

        connection.close()


# =====================================================
# ADMIN - ALL ANALYSIS HISTORY
# =====================================================

def get_all_analysis_history():

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT
                a.*,
                u.username,
                u.email
            FROM analysis_results AS a
            JOIN users AS u
                ON a.user_id = u.user_id
            ORDER BY a.analyzed_at DESC
            """
        ).fetchall()

        return [dict(row) for row in rows]

    finally:

        connection.close()


# =====================================================
# ADMIN STATISTICS
# =====================================================

def get_admin_statistics():

    connection = get_connection()

    try:

        total_users = connection.execute(
            """
            SELECT COUNT(*)
            FROM users
            WHERE role = 'user'
            """
        ).fetchone()[0]

        total_analyses = connection.execute(
            """
            SELECT COUNT(*)
            FROM analysis_results
            """
        ).fetchone()[0]

        real_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM analysis_results
            WHERE prediction = 'Real'
            """
        ).fetchone()[0]

        fake_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM analysis_results
            WHERE prediction = 'Fake'
            """
        ).fetchone()[0]

        compression_counts = connection.execute(
            """
            SELECT
                SUM(CASE WHEN COALESCE(compression_prediction, compression_level) = 'C0'
                    THEN 1 ELSE 0 END) AS c0_count,

                SUM(CASE WHEN COALESCE(compression_prediction, compression_level) = 'C23'
                    THEN 1 ELSE 0 END) AS c23_count,

                SUM(CASE WHEN COALESCE(compression_prediction, compression_level) = 'C40'
                    THEN 1 ELSE 0 END) AS c40_count

            FROM analysis_results
            """
        ).fetchone()

        return {
            "total_users": total_users,
            "total_analyses": total_analyses,
            "real_count": real_count,
            "fake_count": fake_count,
            "c0_count": compression_counts["c0_count"] or 0,
            "c23_count": compression_counts["c23_count"] or 0,
            "c40_count": compression_counts["c40_count"] or 0
        }

    finally:

        connection.close()


# =====================================================
# RUN DATABASE DIRECTLY
# =====================================================

if __name__ == "__main__":

    init_db()

    print("VIGIL database ready.")