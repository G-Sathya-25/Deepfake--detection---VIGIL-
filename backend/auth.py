from functools import wraps

from flask import Blueprint, request, jsonify, session

from backend.database import (
    create_user,
    verify_user,
    get_user_by_id,
    reset_password
)

auth = Blueprint("auth", __name__)


# ==========================================
# RESPONSE HELPERS
# ==========================================

def success_response(message, user=None):

    response = {
        "success": True,
        "message": message
    }

    if user is not None:
        response["user"] = user

    return jsonify(response)


def error_response(message, status_code=400):

    return jsonify({
        "success": False,
        "message": message
    }), status_code


def serialize_user(user):

    u_dict = dict(user) if user else {}
    return {
        "user_id": u_dict.get("user_id"),
        "username": u_dict.get("username"),
        "email": u_dict.get("email"),
        "role": u_dict.get("role"),
        "is_active": u_dict.get("is_active"),
        "profile_pic": u_dict.get("profile_pic")
    }


# ==========================================
# LOGIN REQUIRED (REGULAR USER)
# ==========================================

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        user_id = session.get("user_id")

        if not user_id:
            return error_response(
                "Please login to continue.",
                401
            )

        user = get_user_by_id(user_id)

        if not user:
            session.pop("user_id", None)
            return error_response(
                "User account not found.",
                401
            )

        if not user["is_active"]:
            session.pop("user_id", None)
            return error_response(
                "Your account is inactive.",
                403
            )

        if user["role"] != "user":
            return error_response(
                "Regular user account required.",
                403
            )

        return function(*args, **kwargs)

    return wrapper


# ==========================================
# ADMIN REQUIRED
# ==========================================

def admin_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        admin_id = session.get("admin_id") or (session.get("user_id") if session.get("role") == "admin" else None)

        if not admin_id:
            return error_response(
                "Please login first.",
                401
            )

        user = get_user_by_id(admin_id)

        if not user:
            session.pop("admin_id", None)
            return error_response(
                "Account not found.",
                401
            )

        if not user["is_active"]:
            session.pop("admin_id", None)
            return error_response(
                "Account is inactive.",
                403
            )

        if user["role"] != "admin":
            return error_response(
                "Admin access only.",
                403
            )

        return function(*args, **kwargs)

    return wrapper


# ==========================================
# USER REGISTRATION
# ==========================================

@auth.route("/api/register", methods=["POST"])
def register():

    data = request.get_json(silent=True) or {}

    username = str(data.get("username", "")).strip()
    email = str(data.get("email", "")).strip().lower()
    password = data.get("password", "")

    if not username or not email or not password:
        return error_response(
            "Please fill in all fields."
        )

    if len(username) < 3:
        return error_response(
            "Username must contain at least 3 characters."
        )

    if len(password) < 8:
        return error_response(
            "Password must contain at least 8 characters."
        )

    if "@" not in email or "." not in email:
        return error_response(
            "Enter a valid email address."
        )

    created, message = create_user(
        username,
        email,
        password
    )

    if not created:
        return error_response(message, 409)

    return success_response(
        "Account created successfully. Please login."
    ), 201


# ==========================================
# LOGIN & ROLE SEPARATION
# ==========================================

def _handle_login(expected_role=None):

    data = request.get_json(silent=True) or {}

    username = str(data.get("username", "")).strip()
    password = data.get("password", "")
    requested_role = (expected_role or str(data.get("role", ""))).strip().lower()

    if not username or not password:
        return error_response(
            "Enter your email or username and password."
        )

    user = verify_user(username, password)

    if not user:
        return error_response(
            "Invalid email/username or password.",
            401
        )

    if not user["is_active"]:
        return error_response(
            "Your account is inactive.",
            403
        )

    # Role separation enforcement:
    # If Admin Login was chosen, strictly require an administrator account
    if requested_role == "admin" and user["role"] != "admin":
        return error_response(
            "Access denied. Administrator privileges required. Please use User Login.",
            403
        )

    # If User Login was chosen, reject administrator accounts so they must log in through Admin Login
    if requested_role == "user" and user["role"] != "user":
        return error_response(
            "Incorrect credentials for User Login. Administrator accounts can only log in through Admin Login.",
            401
        )

    # Session management with independent User and Admin session slots
    if user["role"] == "admin":
        session["admin_id"] = user["user_id"]
        session["admin_username"] = user["username"]
        session["admin_role"] = "admin"
    else:
        session["user_id"] = user["user_id"]
        session["username"] = user["username"]
        session["user_role"] = "user"
        session["role"] = "user"

    session.permanent = True

    return success_response(
        "Login successful.",
        serialize_user(user)
    )


@auth.route("/api/login", methods=["POST"])
def login():
    return _handle_login()


@auth.route("/api/admin/login", methods=["POST"])
def admin_login():
    return _handle_login(expected_role="admin")


@auth.route("/api/user/login", methods=["POST"])
def user_login():
    return _handle_login(expected_role="user")


# ==========================================
# PASSWORD RECOVERY / RESET
# ==========================================

@auth.route("/api/auth/reset-password", methods=["POST"])
@auth.route("/api/reset-password", methods=["POST"])
def reset_password_route():

    data = request.get_json(silent=True) or {}

    identifier = str(data.get("username_or_email", data.get("username", ""))).strip()
    new_password = str(data.get("new_password", ""))
    confirm_password = str(data.get("confirm_password", ""))
    role = data.get("role")

    if not identifier:
        return error_response(
            "Please enter your username or registered email."
        )

    if not new_password:
        return error_response(
            "Please enter a new password."
        )

    if len(new_password) < 8:
        return error_response(
            "Password must contain at least 8 characters."
        )

    if new_password != confirm_password:
        return error_response(
            "Passwords do not match."
        )

    if str(role or "").strip().lower() == "admin":
        return error_response(
            "Administrator passwords cannot be reset through this form. Contact the server owner or reset locally.",
            403
        )

    success, message = reset_password(
        identifier,
        new_password,
        expected_role=role,
        allow_admin=False
    )

    if not success:
        status_code = 403 if "Administrator passwords" in message else 400
        return error_response(message, status_code)

    return success_response(message)


# ==========================================
# CURRENT USER
# ==========================================

@auth.route("/api/me", methods=["GET"])
def current_user():

    admin_id = session.get("admin_id")
    user_id = session.get("user_id")
    target_id = admin_id or user_id

    if not target_id:
        return error_response(
            "Authentication required.",
            401
        )

    user = get_user_by_id(target_id)

    if not user or not user["is_active"]:
        return error_response(
            "User account not found.",
            401
        )

    return success_response(
        "User details retrieved successfully.",
        serialize_user(user)
    )


# ==========================================
# AUTHENTICATION STATUS
# ==========================================

@auth.route("/api/auth/status", methods=["GET"])
def auth_status():

    user_id = session.get("user_id")

    if not user_id:
        return jsonify({
            "success": True,
            "authenticated": False,
            "user": None
        })

    user = get_user_by_id(user_id)

    if not user or not user["is_active"]:

        session.pop("user_id", None)

        return jsonify({
            "success": True,
            "authenticated": False,
            "user": None
        })

    return jsonify({
        "success": True,
        "authenticated": True,
        "user": serialize_user(user)
    })


# ==========================================
# LOGOUT
# ==========================================

@auth.route("/api/logout", methods=["POST"])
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

    return success_response(
        "Logged out successfully."
    )