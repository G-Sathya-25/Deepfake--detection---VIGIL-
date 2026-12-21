import sys
import argparse
from pathlib import Path
from getpass import getpass

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.database import init_db, create_admin


def main():

    init_db()

    parser = argparse.ArgumentParser(description="Create a VIGIL Administrator Account")
    parser.add_argument("-u", "--username", help="Admin username")
    parser.add_argument("-e", "--email", help="Admin email")
    parser.add_argument("-p", "--password", help="Admin password (min 8 characters)")

    args = parser.parse_args()

    username = args.username
    email = args.email
    password = args.password

    if not (username and email and password):
        print("\n========== VIGIL ADMIN CREATION ==========\n")
        if not username:
            username = input("Enter admin username: ").strip()
        if not email:
            email = input("Enter admin email: ").strip().lower()
        if not password:
            password = getpass("Enter admin password: ")
            confirm_password = getpass("Confirm admin password: ")
            if password != confirm_password:
                print("\nPasswords do not match.")
                return

    username = (username or "").strip()
    email = (email or "").strip().lower()

    if not username or not email or not password:
        print("\nAll fields are required.")
        return

    if len(password) < 8:
        print("\nPassword must contain at least 8 characters.")
        return

    success, message = create_admin(
        username,
        email,
        password
    )

    print("\n" + message)


if __name__ == "__main__":
    main()
