import os
import sys
import sqlite3
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.database import get_connection


def migrate_database():

    print("\n================================")
    print("       VIGIL DATABASE MIGRATION")
    print("================================\n")

    connection = get_connection()

    try:

        # Check whether users table exists
        table = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name = 'users'
            """
        ).fetchone()

        if table is None:
            print("Users table not found.")
            return

        # Get existing column names
        columns = [
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(users)"
            ).fetchall()
        ]

        print("Existing columns:")
        print(columns)

        # Add role column
        if "role" not in columns:

            connection.execute(
                """
                ALTER TABLE users
                ADD COLUMN role TEXT NOT NULL DEFAULT 'user'
                """
            )

            print("\nRole column added successfully.")

        else:
            print("\nRole column already exists.")

        # Add is_active column
        if "is_active" not in columns:

            connection.execute(
                """
                ALTER TABLE users
                ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1
                """
            )

            print("is_active column added successfully.")

        else:
            print("is_active column already exists.")

        # Commit changes
        connection.commit()

        # Verify updated table
        updated_columns = [
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(users)"
            ).fetchall()
        ]

        print("\nUpdated users table:")
        for column in updated_columns:
            print(" -", column)

        print("\n================================")
        print("DATABASE MIGRATION COMPLETED")
        print("================================")

    except sqlite3.Error as error:

        connection.rollback()

        print("\nDATABASE ERROR:", error)

    except Exception as error:

        connection.rollback()

        print("\nMIGRATION ERROR:", error)

    finally:

        connection.close()


if __name__ == "__main__":
    migrate_database()