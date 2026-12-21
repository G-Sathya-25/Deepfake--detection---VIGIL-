import os
import shutil
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = BASE_DIR / "database" / "deepfake_database.db"
UPLOADS_DIR = BASE_DIR / "uploads"
RESULTS_DIR = BASE_DIR / "results"

def reset_all():
    print("========================================")
    print("      VIGIL SYSTEM FULL REFRESH        ")
    print("========================================")

    # 1. Reset Database Tables
    if DATABASE_PATH.exists():
        print(f"\n[1/4] Resetting SQLite database at {DATABASE_PATH}...")
        conn = sqlite3.connect(str(DATABASE_PATH))
        cursor = conn.cursor()

        try:
            cursor.execute("PRAGMA foreign_keys = OFF;")
            
            # Get all user tables
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
            tables = [row[0] for row in cursor.fetchall()]

            for table in tables:
                cursor.execute(f"DELETE FROM {table};")
                print(f"  - Cleared table: {table}")

            # Reset auto-increment sequence counters to 0
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='sqlite_sequence'")
            if cursor.fetchone():
                cursor.execute("DELETE FROM sqlite_sequence;")
                print("  - Cleared table: sqlite_sequence (IDs reset to 0)")

            cursor.execute("PRAGMA foreign_keys = ON;")
            conn.commit()

            cursor.execute("VACUUM;")
            print("  - Database vacuumed and defragmented.")

        except Exception as e:
            conn.rollback()
            print(f"Error resetting database: {e}")
            raise
        finally:
            conn.close()
    else:
        print("\n[1/4] Database file does not exist yet.")

    # 2. Clean uploads directory
    print(f"\n[2/4] Cleaning uploads directory at {UPLOADS_DIR}...")
    uploads_count = 0
    if UPLOADS_DIR.exists():
        for item in UPLOADS_DIR.iterdir():
            try:
                if item.is_file():
                    item.unlink()
                    uploads_count += 1
                elif item.is_dir():
                    shutil.rmtree(item)
                    uploads_count += 1
            except Exception as e:
                print(f"  Warning deleting upload {item.name}: {e}")
    else:
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  - Removed {uploads_count} uploaded file(s).")

    # 3. Clean results directory
    print(f"\n[3/4] Cleaning results directory at {RESULTS_DIR}...")
    results_count = 0
    if RESULTS_DIR.exists():
        for item in RESULTS_DIR.iterdir():
            try:
                if item.is_file():
                    item.unlink()
                    results_count += 1
                elif item.is_dir():
                    shutil.rmtree(item)
                    results_count += 1
            except Exception as e:
                print(f"  Warning deleting result {item.name}: {e}")
    else:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"  - Removed {results_count} result item(s).")

    # 4. Re-initialize and verify schema
    print("\n[4/4] Verifying database schema integrity...")
    import sys
    if str(BASE_DIR) not in sys.path:
        sys.path.insert(0, str(BASE_DIR))
    from backend.database import init_db, migrate_database
    init_db()
    migrate_database()

    # Verification counts
    conn = sqlite3.connect(str(DATABASE_PATH))
    c = conn.cursor()
    c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    tables = [row[0] for row in c.fetchall()]
    print("\nCurrent Database State:")
    for t in tables:
        c.execute(f"SELECT COUNT(*) FROM {t}")
        count = c.fetchone()[0]
        print(f"  - {t}: {count} rows")
    conn.close()

    print("\n>>> System has been completely refreshed to 0! <<<")

if __name__ == "__main__":
    reset_all()
