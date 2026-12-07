import csv
import glob
import os
import sqlite3

# Resolve project paths relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SQL_DIR = os.path.join(BASE_DIR, "sql")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

DB_PATH = os.path.join(BASE_DIR, "auction_analytics.db")
if not os.path.exists(DB_PATH):
    DB_PATH = "auction_analytics.db"


def export_all_sql() -> None:
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    os.makedirs(REPORTS_DIR, exist_ok=True)
    sql_files = sorted(glob.glob(os.path.join(SQL_DIR, "*.sql")))

    if not sql_files:
        print(f"No .sql files found in {SQL_DIR}")
        return

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    print(f"Exporting {len(sql_files)} SQL reports to {REPORTS_DIR}\n")

    for sql_path in sql_files:
        report_name = os.path.splitext(os.path.basename(sql_path))[0]
        csv_path = os.path.join(REPORTS_DIR, f"{report_name}.csv")

        with open(sql_path, "r", encoding="utf-8") as f:
            query = f.read()

        cursor.execute(query)
        rows = cursor.fetchall()
        headers = [desc[0] for desc in cursor.description] if cursor.description else []

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if headers:
                writer.writerow(headers)
            writer.writerows(rows)

        print(f"[OK] {report_name}.csv ({len(rows)} rows)")

    conn.close()


if __name__ == "__main__":
    export_all_sql()