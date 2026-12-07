import os
import sqlite3
import sys

# Locate database next to this script or in the project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "auction_analytics.db")
if not os.path.exists(DB_PATH):
    DB_PATH = "auction_analytics.db"


def run_checks(db_path: str) -> bool:
    if not os.path.exists(db_path):
        print(f"[FAIL] Database not found at: {db_path}")
        return False

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    checks = []

    # 1. Ensure the table is not empty
    cursor.execute("SELECT COUNT(*) FROM user_events")
    total_rows = cursor.fetchone()[0]
    checks.append(("Table has events (> 0 rows)", total_rows > 0, f"rows={total_rows}"))

    # 2. Check for NULLs in required core fields
    cursor.execute("""
        SELECT COUNT(*) FROM user_events
        WHERE event_id IS NULL OR session_id IS NULL
           OR event_name IS NULL OR timestamp IS NULL
    """)
    null_core = cursor.fetchone()[0]
    checks.append(("No NULLs in core columns", null_core == 0, f"bad_rows={null_core}"))

    # 3. Allow only expected event names
    cursor.execute("""
        SELECT COUNT(*) FROM user_events
        WHERE event_name NOT IN (
            'item_created', 'item_viewed', 'bid_placed',
            'auction_won', 'search_performed'
        )
    """)
    unknown_events = cursor.fetchone()[0]
    checks.append(("Only valid event_name values", unknown_events == 0, f"unknown={unknown_events}"))

    # 4. Validate positive amounts and AMD currency on monetary events
    cursor.execute("""
        SELECT COUNT(*) FROM user_events
        WHERE event_name IN ('item_created', 'bid_placed', 'auction_won')
          AND (bid_amount IS NULL OR bid_amount <= 0 OR currency != 'AMD')
    """)
    bad_prices = cursor.fetchone()[0]
    checks.append(("Positive bid_amount and AMD currency", bad_prices == 0, f"bad_rows={bad_prices}"))

    # 5. Ensure winning price is never below starting price
    cursor.execute("""
        SELECT COUNT(*)
        FROM user_events w
        JOIN user_events c
          ON w.auction_id = c.auction_id
         AND c.event_name = 'item_created'
        WHERE w.event_name = 'auction_won'
          AND w.bid_amount < c.bid_amount
    """)
    underpriced_wins = cursor.fetchone()[0]
    checks.append(("Won price >= starting price", underpriced_wins == 0, f"violations={underpriced_wins}"))

    # 6. Prevent sellers from bidding on their own listings
    cursor.execute("""
        SELECT COUNT(*)
        FROM user_events b
        JOIN user_events c
          ON b.auction_id = c.auction_id
         AND c.event_name = 'item_created'
        WHERE b.event_name = 'bid_placed'
          AND b.user_id = c.user_id
    """)
    self_bids = cursor.fetchone()[0]
    checks.append(("Seller never bids on own item", self_bids == 0, f"violations={self_bids}"))

    conn.close()

    all_passed = True
    print(f"Running data quality checks on: {db_path}\n")
    for name, passed, details in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name} ({details})")
        if not passed:
            all_passed = False

    return all_passed


if __name__ == "__main__":
    sys.exit(0 if run_checks(DB_PATH) else 1)