
import sqlite3
from pathlib import Path
from datetime import datetime

# Database location
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "truthlens.db"


# ==========================================
# 1. CONNECT TO DATABASE
# ==========================================

def get_connection():

    conn = sqlite3.connect(DB_PATH)

    return conn


# ==========================================
# 2. CREATE DATABASE TABLE
# ==========================================

def create_table():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            news_text TEXT NOT NULL,

            prediction TEXT NOT NULL,

            fake_probability REAL,

            real_probability REAL,

            confidence REAL,

            prediction_date TEXT

        )
    """)

    conn.commit()

    conn.close()


# ==========================================
# 3. SAVE PREDICTION
# ==========================================

def save_prediction(
    news_text,
    prediction,
    fake_probability,
    real_probability,
    confidence
):

    conn = get_connection()

    cursor = conn.cursor()

    current_time = datetime.now().strftime(
        "%d-%m-%Y %H:%M:%S"
    )

    cursor.execute("""
        INSERT INTO prediction_history
        (
            news_text,
            prediction,
            fake_probability,
            real_probability,
            confidence,
            prediction_date
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        news_text,
        prediction,
        fake_probability,
        real_probability,
        confidence,
        current_time
    ))

    conn.commit()

    conn.close()


# ==========================================
# 4. FETCH PREDICTION HISTORY
# ==========================================

def get_history():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT *
        FROM prediction_history
        ORDER BY id DESC
    """)

    records = cursor.fetchall()

    conn.close()

    return records


# ==========================================
# 5. DELETE PREDICTION HISTORY
# ==========================================

def clear_history():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM prediction_history"
    )

    conn.commit()

    conn.close()


# ==========================================
# 6. COUNT TOTAL PREDICTIONS
# ==========================================

def get_total_predictions():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("""
        SELECT COUNT(*)
        FROM prediction_history
    """)

    total = cursor.fetchone()[0]

    conn.close()

    return total


# Create table automatically
create_table()
