import sqlite3
import json
from pathlib import Path


class Database:

    def __init__(self, database_path="aoi_database.db"):
        self.database_path = Path(database_path)
        self.create_table()

    def connect(self):
        return sqlite3.connect(self.database_path)

    def create_table(self):

        connection = self.connect()

        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                status TEXT NOT NULL,
                defect_count INTEGER DEFAULT 0,
                defects TEXT,
                inference_time_ms REAL,
                image_path TEXT
            )
        """)

        connection.commit()
        connection.close()

        print("Database initialized successfully.")

    def save_inspection(self, inspection_result, image_path):

        connection = self.connect()

        cursor = connection.cursor()

        defects_json = json.dumps(
            inspection_result.get("defects", [])
        )

        cursor.execute("""
            INSERT INTO inspections (
                timestamp,
                status,
                defect_count,
                defects,
                inference_time_ms,
                image_path
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            inspection_result.get("timestamp"),
            inspection_result.get("status"),
            inspection_result.get("defect_count", 0),
            defects_json,
            inspection_result.get("inference_time_ms", 0),
            str(image_path)
        ))

        connection.commit()

        inspection_id = cursor.lastrowid

        connection.close()

        print(f"Inspection saved to database. ID: {inspection_id}")

        return inspection_id