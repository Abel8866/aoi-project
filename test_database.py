from src.database.database import Database

db = Database()

sample_result = {
    "timestamp": "2026-12-29T10:30:00",
    "status": "FAIL",
    "defect_count": 1,
    "defects": [
        {
            "class_id": 0,
            "class_name": "Short_circuit",
            "confidence": 0.91,
            "coordinates": [100, 120, 200, 220]
        }
    ],
    "inference_time_ms": 65.4
}

db.save_inspection(
    sample_result,
    "captured_images/test_pcb.jpg"
)

print("Database test completed.")