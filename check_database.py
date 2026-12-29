import sqlite3

connection = sqlite3.connect("aoi_database.db")
cursor = connection.cursor()

cursor.execute("""
    SELECT id, timestamp, status, defect_count,
           inference_time_ms, image_path
    FROM inspections
""")

records = cursor.fetchall()

print("\n========== INSPECTION HISTORY ==========")

for record in records:
    print("\nInspection ID:", record[0])
    print("Timestamp:", record[1])
    print("Status:", record[2])
    print("Defect count:", record[3])
    print("Inference time:", record[4], "ms")
    print("Image path:", record[5])

connection.close()