from src.inspection.inspection_engine import InspectionEngine


def main():

    engine = InspectionEngine()

    # Test 1: No detected defects
    result_1 = engine.inspect({
        "detections": [],
        "inference_time_ms": 150.5
    })

    # Test 2: One detected defect
    result_2 = engine.inspect({
        "detections": [
            {
                "class_id": 0,
                "class_name": "Short_circuit",
                "confidence": 0.91,
                "coordinates": [100, 120, 200, 220]
            }
        ],
        "inference_time_ms": 180.2
    })

    # Test 3: Invalid detection result
    result_3 = engine.inspect({
        "inference_time_ms": 100
    })

    results = [result_1, result_2, result_3]

    for result in results:

        print("\n========== INSPECTION RESULT ==========")

        for key, value in result.items():

            print(f"{key}: {value}")

    print("\n========== INSPECTION STATISTICS ==========")

    print("Total:", engine.total_inspections)
    print("PASS:", engine.pass_count)
    print("FAIL:", engine.fail_count)
    print("ERROR:", engine.error_count)


if __name__ == "__main__":
    main()