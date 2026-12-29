from datetime import datetime


class InspectionEngine:

    def __init__(self):

        self.total_inspections = 0
        self.pass_count = 0
        self.fail_count = 0
        self.error_count = 0

    def inspect(self, detection_result):

        self.total_inspections += 1

        if not isinstance(detection_result, dict):
            return self._error_result(
                "Invalid detection result format."
            )

        detections = detection_result.get("detections")

        inference_time = detection_result.get(
            "inference_time_ms"
        )

        if not isinstance(detections, list):
            return self._error_result(
                "Detection list is missing or invalid."
            )

        if not isinstance(inference_time, (int, float)):
            return self._error_result(
                "Inference time is missing or invalid."
            )

        if inference_time < 0:
            return self._error_result(
                "Invalid inference time."
            )

        defect_count = len(detections)

        if defect_count > 0:

            status = "FAIL"
            self.fail_count += 1

        else:

            status = "PASS"
            self.pass_count += 1

        return {
            "inspection_id": self.total_inspections,
            "timestamp": datetime.now().isoformat(),
            "status": status,
            "defect_count": defect_count,
            "defects": detections,
            "inference_time_ms": round(
                inference_time, 2
            )
        }

    def _error_result(self, message):

        self.error_count += 1

        return {
            "inspection_id": self.total_inspections,
            "timestamp": datetime.now().isoformat(),
            "status": "ERROR",
            "message": message
        }