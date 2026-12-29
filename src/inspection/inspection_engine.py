from datetime import datetime


class InspectionEngine:

    def __init__(self):

        self.total_inspections = 0
        self.pass_count = 0
        self.fail_count = 0
        self.error_count = 0

    def inspect(
        self,
        detection_result,
        image_validation,
        pcb_validation
    ):

        self.total_inspections += 1

        # Check image quality
        if not image_validation.get("valid", False):

            return self._error_result(
                "Image validation failed: "
                + image_validation.get("message", "Unknown error")
            )

        # Check PCB candidate
        if not pcb_validation.get("candidate_found", False):

            return self._error_result(
                "PCB presence validation failed: "
                + pcb_validation.get("message", "No candidate found")
            )

        # Check detection result
        if not isinstance(detection_result, dict):

            return self._error_result(
                "Invalid detection result."
            )

        detections = detection_result.get("detections")

        inference_time = detection_result.get(
            "inference_time_ms"
        )

        if not isinstance(detections, list):

            return self._error_result(
                "Invalid detection list."
            )

        if not isinstance(inference_time, (int, float)):

            return self._error_result(
                "Invalid inference time."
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
                inference_time,
                2
            )
        }

    def _error_result(self, message):

        self.error_count += 1

        return {
            "inspection_id": self.total_inspections,
            "timestamp": datetime.now().isoformat(),
            "status": "ERROR",
            "defect_count": 0,
            "defects": [],
            "inference_time_ms": 0,
            "message": message
        }