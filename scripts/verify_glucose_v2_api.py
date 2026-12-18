"""Real-image regression checks for v2 rejection reasons, units and decimals."""
import argparse
import json
from pathlib import Path
from urllib.parse import urlencode

from verify_glucose_api import request


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--photo-dir", type=Path, required=True)
    p.add_argument("--url", default="http://127.0.0.1:8766")
    p.add_argument("--output", type=Path, default=Path("reports/glucose_v2_api_verification.json"))
    args = p.parse_args()
    status, body = request(args.url + "/health")
    health = json.loads(body)
    assert status == 200 and health["pipeline_version"] == 2
    cases = [
        ("OIP-C (2).webp", "mmol/L", "7.0", "candidate_needs_review"),
        ("OIP-C (1).webp", "mg/dL", "118", "candidate_needs_review"),
        ("OIP-C (4).webp", "mmol/L", None, "multiple_devices"),
        ("1922.jpg_wh860.jpg", "mg/dL", "122", "candidate_needs_review"),
        ("1922.jpg_wh860.jpg", "mmol/L", None, "out_of_range"),
        ("v2-59cfb2c8c0eb5c8a9e062b5bd2753800_720w.webp", "mmol/L", "7.9", "candidate_needs_review"),
    ]
    results = []
    for name, unit, expected, expected_status in cases:
        status, body = request(args.url + "/api/glucose/recognize?" + urlencode({"unit": unit}), (args.photo_dir/name).read_bytes())
        result = json.loads(body)
        assert status == 200 and result["reading"] == expected and result["status"] == expected_status, (name, result)
        if expected_status == "multiple_devices":
            assert result["message"] == "Please provide a single device."
        if expected_status == "out_of_range":
            assert result["raw_reading"] == "122"
        results.append({"file": name, "requested_unit": unit, **result})
        print(json.dumps({"file": name, "unit": unit, "reading": result["reading"], "status": result["status"]}, ensure_ascii=False), flush=True)
    bad_status, _ = request(args.url + "/api/glucose/recognize?unit=invalid", b"not an image")
    assert bad_status == 400
    args.output.write_text(json.dumps({"health": health, "passed": len(cases), "invalid_unit_http_status": bad_status,
                                     "cases": results}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
