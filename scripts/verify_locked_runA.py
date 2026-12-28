import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "audit" / "status_LOCKED_RunA.json"
PREDICTIONS_PATH = ROOT / "phase_C_results" / "05_test_predictions.csv"
EXPECTED_SHA256 = (
    "bddac7af62da37181beec91bd8ef056ff9e641a3158fb587887d3569a07b9805"
)


def main():
    if AUDIT_PATH.is_file():
        with AUDIT_PATH.open(encoding="utf-8") as audit_file:
            audit = json.load(audit_file)
        if not isinstance(audit, dict):
            raise ValueError("Run A audit status must be a JSON object.")
        if audit.get("prediction_sha256_verified") is not True:
            raise ValueError(
                "Run A audit must set prediction_sha256_verified to true."
            )
        recorded_sha256 = audit.get("prediction_sha256")
        if recorded_sha256 is not None and recorded_sha256 != EXPECTED_SHA256:
            raise ValueError("Run A audit records an unexpected prediction hash.")
        print("Run A audit status: verified")
    else:
        print("Run A audit status is absent; the app will use locked constants.")

    if PREDICTIONS_PATH.is_file():
        digest = hashlib.sha256(PREDICTIONS_PATH.read_bytes()).hexdigest()
        if digest != EXPECTED_SHA256:
            raise ValueError("Run A prediction CSV SHA-256 does not match.")
        print("Run A prediction CSV SHA-256: verified")
    else:
        print("Run A prediction CSV is absent; no CSV checksum is claimed.")


if __name__ == "__main__":
    main()
