import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCKED_RESULTS = ROOT / "results" / "locked_runA"
MANIFEST_PATH = ROOT / "tables" / "dashboard_sync_manifest.json"
LOCKED_MANIFEST_PATH = LOCKED_RESULTS / "manifest.json"
AUDIT_PATHS = (
    ROOT / "audit" / "status_LOCKED_RunA.json",
    ROOT / "audit" / "audit_status.json",
    LOCKED_RESULTS / "status_LOCKED_RunA.json",
    LOCKED_RESULTS / "audit_status.json",
)
PREDICTION_PATHS = (
    ROOT / "phase_C_results" / "05_test_predictions.csv",
    LOCKED_RESULTS / "05_test_predictions.csv",
)
EXPECTED_SHA256 = (
    "bddac7af62da37181beec91bd8ef056ff9e641a3158fb587887d3569a07b9805"
)


def verify_manifest_exports(manifest_path, results_csv_only=False):
    if not manifest_path.is_file():
        return 0
    with manifest_path.open(encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        raise ValueError(f"{manifest_path.name} is malformed.")
    checked = 0
    for item in manifest.get("files", []):
        destination = item.get("destination", "").replace("\\", "/")
        if results_csv_only and (
            not destination.startswith("results/") or not destination.endswith(".csv")
        ):
            continue
        path = ROOT.joinpath(*destination.split("/"))
        try:
            path.resolve().relative_to(ROOT.resolve())
        except ValueError as error:
            raise ValueError(f"Manifest path escapes the repository: {destination}") from error
        if not path.is_file():
            raise FileNotFoundError(f"Manifest export is missing: {destination}")
        contents = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        digest = hashlib.sha256(contents).hexdigest()
        if digest != item.get("sha256"):
            raise ValueError(f"Manifest hash mismatch: {destination}")
        checked += 1
    return checked


def main():
    sync_count = verify_manifest_exports(MANIFEST_PATH, results_csv_only=True)
    if sync_count:
        print(f"Synchronization-manifest CSV exports verified: {sync_count}")
    locked_count = verify_manifest_exports(LOCKED_MANIFEST_PATH)
    if locked_count:
        print(f"Locked Run A bundle files verified: {locked_count}")
    audit_path = next((path for path in AUDIT_PATHS if path.is_file()), None)
    audit_verified = False
    if audit_path is not None:
        with audit_path.open(encoding="utf-8") as audit_file:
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
        audit_verified = True
        print("Run A audit status: verified")
    else:
        print("Run A audit status is absent; prediction checksum is not attested.")

    predictions_path = next(
        (path for path in PREDICTION_PATHS if path.is_file()), None
    )
    if predictions_path is not None:
        digest = hashlib.sha256(predictions_path.read_bytes()).hexdigest()
        if digest != EXPECTED_SHA256:
            raise ValueError("Run A prediction CSV SHA-256 does not match.")
        print("Run A prediction CSV SHA-256: verified")
    else:
        if audit_verified:
            print(
                "Raw prediction CSV is not bundled; its expected SHA-256 is "
                "attested by the Run A audit status."
            )
        else:
            print("Run A prediction CSV is absent and its checksum is not attested.")


if __name__ == "__main__":
    main()
