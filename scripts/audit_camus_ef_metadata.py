import csv
import math
from pathlib import Path

from cv_pipeline.camus_adapter import CAMUS_ROOT
from cv_pipeline.camus_metadata import read_camus_info
from cv_pipeline.camus_splits import load_split_patient_ids


OUTPUT_DIR = Path("outputs/audits/camus_ef_metadata")
CSV_PATH = OUTPUT_DIR / "camus_ef_metadata_audit.csv"
SUMMARY_PATH = OUTPUT_DIR / "camus_ef_metadata_audit_summary.txt"

FIELDS = ("EF", "ED", "ES", "NbFrame", "Sex", "Age", "ImageQuality")
VIEWS = ("2CH", "4CH")


def parse_number(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def parse_integer(value):
    number = parse_number(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def audit_view(patient_id, view):
    errors = []
    try:
        info = read_camus_info(patient_id, view, CAMUS_ROOT)
    except (FileNotFoundError, ValueError) as exc:
        return {}, {
            "errors": [f"{view}: {type(exc).__name__}: {exc}"],
            "ef_valid": False,
            "frames_valid": False,
        }

    for field in FIELDS:
        if not info.get(field, "").strip():
            errors.append(f"{view}: missing or empty {field}")

    ef = parse_number(info.get("EF"))
    ef_valid = ef is not None and 0 <= ef <= 100
    if info.get("EF", "").strip() and not ef_valid:
        errors.append(f"{view}: EF is not a valid number in [0, 100]")

    age = parse_number(info.get("Age"))
    if info.get("Age", "").strip() and (age is None or age < 0):
        errors.append(f"{view}: Age is not a valid non-negative number")

    nb_frames = parse_integer(info.get("NbFrame"))
    if nb_frames is None or nb_frames <= 0:
        errors.append(f"{view}: NbFrame must be a positive integer")

    frame_values = {}
    for phase in ("ED", "ES"):
        frame = parse_integer(info.get(phase))
        frame_values[phase] = frame
        if frame is None:
            errors.append(f"{view}: {phase} must be a positive integer")
        elif nb_frames is not None and not (1 <= frame <= nb_frames):
            errors.append(
                f"{view}: {phase} frame {frame} outside 1..{nb_frames}"
            )

    frames_valid = (
        nb_frames is not None
        and nb_frames > 0
        and all(
            frame_values[p] is not None
            and 1 <= frame_values[p] <= nb_frames
            for p in ("ED", "ES")
        )
    )

    return info, {
        "errors": errors,
        "ef_valid": ef_valid,
        "frames_valid": frames_valid,
    }


def compare_values(a, b, numeric=False):
    if a is None or b is None or a == "" or b == "":
        return ""
    if numeric:
        left, right = parse_number(a), parse_number(b)
        if left is None or right is None:
            return ""
        return math.isclose(left, right, rel_tol=0, abs_tol=1e-9)
    return a == b


def main():
    split_ids = load_split_patient_ids()
    patient_to_split = {
        patient_id: split
        for split, patients in split_ids.items()
        for patient_id in patients
    }
    listed_ids = set(patient_to_split)

    disk_ids = {
        path.name for path in Path(CAMUS_ROOT).glob("patient*")
        if path.is_dir()
    }

    rows = []
    for patient_id in sorted(listed_ids):
        info_by_view = {}
        status_by_view = {}
        errors = []

        for view in VIEWS:
            info, status = audit_view(patient_id, view)
            info_by_view[view] = info
            status_by_view[view] = status
            errors.extend(status["errors"])

        a, b = info_by_view["2CH"], info_by_view["4CH"]
        sa, sb = status_by_view["2CH"], status_by_view["4CH"]

        ef_match = compare_values(a.get("EF"), b.get("EF"), numeric=True)
        sex_match = compare_values(a.get("Sex"), b.get("Sex"))
        age_match = compare_values(a.get("Age"), b.get("Age"), numeric=True)

        for name, result in (
            ("EF", ef_match),
            ("Sex", sex_match),
            ("Age", age_match),
        ):
            if result is False:
                errors.append(f"2CH/4CH {name} mismatch")

        row = {
            "patient_id": patient_id,
            "split": patient_to_split[patient_id],
        }

        for view in VIEWS:
            for field in FIELDS:
                row[f"{field.lower()}_{view.lower()}"] = (
                    info_by_view[view].get(field, "")
                )

        row.update({
            "ef_2ch_valid": sa["ef_valid"],
            "ef_4ch_valid": sb["ef_valid"],
            "ef_views_match": ef_match,
            "ed_es_frames_valid_2ch": sa["frames_valid"],
            "ed_es_frames_valid_4ch": sb["frames_valid"],
            "sex_views_match": sex_match,
            "age_views_match": age_match,
            "image_quality_comparison": "view-specific; not compared",
            "metadata_errors": " | ".join(errors),
        })
        rows.append(row)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    columns = list(rows[0].keys()) if rows else ["patient_id", "split"]
    with CSV_PATH.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "CAMUS EF metadata audit",
        "=" * 32,
        f"CAMUS root: {CAMUS_ROOT}",
        f"Official split patients: {len(listed_ids)}",
        f"Patient directories: {len(disk_ids)}",
        f"Split IDs missing directories: {len(listed_ids - disk_ids)}",
        f"Directories absent from splits: {len(disk_ids - listed_ids)}",
        "",
        "Split summary",
        "-" * 32,
    ]

    for split in ("train", "validation", "test"):
        subset = [r for r in rows if r["split"] == split]
        lines.append(f"{split}: {len(subset)} patients")
        lines.append(
            "  Both EF values valid: "
            f"{sum(r['ef_2ch_valid'] and r['ef_4ch_valid'] for r in subset)}"
        )
        lines.append(
            "  EF values match: "
            f"{sum(r['ef_views_match'] is True for r in subset)}"
        )
        lines.append(
            "  EF mismatches: "
            f"{sum(r['ef_views_match'] is False for r in subset)}"
        )
        lines.append(
            "  Both views have valid ED/ES frames: "
            f"{sum(r['ed_es_frames_valid_2ch'] and r['ed_es_frames_valid_4ch'] for r in subset)}"
        )
        lines.append(
            "  Patients with metadata errors: "
            f"{sum(bool(r['metadata_errors']) for r in subset)}"
        )

    error_patients = sum(bool(r["metadata_errors"]) for r in rows)
    lines.extend([
        "",
        "Overall summary",
        "-" * 32,
        f"Patients audited: {len(rows)}",
        f"Patients with metadata errors: {error_patients}",
        f"Patients with matching Sex: {sum(r['sex_views_match'] is True for r in rows)}",
        f"Patients with matching Age: {sum(r['age_views_match'] is True for r in rows)}",
        "ImageQuality: retained separately for 2CH and 4CH; not compared across views",
        "",
        f"CSV: {CSV_PATH}",
        f"Summary: {SUMMARY_PATH}",
    ])

    passed = (
        listed_ids == disk_ids
        and error_patients == 0
        and len(rows) == len(listed_ids)
    )
    lines.extend(["", f"RESULT: {'PASS' if passed else 'REVIEW REQUIRED'}"])

    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
