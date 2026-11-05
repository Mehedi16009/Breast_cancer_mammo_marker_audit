#!/usr/bin/env python3
"""Validate Stage 1 mappings, resolve image-level labels, and freeze patient splits."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image


CASE_FILES = (
    "mass_case_description_train_set.csv",
    "mass_case_description_test_set.csv",
    "calc_case_description_train_set.csv",
    "calc_case_description_test_set.csv",
)
PATHOLOGY_TO_BINARY = {
    "MALIGNANT": 1,
    "BENIGN": 0,
    "BENIGN_WITHOUT_CALLBACK": 0,
}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return reader.fieldnames or [], rows


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def path_parts(value: str) -> list[str]:
    return [part for part in str(value or "").strip().replace("\\", "/").split("/") if part]


def normalized_label(value: str) -> str:
    return str(value or "").strip().upper().replace(" ", "_")


def source_signature(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(str(row.get(key, "")).strip() for key in (
        "source_csv", "participant_id", "pathology", "laterality", "view", "case_image_path"
    ))


def row_signature_from_source(source_csv: str, row: dict[str, str], fields: dict[str, str | None]) -> tuple[str, ...]:
    return (
        source_csv,
        str(row.get(fields["participant_id"] or "", "")).strip(),
        normalized_label(row.get(fields["pathology"] or "", "")),
        str(row.get(fields["laterality"] or "", "")).strip().upper(),
        str(row.get(fields["view"] or "", "")).strip().upper(),
        str(row.get(fields["image_path"] or "", "")).strip(),
    )


def validate_prior_manifest(
    prior_path: Path | None,
    expected_rows: list[dict[str, Any]],
    data_root: Path,
) -> tuple[bool, str, list[dict[str, Any]]]:
    if prior_path is None or not prior_path.is_file():
        return False, "No prior Stage 1 manifest was supplied or it was not found.", []

    required = {
        "source_csv", "participant_id", "pathology", "laterality", "view",
        "case_image_path", "study_instance_uid", "series_instance_uid",
        "jpeg_path", "mapping_status",
    }
    try:
        columns, prior_rows = read_csv(prior_path)
    except Exception as exc:
        return False, f"Could not read prior manifest: {type(exc).__name__}: {exc}", []
    if not required.issubset(columns):
        return False, f"Prior manifest is missing columns: {sorted(required - set(columns))}", []
    if len(prior_rows) != len(expected_rows):
        return False, f"Prior rows={len(prior_rows)} but current case-description rows={len(expected_rows)}.", []

    expected_counts = Counter(source_signature(row) for row in expected_rows)
    prior_counts = Counter(source_signature(row) for row in prior_rows)
    if expected_counts != prior_counts:
        return False, "Prior manifest source fields or row multiplicities differ from current CSVs.", []

    def mapping_signature(row: dict[str, Any]) -> tuple[str, ...]:
        return source_signature(row) + tuple(str(row.get(key, "")).strip().replace("\\", "/") for key in (
            "study_instance_uid", "series_instance_uid", "jpeg_path"
        ))

    expected_mappings = Counter(mapping_signature(row) for row in expected_rows)
    prior_mappings = Counter(mapping_signature(row) for row in prior_rows)
    if expected_mappings != prior_mappings:
        return False, "Prior Study/Series-to-JPEG mapping differs from the current dicom_info crosswalk.", []

    for row in prior_rows:
        if row.get("mapping_status", "") != "mapped":
            return False, "Prior manifest contains non-mapped records.", []
        image_path = data_root / row["jpeg_path"]
        if not image_path.is_file():
            return False, f"Mapped JPEG is missing: {row['jpeg_path']}", []
    return True, "Prior source rows, mappings, and JPEG paths match current files.", prior_rows


def stratified_participant_validation_split(
    participant_labels: dict[str, int], fraction: float, seed: int
) -> set[str]:
    rng = random.Random(seed)
    validation_ids: set[str] = set()
    for label in sorted(set(participant_labels.values())):
        ids = sorted(pid for pid, value in participant_labels.items() if value == label)
        rng.shuffle(ids)
        if len(ids) < 2:
            continue
        n_val = max(1, round(len(ids) * fraction))
        n_val = min(n_val, len(ids) - 1)
        validation_ids.update(ids[:n_val])
    if not validation_ids:
        raise RuntimeError("Could not create a participant-disjoint validation split.")
    return validation_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prior-manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/stage1"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    args = parser.parse_args()
    started = time.monotonic()

    data_root = args.data_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    csv_dir = data_root / "csv"
    jpeg_dir = data_root / "jpeg"
    if not data_root.is_dir() or not csv_dir.is_dir() or not jpeg_dir.is_dir():
        raise FileNotFoundError(
            f"Expected data-root/csv and data-root/jpeg under {data_root}; input remains read-only."
        )
    if data_root == output_dir or data_root in output_dir.parents:
        raise ValueError("Output directory must be outside the read-only dataset root.")

    missing = [name for name in CASE_FILES if not (csv_dir / name).is_file()]
    dicom_path = csv_dir / "dicom_info.csv"
    if missing or not dicom_path.is_file():
        raise FileNotFoundError(f"Missing case CSVs={missing}; dicom_info.csv exists={dicom_path.is_file()}.")

    case_rows: list[dict[str, Any]] = []
    schema: dict[str, dict[str, Any]] = {}
    field_aliases = {
        "participant_id": ("patient_id", "participant_id", "subject_id"),
        "pathology": ("pathology", "diagnosis", "label"),
        "laterality": ("left or right breast", "laterality", "side"),
        "view": ("image view", "view"),
        "image_path": ("image file path", "image_path", "source_image_path"),
        "abnormality_id": ("abnormality id", "abnormality_id"),
    }
    for filename in CASE_FILES:
        path = csv_dir / filename
        columns, rows = read_csv(path)
        normalized_columns = {"".join(ch.lower() for ch in col if ch.isalnum()): col for col in columns}
        fields = {}
        for key, aliases in field_aliases.items():
            fields[key] = next((normalized_columns.get("".join(ch.lower() for ch in alias if ch.isalnum()))
                                for alias in aliases
                                if "".join(ch.lower() for ch in alias if ch.isalnum()) in normalized_columns), None)
        missing_fields = [key for key in ("participant_id", "pathology", "laterality", "view", "image_path") if not fields[key]]
        if missing_fields:
            raise ValueError(f"{filename} is missing required fields {missing_fields}; observed={columns}")
        schema[filename] = {"rows": len(rows), "columns": columns, "fields": fields}
        for index, row in enumerate(rows, start=2):
            record = {
                "source_csv": filename,
                "source_split": "train" if "_train_" in filename else "test",
                "lesion_group": "mass" if filename.startswith("mass_") else "calc",
                "source_row": index,
                "participant_id": str(row.get(fields["participant_id"], "")).strip(),
                "pathology": normalized_label(row.get(fields["pathology"], "")),
                "laterality": str(row.get(fields["laterality"], "")).strip().upper(),
                "view": str(row.get(fields["view"], "")).strip().upper(),
                "abnormality_id": str(row.get(fields["abnormality_id"], "")).strip() if fields["abnormality_id"] else "",
                "case_image_path": str(row.get(fields["image_path"], "")).strip(),
            }
            if record["pathology"] not in PATHOLOGY_TO_BINARY:
                raise ValueError(f"Unknown pathology {record['pathology']!r} at {filename}:{index}.")
            case_rows.append(record)

    dicom_columns, dicom_rows = read_csv(dicom_path)
    dicom_index: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    study_values, series_values = set(), set()
    for row in dicom_rows:
        study = str(row.get("StudyInstanceUID", "")).strip()
        series = str(row.get("SeriesInstanceUID", "")).strip()
        study_values.add(study)
        series_values.add(series)
        dicom_index[(study, series)].append(row)

    rebuilt_rows = []
    for record in case_rows:
        parts = path_parts(record["case_image_path"])
        study_hits = [part for part in parts if part in study_values]
        series_hits = [part for part in parts if part in series_values]
        if len(study_hits) != 1 or len(series_hits) != 1:
            raise ValueError(f"Could not identify one Study/Series UID pair for {record['case_image_path']}")
        candidates = dicom_index.get((study_hits[0], series_hits[0]), [])
        if len(candidates) != 1:
            raise ValueError(f"Study/Series UID pair has {len(candidates)} dicom_info matches for {record['case_image_path']}")
        metadata = candidates[0]
        metadata_path = str(metadata.get("image_path", "")).strip().replace("\\", "/")
        metadata_parts = path_parts(metadata_path)
        jpeg_suffix_index = next((i for i, part in enumerate(metadata_parts) if part.lower() == "jpeg"), None)
        if jpeg_suffix_index is None:
            raise ValueError(f"dicom_info image_path has no jpeg/ component: {metadata_path}")
        relative_jpeg = Path(*metadata_parts[jpeg_suffix_index:]).as_posix()
        actual_jpeg = data_root / relative_jpeg
        if not actual_jpeg.is_file():
            raise FileNotFoundError(f"Mapped JPEG is missing: {actual_jpeg}")
        rebuilt_rows.append({
            **record,
            "study_instance_uid": study_hits[0],
            "series_instance_uid": series_hits[0],
            "dicom_image_path": metadata_path,
            "series_description": str(metadata.get("SeriesDescription", "")).strip(),
            "jpeg_path": relative_jpeg,
            "mapping_status": "mapped",
        })

    prior_valid, prior_reason, prior_rows = validate_prior_manifest(args.prior_manifest, rebuilt_rows, data_root)
    mapping_rows = rebuilt_rows
    if prior_valid:
        # The prior manifest is reused only after row multiplicities and paths validate.
        # Rebuilt metadata enriches it with the original abnormality IDs and verified series descriptions.
        prior_counter = Counter(source_signature(row) for row in prior_rows)
        rebuilt_counter = Counter(source_signature(row) for row in rebuilt_rows)
        if prior_counter != rebuilt_counter:
            prior_valid = False
            prior_reason = "Prior manifest signature check failed after re-reading current CSVs."
        else:
            prior_by_signature: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
            for prior_row in prior_rows:
                prior_by_signature[source_signature(prior_row)].append(prior_row)
            # Use the validated prior crosswalk values while retaining freshly read case and DICOM fields.
            for rebuilt_row in rebuilt_rows:
                matched = prior_by_signature[source_signature(rebuilt_row)].pop()
                for key in ("study_instance_uid", "series_instance_uid", "dicom_image_path", "jpeg_path", "mapping_status"):
                    if key in matched:
                        rebuilt_row[key] = matched[key]

    # Source-level audit: exact lesion rows, repeated image rows, and image-label conflicts.
    source_full_signatures = Counter()
    for filename in CASE_FILES:
        _, rows = read_csv(csv_dir / filename)
        for row in rows:
            source_full_signatures[tuple(sorted((str(k), str(v).strip()) for k, v in row.items()))] += 1
    exact_duplicate_lesion_rows = sum(count - 1 for count in source_full_signatures.values() if count > 1)

    rows_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in mapping_rows:
        rows_by_image[row["jpeg_path"]].append(row)
    rows_by_participant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in mapping_rows:
        rows_by_participant[row["participant_id"]].append(row)

    train_participants = {row["participant_id"] for row in mapping_rows if row["source_split"] == "train"}
    test_participants = {row["participant_id"] for row in mapping_rows if row["source_split"] == "test"}
    official_test_participants = test_participants
    overlap_participants = train_participants & test_participants

    # Build image-level rows. For overlapping participants, only their official test source rows
    # are eligible for test; all their development-side rows are excluded.
    image_rows: list[dict[str, Any]] = []
    for jpeg_path, all_records in sorted(rows_by_image.items()):
        pids = {row["participant_id"] for row in all_records}
        if len(pids) != 1:
            raise RuntimeError(f"One JPEG maps to multiple canonical participants: {jpeg_path}: {sorted(pids)}")
        participant = next(iter(pids))
        test_records = [row for row in all_records if row["source_split"] == "test"]
        if participant in official_test_participants:
            if not test_records:
                selected_records = []
                split = "excluded_overlap_train_only"
            else:
                selected_records = test_records
                split = "test"
        else:
            selected_records = [row for row in all_records if row["source_split"] == "train"]
            split = "development"

        if not selected_records:
            image_rows.append({
                "jpeg_path": jpeg_path, "participant_id": participant,
                "source_csvs": ";".join(sorted({row["source_csv"] for row in all_records})),
                "source_splits": ";".join(sorted({row["source_split"] for row in all_records})),
                "source_record_count": len(all_records), "selected_record_count": 0,
                "pathology_values": "", "binary_label": "", "label_conflict": False,
                "laterality": ";".join(sorted({row["laterality"] for row in all_records})),
                "view": ";".join(sorted({row["view"] for row in all_records})),
                "series_description": ";".join(sorted({row["series_description"] for row in all_records})),
                "split": split, "split_reason": "train rows excluded because participant appears in official test",
                "analysis_eligible": False,
            })
            continue

        pathologies = sorted({row["pathology"] for row in selected_records})
        binary_values = {PATHOLOGY_TO_BINARY[value] for value in pathologies}
        binary_label = int(any(value == 1 for value in binary_values))
        image_rows.append({
            "jpeg_path": jpeg_path,
            "participant_id": participant,
            "source_csvs": ";".join(sorted({row["source_csv"] for row in selected_records})),
            "source_splits": ";".join(sorted({row["source_split"] for row in selected_records})),
            "source_record_count": len(all_records),
            "selected_record_count": len(selected_records),
            "pathology_values": ";".join(pathologies),
            "binary_label": binary_label,
            "label_conflict": len(binary_values) > 1,
            "laterality": ";".join(sorted({row["laterality"] for row in selected_records})),
            "view": ";".join(sorted({row["view"] for row in selected_records})),
            "series_description": ";".join(sorted({row["series_description"] for row in selected_records})),
            "split": split,
            "split_reason": "official test record only" if split == "test" else "official train participant",
            "analysis_eligible": True,
        })

    development_rows = [row for row in image_rows if row["split"] == "development"]
    participant_labels = {}
    for row in development_rows:
        pid = row["participant_id"]
        participant_labels[pid] = max(participant_labels.get(pid, 0), int(row["binary_label"]))
    validation_participants = stratified_participant_validation_split(
        participant_labels, args.validation_fraction, args.seed
    )
    for row in image_rows:
        if row["split"] == "development":
            row["split"] = "val" if row["participant_id"] in validation_participants else "train"
            row["split_reason"] = "seeded patient-level stratified validation split"

    split_participants = {
        split: {row["participant_id"] for row in image_rows if row["split"] == split and row["analysis_eligible"]}
        for split in ("train", "val", "test")
    }
    overlaps = {
        "train_val": sorted(split_participants["train"] & split_participants["val"]),
        "train_test": sorted(split_participants["train"] & split_participants["test"]),
        "val_test": sorted(split_participants["val"] & split_participants["test"]),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Patient-disjoint split check failed: {overlaps}")

    split_counts = {}
    for split in ("train", "val", "test", "excluded_overlap_train_only"):
        selected = [row for row in image_rows if row["split"] == split]
        split_counts[split] = {
            "images": len(selected),
            "participants": len({row["participant_id"] for row in selected}),
            "malignant": sum(row["binary_label"] == 1 for row in selected if row["binary_label"] != ""),
            "non_malignant": sum(row["binary_label"] == 0 for row in selected if row["binary_label"] != ""),
        }

    description_counts = Counter(row["series_description"] or "<missing>" for row in mapping_rows)
    image_label_conflicts = [row for row in image_rows if row.get("label_conflict")]
    all_source_label_conflicts = []
    for jpeg_path, records in rows_by_image.items():
        all_labels = {PATHOLOGY_TO_BINARY[row["pathology"]] for row in records}
        if len(all_labels) > 1:
            all_source_label_conflicts.append(jpeg_path)
    repeated_image_rows = len(mapping_rows) - len(rows_by_image)

    jpeg_paths = sorted(
        path for path in jpeg_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    )
    mapped_full_image_paths = sorted({data_root / row["jpeg_path"] for row in mapping_rows})
    jpeg_dimension_sample = []
    for path in mapped_full_image_paths[:10]:
        with Image.open(path) as image:
            jpeg_dimension_sample.append({
                "jpeg_path": path.relative_to(data_root).as_posix(),
                "width": image.width,
                "height": image.height,
                "format": image.format,
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    row_columns = list(mapping_rows[0])
    image_columns = list(image_rows[0])
    write_csv(output_dir / "case_row_manifest.csv", mapping_rows, row_columns)
    write_csv(output_dir / "frozen_image_manifest.csv", image_rows, image_columns)

    report = {
        "run_id": "stage1_freeze",
        "data_root": str(data_root),
        "prior_manifest": str(args.prior_manifest.resolve()) if args.prior_manifest else None,
        "prior_manifest_mapping_reused": prior_valid,
        "prior_manifest_validation": prior_reason,
        "resolved_paths": {
            "csv_dir": str(csv_dir), "jpeg_dir": str(jpeg_dir),
            "dicom_info": str(dicom_path), "output_dir": str(output_dir),
        },
        "csv_schema": schema,
        "dicom_info_rows": len(dicom_rows),
        "jpeg_file_count": len(jpeg_paths),
        "jpeg_dimension_sample_scope": "first 10 sorted unique case-description full-image mappings; crop and ROI files are not sampled",
        "jpeg_dimension_sample_first_10_sorted_full_image_paths": jpeg_dimension_sample,
        "case_description_rows": len(mapping_rows),
        "mapped_case_rows": sum(row["mapping_status"] == "mapped" for row in mapping_rows),
        "unique_full_image_paths": len(rows_by_image),
        "series_description_counts_by_case_row": dict(description_counts),
        "exact_duplicate_source_rows": exact_duplicate_lesion_rows,
        "repeated_case_rows_beyond_unique_images": repeated_image_rows,
        "unique_image_label_conflicts_all_source_rows": len(all_source_label_conflicts),
        "unique_image_label_conflicts_after_split_rules": len(image_label_conflicts),
        "label_conflict_examples": [row["jpeg_path"] for row in image_label_conflicts[:10]],
        "label_aggregation_rule": "image positive if any associated selected pathology is MALIGNANT; BENIGN and BENIGN_WITHOUT_CALLBACK are non-malignant",
        "participant_counts": {
            "train_list": len(train_participants), "test_list": len(test_participants),
            "overlap_reserved_for_test": len(overlap_participants),
            "development_after_overlap_exclusion": len(participant_labels),
            "validation": len(validation_participants),
            "train": len(split_participants["train"]),
            "test": len(split_participants["test"]),
        },
        "split_counts": split_counts,
        "split_overlap_checks": overlaps,
        "run_seconds": round(time.monotonic() - started, 3),
        "artifacts": {
            "case_row_manifest": str(output_dir / "case_row_manifest.csv"),
            "frozen_image_manifest": str(output_dir / "frozen_image_manifest.csv"),
            "report": str(output_dir / "stage1_report.json"),
            "split_lock": str(output_dir / "partition_lock.json"),
        },
        "notes": [
            "Images are mapped only from the case-description image file path through the StudyInstanceUID+SeriesInstanceUID pair in dicom_info.csv.",
            "Cropped image file path and ROI mask file path are not used for classification inputs.",
            "For overlapping participant IDs, all train rows are excluded; only official test rows remain eligible for test.",
            "The counts are export and frozen-manifest counts, not a claim of clinical cohort representativeness.",
        ],
    }
    (output_dir / "stage1_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output_dir / "partition_lock.json").write_text(json.dumps({
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "participant_ids_by_split": {key: sorted(value) for key, value in split_participants.items()},
        "overlap_participants_reserved_for_test": sorted(overlap_participants),
        "split_overlap_checks": overlaps,
    }, indent=2), encoding="utf-8")
    (output_dir / "config.json").write_text(json.dumps({
        "data_root": str(data_root), "output_dir": str(output_dir),
        "seed": args.seed, "validation_fraction": args.validation_fraction,
        "label_rule": report["label_aggregation_rule"],
    }, indent=2), encoding="utf-8")

    print("STAGE_1_REPORT")
    print(json.dumps(report, indent=2))
    print("END_STAGE_1_REPORT")


if __name__ == "__main__":
    main()
