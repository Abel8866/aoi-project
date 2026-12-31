import csv
import hashlib
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = PROJECT_ROOT / "runs" / "dataset_audit"
OUTPUT_DIR = AUDIT_DIR / "reconciliation"
INVENTORY_PATH = AUDIT_DIR / "dataset_inventory.csv"
AMBIGUOUS_PATH = AUDIT_DIR / "ambiguous_images.csv"
SUMMARY_PATH = AUDIT_DIR / "dataset_audit_summary.txt"
EXPECTED_COUNTS = {"complete_pcb": 84, "partial_pcb": 30, "non_pcb": 19}

OUTPUT_FIELDS = [
    "filename",
    "relative_path",
    "full_image_path",
    "current_category",
    "reconciliation_group",
    "assessment",
    "pcb_visually_identifiable",
    "physical_boundary_visibility",
    "pcb_fully_visible",
    "close_up",
    "multiple_boards",
    "pcb_assembly_or_module",
    "background_distinguishable",
    "manual_review_required",
    "ambiguity_reasons",
    "visual_notes",
    "recommended_human_action",
]


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for block in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def classify(row):
    category = row["current_category"]
    pcb_visible = row["pcb_visually_identifiable"]
    full_visibility = row["pcb_fully_visible"]

    if category == "complete_pcb" and pcb_visible == "no":
        return (
            "potential_label_issue",
            "No PCB is visually identifiable in an image currently filed as complete_pcb.",
            "Decide whether this image belongs in a PCB-positive category; do not change the folder until confirmed.",
        )
    if category == "partial_pcb" and pcb_visible == "no":
        return (
            "potential_label_issue",
            "No PCB is visually identifiable in an image currently filed as partial_pcb.",
            "Decide whether this image belongs in a PCB-positive category; do not change the folder until confirmed.",
        )
    if category == "partial_pcb" and pcb_visible == "yes" and full_visibility == "yes":
        return (
            "potential_label_issue",
            "The visual annotation says the whole board or module appears visible in the partial_pcb folder.",
            "Decide whether a fully visible board/module meets the dataset's complete_pcb definition.",
        )
    if category == "complete_pcb" and pcb_visible == "yes" and full_visibility == "no":
        return (
            "potential_label_issue",
            "The visual annotation says the PCB is not fully visible in the complete_pcb folder.",
            "Decide whether complete_pcb requires the entire physical board boundary to be in frame.",
        )
    if pcb_visible == "uncertain":
        return (
            "unresolved",
            "The visual annotation does not determine whether a PCB is present.",
            "Review the original image and make a final PCB-presence/category decision.",
        )
    if pcb_visible == "yes" and full_visibility == "uncertain":
        return (
            "unresolved",
            "The visual annotation identifies a PCB but does not determine whether it is fully visible.",
            "Review the original image and decide completeness using the agreed dataset definition.",
        )
    return None


def output_row(row, group, assessment, action):
    return {
        "filename": row["filename"],
        "relative_path": row["relative_path"],
        "full_image_path": row["full_image_path"],
        "current_category": row["current_category"],
        "reconciliation_group": group,
        "assessment": assessment,
        "pcb_visually_identifiable": row["pcb_visually_identifiable"],
        "physical_boundary_visibility": row["physical_boundary_visibility"],
        "pcb_fully_visible": row["pcb_fully_visible"],
        "close_up": row["close_up"],
        "multiple_boards": row["multiple_boards"],
        "pcb_assembly_or_module": row["pcb_assembly_or_module"],
        "background_distinguishable": row["background_distinguishable"],
        "manual_review_required": row["manual_review_required"],
        "ambiguity_reasons": row["ambiguity_reasons"],
        "visual_notes": row["visual_notes"],
        "recommended_human_action": action,
    }


def format_list(title, rows):
    lines = [title]
    if not rows:
        return lines + ["  (none)"]
    lines.extend("  - " + row["relative_path"] for row in rows)
    return lines


def main():
    if not INVENTORY_PATH.is_file():
        raise FileNotFoundError("Missing audit inventory: {}".format(INVENTORY_PATH))
    if not AMBIGUOUS_PATH.is_file():
        raise FileNotFoundError("Missing ambiguity list: {}".format(AMBIGUOUS_PATH))
    if not SUMMARY_PATH.is_file():
        raise FileNotFoundError("Missing audit summary: {}".format(SUMMARY_PATH))

    inventory = read_csv(INVENTORY_PATH)
    ambiguous = read_csv(AMBIGUOUS_PATH)
    summary_text = SUMMARY_PATH.read_text(encoding="utf-8-sig")
    for expected_summary_entry in (
        "Images inventoried: 133",
        "Manually reviewed image rows: 133/133",
        "Pending manual review: 0",
        "Ambiguous/manual-review rows: 118",
    ):
        if expected_summary_entry not in summary_text:
            raise ValueError(
                "Audit summary is missing expected entry: {}".format(expected_summary_entry)
            )

    if len(inventory) != 133:
        raise ValueError("Expected 133 inventory rows, found {}.".format(len(inventory)))

    paths = [row["relative_path"] for row in inventory]
    if len(paths) != len(set(paths)):
        raise ValueError("Inventory contains duplicate relative paths.")

    category_counts = Counter(row["current_category"] for row in inventory)
    if dict(category_counts) != EXPECTED_COUNTS:
        raise ValueError(
            "Current category counts differ from expected counts: {}".format(
                dict(category_counts)
            )
        )

    ambiguous_paths = [row["relative_path"] for row in ambiguous]
    if len(ambiguous_paths) != len(set(ambiguous_paths)):
        raise ValueError("Ambiguous-image CSV contains duplicate relative paths.")
    required_paths = {
        row["relative_path"]
        for row in inventory
        if row["manual_review_required"].strip().lower() == "true"
    }
    if set(ambiguous_paths) != required_paths:
        raise ValueError("Ambiguous-image CSV does not match the inventory review flags.")
    if len(ambiguous) != 118:
        raise ValueError("Expected 118 ambiguity rows, found {}.".format(len(ambiguous)))

    unreadable = [row for row in inventory if row["read_status"] != "readable"]
    if unreadable:
        raise ValueError("Unreadable images found: {}".format(len(unreadable)))
    not_reviewed = [
        row for row in inventory if row["visual_review_status"] != "manually_reviewed"
    ]
    if not_reviewed:
        raise ValueError("Rows without completed visual review found: {}".format(len(not_reviewed)))

    hash_mismatches = []
    path_category_mismatches = []
    for row in inventory:
        image_path = Path(row["full_image_path"])
        if not image_path.is_file():
            hash_mismatches.append(row["relative_path"] + " (missing)")
            continue
        if sha256_file(image_path).lower() != row["sha256"].lower():
            hash_mismatches.append(row["relative_path"] + " (SHA-256 differs)")
        if image_path.parent.name != row["current_category"]:
            path_category_mismatches.append(row["relative_path"])
    if hash_mismatches:
        raise ValueError("Source image integrity check failed: {}".format(hash_mismatches))
    if path_category_mismatches:
        raise ValueError(
            "Folder/category mismatch in inventory: {}".format(path_category_mismatches)
        )

    issues = []
    unresolved = []
    decision_cases = []
    for row in inventory:
        classification = classify(row)
        if classification is None:
            continue
        group, assessment, action = classification
        reconciled = output_row(row, group, assessment, action)
        decision_cases.append(reconciled)
        if group == "potential_label_issue":
            issues.append(reconciled)
        else:
            unresolved.append(reconciled)

    closeups = [
        row
        for row in inventory
        if row["pcb_visually_identifiable"] == "yes" and row["close_up"] == "yes"
    ]
    boundary_not_visible = [
        row for row in inventory if row["physical_boundary_visibility"] == "not_visible"
    ]
    boundary_outside_reason = [
        row
        for row in inventory
        if "board_boundary_outside_frame" in row["ambiguity_reasons"]
    ]
    partial_full = [
        row
        for row in inventory
        if row["current_category"] == "partial_pcb"
        and row["pcb_fully_visible"] == "yes"
    ]
    non_pcb_uncertain = [
        row
        for row in inventory
        if row["current_category"] == "non_pcb"
        and row["pcb_visually_identifiable"] == "uncertain"
    ]
    residual_flagged = len(ambiguous) - len(issues) - len(unresolved)
    unflagged = len(inventory) - len(ambiguous)
    accounted = len(issues) + len(unresolved) + residual_flagged + unflagged
    if accounted != len(inventory):
        raise ValueError("Reconciliation groups do not account for all images.")
    if any(row["manual_review_required"].strip().lower() != "true" for row in issues + unresolved):
        raise ValueError("A reconciliation candidate is absent from the manual-review list.")

    issue_counts = Counter(row["current_category"] for row in issues)
    ambiguous_counts = Counter(row["current_category"] for row in ambiguous)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT_DIR / "potential_label_issues.csv", issues)
    write_csv(OUTPUT_DIR / "unresolved_cases.csv", decision_cases)

    lines = [
        "DATASET-LABEL RECONCILIATION",
        "",
        "Scope: reconciliation of the existing dataset audit only. No image, folder, label,",
        "production code, or prior experiment output was changed by this script.",
        "",
        "1. FILE-RECORDED FACTS",
        "Inventory rows: {} (unique relative paths).".format(len(inventory)),
        "Current folder counts: complete_pcb={}, partial_pcb={}, non_pcb={}.".format(
            category_counts["complete_pcb"],
            category_counts["partial_pcb"],
            category_counts["non_pcb"],
        ),
        "Unreadable/missing source images: 0; current SHA-256 values match the inventory for all 133 files.",
        "Current parent folders match the inventory category fields for all 133 files.",
        "These are counts of current folder assignments, not independently validated ground truth.",
        "",
        "2. EXISTING HUMAN VISUAL ANNOTATIONS",
        "All 133 rows say visual_review_status=manually_reviewed; 0 are marked pending.",
        "The ambiguous_images.csv contains {} rows, exactly matching manual_review_required=True.".format(
            len(ambiguous)
        ),
        "Flagged rows by current folder: complete_pcb={}, partial_pcb={}, non_pcb={}.".format(
            ambiguous_counts["complete_pcb"],
            ambiguous_counts["partial_pcb"],
            ambiguous_counts["non_pcb"],
        ),
        "Therefore, the 118-row list is not a list of images with no visual review. The inventory",
        "has no separate final_category_decision field, so its review flag alone cannot establish",
        "whether a final category decision was made.",
        "PCB identified: complete_pcb 83 yes / 1 no; partial_pcb 29 yes / 1 no;",
        "non_pcb 0 yes / 17 no / 2 uncertain.",
        "The visual annotations are human observations copied from the audit; they are not new",
        "labels or algorithmic predictions.",
        "",
        "3. POTENTIAL LABEL ISSUES",
        "{} images have a specific visual annotation that conflicts with, or may conflict with,".format(
            len(issues)
        ),
        "the current folder under a completeness-based interpretation. These are possible issues,",
        "not confirmed relabeling instructions. See potential_label_issues.csv.",
    ]
    issue_files = issues
    lines.extend(format_list("Potential issue paths:", issue_files))
    lines.extend(
        [
            "",
            "Potential issues by current folder: complete_pcb={}, partial_pcb={}.".format(
                issue_counts["complete_pcb"], issue_counts["partial_pcb"]
            ),
            "4. OTHER CASES REQUIRING A FINAL HUMAN DECISION",
            "{} additional images have uncertain PCB identity or uncertain completeness and are".format(
                len(unresolved)
            ),
            "separate from the {} potential label issues. unresolved_cases.csv includes both".format(
                len(issues)
            ),
            "groups ({} total rows); reconciliation_group distinguishes them.".format(
                len(decision_cases)
            ),
            "In particular, {} non_pcb images have uncertain electronic-looking patterns:".format(
                len(non_pcb_uncertain)
            ),
        ]
    )
    lines.extend(format_list("Uncertain non_pcb paths:", non_pcb_uncertain))
    lines.extend(
        [
            "",
            "5. CLOSE-UPS, FRAMING, MODULES, AND AMBIGUITIES",
            "Visually identifiable PCB close-ups (pcb_visually_identifiable=yes and close_up=yes): {}.".format(
                len(closeups)
            ),
            "Close-up paths:",
        ]
    )
    lines.extend("  - " + row["relative_path"] for row in closeups)
    lines.extend(
        [
            "Physical boundary annotated not_visible: {} images.".format(
                len(boundary_not_visible)
            ),
            "Explicit board_boundary_outside_frame reason: {} images.".format(
                len(boundary_outside_reason)
            ),
            "These are different annotation fields; the counts need not be identical.",
            "Paths tagged board_boundary_outside_frame:",
        ]
    )
    lines.extend("  - " + row["relative_path"] for row in boundary_outside_reason)
    lines.extend(
        [
            "Boundary-not-visible paths:",
        ]
    )
    lines.extend("  - " + row["relative_path"] for row in boundary_not_visible)
    lines.extend(
        [
            "Images in partial_pcb annotated pcb_fully_visible=yes: {}.".format(len(partial_full)),
        ]
    )
    lines.extend(format_list("Partial-folder whole-board/module paths:", partial_full))
    lines.extend(
        [
            "",
            "6. INCONSISTENCIES AND LIMITATIONS",
            "The audit summary reports 45 PCB close-ups by counting close_up=yes in the two PCB",
            "folders. Requiring the separate human annotation pcb_visually_identifiable=yes gives",
            "{} actual PCB-identified close-ups; the other two flagged close-ups are PCBA_503.jpg".format(
                len(closeups)
            ),
            "and PCBA_500.jpg, both annotated pcb_visually_identifiable=no.",
            "The summary's 12 boundary-not-visible count agrees with the inventory. The separate",
            "board_boundary_outside_frame reason is counted independently; do not treat the fields",
            "as interchangeable.",
            "The audit summary notes twelve pre-existing paths moved from partial_pcb to complete_pcb",
            "in the worktree before the audit. This reconciliation preserves the current folder",
            "assignments and cannot determine the intended version-control baseline.",
            "Assembly/module and close-up flags are broad visual-review cues, not proof of a wrong",
            "category. A consistent written rule is needed for whether a whole assembly/module,",
            "cropped board, or close-up qualifies as complete_pcb.",
            "",
            "7. MUTUALLY EXCLUSIVE ACCOUNTING",
            "Potential label issues: {}.".format(len(issues)),
            "Other unresolved cases: {}.".format(len(unresolved)),
            "Other flagged rows without a specific recorded contradiction/uncertainty: {}.".format(
                residual_flagged
            ),
            "Rows not in ambiguous_images.csv: {}.".format(unflagged),
            "Total accounted for: {} of 133.".format(accounted),
            "The 118 flagged rows are already visually reviewed; the split above distinguishes",
            "possible conflicts and unresolved decisions from broad review cues.",
            "",
            "8. INTEGRITY",
            "All 133 original paths exist, match their inventory SHA-256, and remain in the folder",
            "matching their current category field. The script writes only the two CSVs and this",
            "report under runs/dataset_audit/reconciliation/; it does not alter source files or labels.",
        ]
    )

    report_path = OUTPUT_DIR / "reconciliation_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Reconciliation complete.")
    print("Inventory images: {}".format(len(inventory)))
    print("Potential label issues: {}".format(len(issues)))
    print("Other unresolved cases: {}".format(len(unresolved)))
    print("Other flagged rows: {}".format(residual_flagged))
    print("Not flagged: {}".format(unflagged))
    print("Accounted for: {}".format(accounted))
    print("Outputs: {}".format(OUTPUT_DIR))


if __name__ == "__main__":
    main()
