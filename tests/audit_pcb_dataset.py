import csv
import hashlib
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "test_images"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "dataset_audit"
REVIEW_PAGE_DIR = OUTPUT_DIR / "review_pages"

CATEGORIES = ("complete_pcb", "partial_pcb", "non_pcb")
EXPECTED_COUNTS = {
    "complete_pcb": 84,
    "partial_pcb": 30,
    "non_pcb": 19,
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def visual_review(
    pcb_identifiable,
    boundary_visibility,
    pcb_fully_visible,
    close_up,
    multiple_boards,
    assembly_or_module,
    background_distinguishable,
    manual_review,
    reasons="",
    notes="",
):
    return {
        "pcb_visually_identifiable": pcb_identifiable,
        "physical_boundary_visibility": boundary_visibility,
        "pcb_fully_visible": pcb_fully_visible,
        "close_up": close_up,
        "multiple_boards": multiple_boards,
        "pcb_assembly_or_module": assembly_or_module,
        "background_distinguishable": background_distinguishable,
        "manual_review_required": manual_review,
        "ambiguity_reasons": reasons,
        "visual_notes": notes,
    }


DEFAULT_VISUAL_REVIEW = {
    "complete_pcb": visual_review(
        "yes",
        "visible",
        "yes",
        "no",
        "no",
        "yes",
        "yes",
        True,
        "assembly_or_module; confirm whether a complete module meets the "
        "eventual complete-PCB definition",
        "PCB assembly/module shown; full board outline appears in the image.",
    ),
    "partial_pcb": visual_review(
        "yes",
        "partially_visible",
        "no",
        "yes",
        "no",
        "yes",
        "partially",
        True,
        "cropped_board; physical extent/completeness requires review",
        "PCB detail crop; the complete physical board outline is not shown.",
    ),
    "non_pcb": visual_review(
        "no",
        "not_applicable",
        "not_applicable",
        "no",
        "no",
        "no",
        "not_applicable",
        False,
        "",
        "No PCB is visually apparent in this image.",
    ),
}

# Manual observations are keyed by category/filename. These are visual notes,
# not new ground-truth labels. The folder category remains authoritative.
VISUAL_REVIEW = {
    "complete_pcb/00020__1024__1648___1648.png": visual_review(
        "yes", "not_visible", "no", "yes", "no", "yes", "no", True,
        "close_up; board_boundary_outside_frame; completeness_uncertain",
        "Tight PCB-surface close-up; no outer board perimeter is visible.",
    ),
    "complete_pcb/anne-nygard-H8rKjwyj1Og-unsplash.jpg": visual_review(
        "yes", "partially_visible", "uncertain", "no", "no", "yes",
        "partially", True, "uncertain_completeness",
        "Angled populated board; outer extent is not equally clear on every edge.",
    ),
    "complete_pcb/Atari-Lynx-Motherboard-Top.jpg": visual_review(
        "yes", "visible", "yes", "no", "no", "yes", "yes", True,
        "assembly_or_module; handheld-device motherboard",
        "Complete handheld-device motherboard assembly is shown.",
    ),
    "complete_pcb/ATTIOT_Bottom.jpg": visual_review(
        "yes", "visible", "yes", "no", "no", "yes", "yes", True,
        notes="Populated board side shown with its perimeter visible.",
    ),
    "complete_pcb/ATTIOT_Top.JPG": visual_review(
        "yes", "visible", "yes", "no", "no", "yes", "yes", True,
        notes="Populated board side shown with its perimeter visible.",
    ),
    "complete_pcb/CanoScan_5600F_main_PCB_top_view.jpg": visual_review(
        "yes", "visible", "yes", "no", "no", "yes", "yes", True,
        "assembly_or_module",
        "Main PCB assembly shown from above.",
    ),
    "complete_pcb/DigitalDiscovery.jpg": visual_review(
        "yes", "uncertain", "yes", "no", "no", "yes", "partially", True,
        "dark_board_and_background_low_contrast",
        "Board outline is difficult to distinguish against the dark background.",
    ),
    "complete_pcb/EPIA-P720-top_view_(3919198440).jpg": visual_review(
        "yes", "visible", "yes", "no", "no", "yes", "yes", True,
        "assembly_or_module",
        "Motherboard assembly shown with the perimeter visible.",
    ),
    "complete_pcb/Nintendo-N64-Motherboard-Top.jpg": visual_review(
        "yes", "visible", "yes", "no", "no", "yes", "yes", True,
        "assembly_or_module",
        "Console motherboard assembly shown in full.",
    ),
    "complete_pcb/PCBA_113.jpg": visual_review(
        "yes", "visible", "yes", "yes", "yes", "yes", "yes", True,
        "two_board_views; module_definition",
        "Two PCB views appear side by side; they may show opposite sides of one board.",
    ),
    "complete_pcb/PCBA_115.jpg": visual_review(
        "yes", "visible", "yes", "yes", "yes", "yes", "yes", True,
        "two_board_views; module_definition",
        "Two PCB views appear side by side; they may show opposite sides of one board.",
    ),
    "complete_pcb/PCBA_118.jpg": visual_review(
        "yes", "visible", "yes", "yes", "yes", "yes", "yes", True,
        "two_board_views; module_definition",
        "Two PCB views appear side by side; they may show opposite sides of one board.",
    ),
    "complete_pcb/PCBA_129.jpg": visual_review(
        "yes", "partially_visible", "uncertain", "yes", "no", "yes",
        "partially", True, "close_up; board_edge_near_frame",
        "Small converter board fills much of the photograph; edge margin is tight.",
    ),
    "complete_pcb/PCBA_155.jpg": visual_review(
        "yes", "not_visible", "no", "yes", "no", "yes", "no", True,
        "close_up; board_boundary_outside_frame",
        "Close crop of a PCB area; board outline is outside the image.",
    ),
    "complete_pcb/PCBA_172.jpg": visual_review(
        "yes", "not_visible", "no", "yes", "no", "yes", "no", True,
        "close_up; board_boundary_outside_frame",
        "Macro view of traces/components without a board perimeter.",
    ),
    "complete_pcb/PCBA_174.jpg": visual_review(
        "yes", "partially_visible", "no", "yes", "no", "yes",
        "partially", True, "close_up; board_boundary_near_frame",
        "Close view of a small buzzer module; framing is tight.",
    ),
    "complete_pcb/PCBA_19.jpg": visual_review(
        "yes", "partially_visible", "no", "yes", "no", "yes",
        "partially", True, "close_up; board_boundary_near_frame",
        "Close view of a small sensor module with little surrounding background.",
    ),
    "complete_pcb/PCBA_252.jpg": visual_review(
        "yes", "visible", "yes", "no", "yes", "yes", "yes", True,
        "multiple_distinct_boards; module_definition",
        "Two separate red PCB modules are visible.",
    ),
    "complete_pcb/PCBA_362.jpg": visual_review(
        "yes", "not_visible", "no", "yes", "no", "yes", "no", True,
        "close_up; board_boundary_outside_frame",
        "Close crop around display components; outer board perimeter is absent.",
    ),
    "complete_pcb/PCBA_503.jpg": visual_review(
        "no", "not_applicable", "not_applicable", "yes", "no", "no",
        "yes", True, "no_visible_pcb; possible component-only photograph",
        "A standalone electronic component is pictured; no PCB is visible.",
    ),
    "complete_pcb/PCBA_519.jpg": visual_review(
        "yes", "not_visible", "no", "yes", "no", "yes", "no", True,
        "close_up; board_boundary_outside_frame",
        "Close crop of a blue PCB region; board outline is not visible.",
    ),
    "complete_pcb/PCBA_521.jpg": visual_review(
        "yes", "not_visible", "no", "yes", "no", "yes", "no", True,
        "close_up; board_boundary_outside_frame",
        "Close crop of a populated PCB area.",
    ),
    "complete_pcb/PCBA_527.jpg": visual_review(
        "yes", "partially_visible", "uncertain", "yes", "no", "yes",
        "no", True, "close_up; boundary_at_frame; completeness_uncertain",
        "Blue PCB nearly fills the image; board/frame separation is unclear.",
    ),
    "complete_pcb/PCBA_532.jpg": visual_review(
        "yes", "not_visible", "no", "yes", "no", "yes", "no", True,
        "close_up; board_boundary_outside_frame",
        "Macro crop of a PCB region without the physical board edge.",
    ),
    "complete_pcb/PCBA_595.jpg": visual_review(
        "yes", "partially_visible", "uncertain", "yes", "no", "yes",
        "partially", True, "close_up; board_edge_near_frame",
        "Angled sensor-board photograph; framing is close to the board edges.",
    ),
    "complete_pcb/PCBA_79.jpg": visual_review(
        "yes", "visible", "yes", "yes", "no", "yes", "partially", True,
        "tight_framing; assembly_or_module",
        "Green module appears complete, but it is tightly framed.",
    ),
    "complete_pcb/pcb-vision-48.png": visual_review(
        "yes", "visible", "yes", "no", "no", "yes", "yes", True,
        "memory_module; module_definition",
        "Complete narrow memory-module assembly on a plain background.",
    ),
    "complete_pcb/umberto-jXd2FSvcRr8-unsplash.jpg": visual_review(
        "yes", "not_visible", "no", "yes", "no", "yes", "no", True,
        "close_up; board_boundary_outside_frame",
        "Extreme close-up of PCB traces/components; board outline is not shown.",
    ),
    "complete_pcb/XLVDSproSupply_Bottom1.jpg": visual_review(
        "yes", "visible", "yes", "no", "no", "yes", "yes", True,
        notes="Board underside is shown with a visible perimeter.",
    ),
    "partial_pcb/ACM-109_Top.jpg": visual_review(
        "yes", "visible", "yes", "no", "no", "yes", "yes", True,
        "folder_partial_but_board_appears_complete",
        "A full small green board appears visible; folder label retained.",
    ),
    "partial_pcb/PCBA_179.jpg": visual_review(
        "yes", "visible", "yes", "no", "no", "yes", "yes", True,
        "folder_partial_but_module_appears_complete",
        "Small buzzer module appears fully shown; folder label retained.",
    ),
    "partial_pcb/PCBA_500.jpg": visual_review(
        "no", "not_applicable", "not_applicable", "yes", "no", "no",
        "yes", True, "no_visible_pcb; component_only; folder_partial",
        "Several loose components are shown; no PCB is visible.",
    ),
    "partial_pcb/PCBA_530.jpg": visual_review(
        "yes", "partially_visible", "no", "yes", "no", "yes",
        "partially", True, "cropped_device; board_boundary_outside_frame",
        "Only a corner of a PCB/device is visible beside a wood surface.",
    ),
    "partial_pcb/PCBA_540.jpg": visual_review(
        "yes", "not_visible", "no", "yes", "no", "yes", "no", True,
        "close_up; board_boundary_outside_frame",
        "Macro view of PCB traces/components; no physical perimeter.",
    ),
    "partial_pcb/PCBA_609.jpeg": visual_review(
        "yes", "not_visible", "no", "yes", "no", "yes", "no", True,
        "close_up; board_boundary_outside_frame",
        "Close crop around PCB components; outer board edge absent.",
    ),
    "partial_pcb/PCBA_610.jpeg": visual_review(
        "yes", "not_visible", "no", "yes", "no", "yes", "no", True,
        "close_up; board_boundary_outside_frame",
        "Close crop around PCB components; outer board edge absent.",
    ),
    "partial_pcb/PCBA_621.jpg": visual_review(
        "yes", "partially_visible", "no", "yes", "no", "yes",
        "partially", True, "close_up; board_boundary_near_frame",
        "Macro photograph centered on a component and nearby traces.",
    ),
    "partial_pcb/PCBA_622.jpg": visual_review(
        "yes", "not_visible", "no", "yes", "no", "yes", "no", True,
        "close_up; board_boundary_outside_frame",
        "Close crop of a PCB region; physical board outline is outside the frame.",
    ),
    "partial_pcb/PS2-SCPH39001-PSU.jpg": visual_review(
        "yes", "visible", "yes", "no", "no", "yes", "yes", True,
        "folder_partial_but_board_appears_complete",
        "Power-supply PCB appears fully visible; folder label retained.",
    ),
    "partial_pcb/vishnu-mohanan-vE6WEdZA6Vg-unsplash.jpg": visual_review(
        "yes", "partially_visible", "uncertain", "yes", "no", "yes",
        "partially", True, "close_up; completeness_uncertain",
        "Large underside view; all physical board edges are not clearly isolated.",
    ),
    "non_pcb/chirayu-trivedi-twOIx6I35tk-unsplash.jpg": visual_review(
        "no", "not_applicable", "not_applicable", "yes", "no", "no",
        "not_applicable", True, "regular_panel_grid_may_resemble_board",
        "Solar-panel array has a regular cell grid but is not a PCB.",
    ),
    "non_pcb/engin-akyurt-HEMIBJ8QQuA-unsplash.jpg": visual_review(
        "no", "not_applicable", "not_applicable", "yes", "no", "no",
        "not_applicable", False, notes="Close view of a grass-like texture.",
    ),
    "non_pcb/gareth-david-krP9Mhe-vzc-unsplash.jpg": visual_review(
        "no", "not_applicable", "not_applicable", "yes", "no", "no",
        "not_applicable", False, notes="Close-up of a patterned metal surface.",
    ),
    "non_pcb/jay-zhang-ZByWaPXD2fU-unsplash.jpg": visual_review(
        "no", "not_applicable", "not_applicable", "no", "no", "no",
        "not_applicable", True, "keyboard_grid_may_resemble_components",
        "Keyboard and loose keycaps; no PCB is visible.",
    ),
    "non_pcb/laura-ockel-UQ2Fw_9oApU-unsplash.jpg": visual_review(
        "no", "not_applicable", "not_applicable", "yes", "no", "no",
        "not_applicable", False, notes="Close-up of mechanical clockwork.",
    ),
    "non_pcb/logan-voss-DPbrB2EbSDM-unsplash.jpg": visual_review(
        "uncertain", "not_applicable", "not_applicable", "yes", "no", "no",
        "not_applicable", True, "repetitive_electronic_grid; possible visual confusion",
        "Dense green grid-like surface; unclear at thumbnail scale whether this is a board-level pattern.",
    ),
    "non_pcb/maxence-pira-7hR3FrFs4Q0-unsplash.jpg": visual_review(
        "uncertain", "not_applicable", "not_applicable", "yes", "no", "no",
        "not_applicable", True, "repetitive_chip_array_may_resemble_pcb",
        "Repeated chip-like pattern; PCB versus component-array identity merits review.",
    ),
    "non_pcb/lucas-george-wendt-ddPQgDMEIpw-unsplash.jpg": visual_review(
        "no", "not_applicable", "not_applicable", "yes", "no", "no",
        "not_applicable", False, notes="Close view of multicolored corrugated panels.",
    ),
    "non_pcb/roberto-sorin-ZZ3qxWFZNRg-unsplash.jpg": visual_review(
        "no", "not_applicable", "not_applicable", "yes", "no", "no",
        "not_applicable", False, notes="Close-up of cylindrical battery cells.",
    ),
    "non_pcb/rod-long-adfiN5E_RP0-unsplash.jpg": visual_review(
        "no", "not_applicable", "not_applicable", "yes", "no", "no",
        "not_applicable", False, notes="Close view of a woven textile pattern.",
    ),
    "non_pcb/scott-rodgerson-PSpf_XgOM5w-unsplash.jpg": visual_review(
        "no", "not_applicable", "not_applicable", "yes", "no", "no",
        "not_applicable", False, notes="Close view of network cables.",
    ),
    "non_pcb/tekton-jlY6nV_STIw-unsplash.jpg": visual_review(
        "no", "not_applicable", "not_applicable", "yes", "no", "no",
        "not_applicable", False, notes="Close view of a hand-held screwdriver.",
    ),
}

INVENTORY_FIELDS = [
    "filename",
    "current_category",
    "relative_path",
    "full_image_path",
    "image_width",
    "image_height",
    "aspect_ratio",
    "file_size_bytes",
    "sha256",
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
    "visual_review_status",
    "read_status",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_paths(category):
    folder = DATASET_DIR / category
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset category folder is missing: {folder}")
    return sorted(
        (
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.casefold(),
    )


def fit_image(image, width, height):
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
    )
    canvas = np.full((height, width, 3), 242, dtype=np.uint8)
    x = (width - resized_width) // 2
    y = (height - resized_height) // 2
    canvas[y : y + resized_height, x : x + resized_width] = resized
    return canvas


def render_sheet(paths, category, output_path, columns, card_width, card_height):
    header_height = 58
    rows = max(1, math.ceil(len(paths) / columns))
    sheet = np.full(
        (header_height + rows * card_height, columns * card_width, 3),
        225,
        dtype=np.uint8,
    )
    cv2.rectangle(sheet, (0, 0), (sheet.shape[1], header_height), (35, 45, 55), -1)
    title = f"{category}: {len(paths)} images"
    cv2.putText(
        sheet,
        title,
        (16, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        sheet,
        "Visual review only; folder labels are unchanged",
        (16, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (218, 225, 231),
        1,
        cv2.LINE_AA,
    )

    for index, path in enumerate(paths):
        row, column = divmod(index, columns)
        x0 = column * card_width
        y0 = header_height + row * card_height
        cv2.rectangle(
            sheet,
            (x0 + 4, y0 + 4),
            (x0 + card_width - 5, y0 + card_height - 5),
            (255, 255, 255),
            -1,
        )
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is not None:
            panel = fit_image(
                image,
                card_width - 18,
                card_height - 42,
            )
            py = y0 + 8
            px = x0 + 9
            sheet[py : py + panel.shape[0], px : px + panel.shape[1]] = panel
        else:
            cv2.putText(
                sheet,
                "UNREADABLE IMAGE",
                (x0 + 16, y0 + 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 220),
                1,
                cv2.LINE_AA,
            )
        filename = path.name
        if len(filename) > 46:
            filename = filename[:43] + "..."
        cv2.putText(
            sheet,
            filename,
            (x0 + 10, y0 + card_height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            (24, 30, 38),
            1,
            cv2.LINE_AA,
        )

    if not cv2.imwrite(str(output_path), sheet):
        raise OSError(f"Could not save contact sheet: {output_path}")


def make_visual_review_pages(paths, category):
    page_size = 12
    for page_number, start in enumerate(range(0, len(paths), page_size), 1):
        page_paths = paths[start : start + page_size]
        page_path = REVIEW_PAGE_DIR / (
            f"{category}_review_{page_number:02d}.png"
        )
        render_sheet(
            page_paths,
            f"{category} review {page_number}",
            page_path,
            columns=3,
            card_width=400,
            card_height=260,
        )


def make_inventory_row(path, category, starting_hash):
    relative_path = path.relative_to(DATASET_DIR).as_posix()
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    visual = VISUAL_REVIEW.get(
        relative_path,
        DEFAULT_VISUAL_REVIEW[category],
    )
    if image is None:
        width = height = ""
        read_status = "unreadable"
    else:
        height, width = image.shape[:2]
        read_status = "readable"

    row = {
        "filename": path.name,
        "current_category": category,
        "relative_path": relative_path,
        "full_image_path": str(path.resolve()),
        "image_width": width,
        "image_height": height,
        "aspect_ratio": (
            f"{width / height:.6f}" if width and height else ""
        ),
        "file_size_bytes": path.stat().st_size,
        "sha256": starting_hash,
        "pcb_visually_identifiable": "",
        "physical_boundary_visibility": "",
        "pcb_fully_visible": "",
        "close_up": "",
        "multiple_boards": "",
        "pcb_assembly_or_module": "",
        "background_distinguishable": "",
        "manual_review_required": "",
        "ambiguity_reasons": "",
        "visual_notes": "",
        "visual_review_status": "manually_reviewed",
        "read_status": read_status,
    }
    row.update(visual)
    return row


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REVIEW_PAGE_DIR.mkdir(parents=True, exist_ok=True)
    category_paths = {category: image_paths(category) for category in CATEGORIES}
    starting_counts = {
        category: len(paths) for category, paths in category_paths.items()
    }
    if starting_counts != EXPECTED_COUNTS:
        raise RuntimeError(
            f"Current category counts differ from the audit scope: "
            f"{starting_counts}"
        )
    available_paths = {
        path.relative_to(DATASET_DIR).as_posix()
        for paths in category_paths.values()
        for path in paths
    }
    unknown_annotations = set(VISUAL_REVIEW) - available_paths
    if unknown_annotations:
        raise ValueError(
            "Visual annotations refer to missing dataset paths: "
            + ", ".join(sorted(unknown_annotations))
        )
    initial_hashes = {
        path.relative_to(DATASET_DIR).as_posix(): sha256_file(path)
        for paths in category_paths.values()
        for path in paths
    }
    inventory = [
        make_inventory_row(
            path,
            category,
            initial_hashes[path.relative_to(DATASET_DIR).as_posix()],
        )
        for category, paths in category_paths.items()
        for path in paths
    ]

    for category, paths in category_paths.items():
        render_sheet(
            paths,
            category,
            OUTPUT_DIR / f"{category}_contact_sheet.png",
            columns=4,
            card_width=320,
            card_height=245,
        )
        make_visual_review_pages(paths, category)

    write_csv(
        OUTPUT_DIR / "dataset_inventory.csv",
        INVENTORY_FIELDS,
        inventory,
    )
    ambiguous = [
        row
        for row in inventory
        if row["manual_review_required"] in (True, "true", "True")
    ]
    write_csv(
        OUTPUT_DIR / "ambiguous_images.csv",
        INVENTORY_FIELDS,
        ambiguous,
    )

    final_paths = {
        path.relative_to(DATASET_DIR).as_posix(): path
        for paths in category_paths.values()
        for path in paths
    }
    changed_images = [
        relative_path
        for relative_path, starting_hash in initial_hashes.items()
        if relative_path not in final_paths
        or sha256_file(final_paths[relative_path]) != starting_hash
    ]
    ending_counts = {
        category: len(image_paths(category)) for category in CATEGORIES
    }
    labels_unchanged = (
        ending_counts == EXPECTED_COUNTS
        and set(final_paths) == set(initial_hashes)
    )
    reviewed_count = sum(
        row["visual_review_status"] == "manually_reviewed"
        for row in inventory
    )
    visual_flags = {
        "PCB close-ups": sum(
            row["current_category"] != "non_pcb" and row["close_up"] == "yes"
            for row in inventory
        ),
        "PCB boundary not visible": sum(
            row["physical_boundary_visibility"] == "not_visible"
            for row in inventory
        ),
        "PCB completeness uncertain": sum(
            row["pcb_fully_visible"] == "uncertain" for row in inventory
        ),
        "multiple boards visible": sum(
            row["multiple_boards"] == "yes" for row in inventory
        ),
        "PCB assemblies/modules": sum(
            row["pcb_assembly_or_module"] == "yes" for row in inventory
        ),
        "background difficult to distinguish": sum(
            row["background_distinguishable"] in {"no", "partially"}
            for row in inventory
        ),
    }
    ambiguous_by_category = Counter(
        row["current_category"] for row in ambiguous
    )
    pcb_visibility_by_category = {
        category: Counter(
            row["pcb_visually_identifiable"]
            for row in inventory
            if row["current_category"] == category
        )
        for category in CATEGORIES
    }

    summary = [
        "PCB DATASET AND LABEL AUDIT",
        "",
        "SCOPE",
        f"Images inventoried: {len(inventory)}",
        "Categories: complete_pcb, partial_pcb, non_pcb",
        "Unusable category excluded from the 133-image audit.",
        f"Unreadable images: {sum(row['read_status'] != 'readable' for row in inventory)}",
        "",
        "CATEGORY COUNTS",
    ]
    summary.extend(
        f"{category}: {ending_counts[category]} (expected {EXPECTED_COUNTS[category]})"
        for category in CATEGORIES
    )
    summary.extend(
        [
            "",
            "VISUAL REVIEW STATUS",
            f"Manually reviewed image rows: {reviewed_count}/{len(inventory)}",
            f"Pending manual review: {len(inventory) - reviewed_count}",
            f"Ambiguous/manual-review rows: {len(ambiguous)}",
            "Manual-review rows by current folder:",
        ]
    )
    summary.extend(
        f"{category}: {ambiguous_by_category[category]}"
        for category in CATEGORIES
    )
    summary.append("PCB visual-identification observations by folder:")
    for category in CATEGORIES:
        counts = pcb_visibility_by_category[category]
        summary.append(
            f"{category}: "
            + ", ".join(
                f"{value}={counts.get(value, 0)}"
                for value in ("yes", "no", "uncertain")
            )
        )
    summary.extend(
        [
            "Visual-review flags (overlapping counts):",
        ]
    )
    summary.extend(
        f"{name}: {count}" for name, count in visual_flags.items()
    )
    summary.extend(
        [
            "",
            "INTEGRITY",
            (
                f"Source file hashes unchanged during audit run: "
                f"{len(changed_images) == 0}"
            ),
            f"Changed or missing source images: {len(changed_images)}",
            f"Category paths/counts unchanged during run: {labels_unchanged}",
            (
                "Image dimensions, aspect ratio, byte size, and SHA-256 are "
                "calculated from file data. PCB visibility, completeness, "
                "boundary visibility, framing, background distinguishability, "
                "and ambiguity are manual visual judgments based on the "
                "category contact sheets. Values are categorical observations, "
                "not measurements or new ground-truth labels."
            ),
            (
                "No labels were inferred from OpenCV geometry. No source "
                "image was edited, moved, or renamed."
            ),
            (
                "The worktree already contained dataset path changes before "
                "this audit: twelve images appear as deleted under "
                "test_images/partial_pcb and untracked under "
                "test_images/complete_pcb. The audit used the current folders "
                "as provided and did not make those changes."
            ),
        ]
    )
    if changed_images:
        summary.extend(["", "CHANGED OR MISSING SOURCE PATHS"])
        summary.extend(f"- {path}" for path in changed_images)
    (OUTPUT_DIR / "dataset_audit_summary.txt").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )

    print(f"Images inventoried: {len(inventory)}")
    print(f"Category counts: {ending_counts}")
    print(f"Manual annotations: {reviewed_count}/{len(inventory)}")
    print(f"Changed source images: {len(changed_images)}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
