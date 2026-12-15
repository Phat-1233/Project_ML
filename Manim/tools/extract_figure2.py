"""Extract Figure 2's four PDF vector polylines; never load a trained model.

Run from any directory. PyMuPDF is needed only for this preparation command.
The saved values approximate the published graphic, not the authors' raw data.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF = ROOT.parent / "Paper/1710.09412v2.pdf"
DEFAULT_OUTPUT = ROOT / "assets/results/figure2_paper"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def linear_calibration(pairs):
    """Least-squares affine map from ALL labeled ticks, checked in PDF points."""
    xmean = sum(x for x, _ in pairs) / len(pairs)
    ymean = sum(y for _, y in pairs) / len(pairs)
    slope = sum((x-xmean)*(y-ymean) for x, y in pairs) / sum((x-xmean)**2 for x, _ in pairs)
    intercept = ymean - slope*xmean
    residual = max(abs((y-intercept)/slope-x) for x, y in pairs)
    if residual > 0.001:
        raise ValueError("Figure 2 tick labels do not define a consistent linear axis")
    return {"slope": slope, "intercept": intercept, "ticks": [list(pair) for pair in pairs],
            "max_tick_residual_pdf_points": residual}


def convert(axis, coordinate):
    return axis["slope"] * coordinate + axis["intercept"]


def extract(pdf_path=DEFAULT_PDF):
    with fitz.open(pdf_path) as document:
        page = document[3]
        drawings = page.get_drawings()
        words = page.get_text("words")
        candidates = [(i, d) for i, d in enumerate(drawings)
                      if len(d["items"]) == 20 and all(item[0] == "l" for item in d["items"])
                      and d["color"] is not None and d["rect"].y1 < 200]
        if len(candidates) != 4:
            raise ValueError(f"Expected four 20-segment vector curves on page 4, found {len(candidates)}")
        candidates.sort(key=lambda pair: (pair[1]["rect"].x0, pair[0]))
        rows, panels = [], {}
        for metric, curves, expected_max in (
            ("miss_rate_pct", candidates[:2], 50),
            ("grad_norm", candidates[2:], 0.5),
        ):
            rectangles = [d["rect"] for d in drawings if len(d["items"]) == 1
                          and d["items"][0][0] == "re"
                          and all(d["rect"].contains(curve["rect"]) for _, curve in curves)]
            if not rectangles:
                raise ValueError(f"No vector axes rectangle encloses {metric}")
            box = min(rectangles, key=lambda rect: rect.width * rect.height)
            xticks, yticks = [], []
            for drawing in drawings:
                if drawing["color"] != (0, 0, 0) or len(drawing["items"]) != 1:
                    continue
                item = drawing["items"][0]
                if item[0] != "l":
                    continue
                a, b = item[1:]
                if abs(a.x-b.x) < 0.001 and 0 < abs(a.y-b.y) < 2 and abs(a.y-box.y1) < 0.001:
                    if box.x0 < a.x < box.x1:
                        labels = [w for w in words if w[4] in ("0.00", "0.25", "0.50", "0.75", "1.00")
                                  and abs((w[0]+w[2])/2-a.x) < 0.1 and 0 < w[1]-box.y1 < 4]
                        if len(labels) != 1:
                            raise ValueError("Ambiguous x tick label")
                        xticks.append((a.x, float(labels[0][4])))
                if abs(a.y-b.y) < 0.001 and 0 < abs(a.x-b.x) < 2 and abs(a.x-box.x0) < 0.001:
                    labels = [w for w in words if w[4].replace(".", "").isdigit()
                              and 0 < box.x0-w[2] < 4 and abs((w[1]+w[3])/2-a.y) < 1.2]
                    if len(labels) != 1:
                        raise ValueError("Ambiguous y tick label")
                    yticks.append((a.y, float(labels[0][4])))
            if len(xticks) != 5 or len(yticks) != 6 or max(y for _, y in yticks) != expected_max:
                raise ValueError(f"Unexpected axis calibration for {metric}: {xticks}, {yticks}")
            xaxis, yaxis = linear_calibration(xticks), linear_calibration(yticks)
            panel = {"axes_rectangle_pdf": list(box), "x_axis": xaxis, "y_axis": yaxis,
                     "x_domain": [0, 1], "y_domain": [0, expected_max], "curves": {}}
            for path_index, curve in curves:
                color = curve["color"]
                swatches = [(i, d) for i, d in enumerate(drawings)
                            if d["color"] == color and len(d["items"]) == 1
                            and d["items"][0][0] == "l" and box.contains(d["rect"])
                            and 10 < d["rect"].width < 20 and d["rect"].height < 0.001]
                if len(swatches) != 1:
                    raise ValueError("Missing or ambiguous same-color legend swatch")
                swatch_index, swatch = swatches[0]
                labels = [w for w in words if w[4].lower() in ("erm", "mixup")
                          and 0 < w[0]-swatch["rect"].x1 < 8
                          and abs((w[1]+w[3])/2-swatch["rect"].y0) < 2]
                if len(labels) != 1:
                    raise ValueError("Cannot establish method from original PDF legend")
                method = labels[0][4].lower()
                if method in panel["curves"]:
                    raise ValueError("Duplicate method in Figure 2 panel")
                points = [curve["items"][0][1]]
                for item in curve["items"]:
                    if abs(points[-1]-item[1]) > 0.0001:
                        raise ValueError("Disconnected vector path")
                    points.append(item[2])
                converted = []
                for index, point in enumerate(points):
                    weight, value = convert(xaxis, point.x), convert(yaxis, point.y)
                    if abs(weight-index/20) > 0.000001 or not 0 <= value <= expected_max:
                        raise ValueError("Curve coordinates disagree with calibrated axes")
                    # Keep full projected lambda/value precision; do not snap or smooth.
                    row = {"metric": metric, "method": method, "point_index": index,
                           "lambda": weight, "value": value, "pdf_x": point.x, "pdf_y": point.y}
                    rows.append(row)
                    converted.append(row)
                panel["curves"][method] = {"drawing_index": path_index, "segments": 20, "points": 21,
                                            "original_color_rgb": list(color),
                                            "legend_drawing_index": swatch_index, "legend_text": labels[0][4],
                                            "legend_label_bbox_pdf": list(labels[0][:4]),
                                            "min_value": min(r["value"] for r in converted),
                                            "max_value": max(r["value"] for r in converted)}
            if set(panel["curves"]) != {"erm", "mixup"}:
                raise ValueError("Both methods are required")
            panels[metric] = panel
        metadata = {"source_type": "approximate_digitization_of_published_pdf_vector_graphics",
                    "source_pdf": str(Path(pdf_path).resolve()), "source_pdf_sha256": digest(pdf_path),
                    "paper": "Zhang et al., mixup: Beyond Empirical Risk Minimization, ICLR 2018",
                    "page_number": 4, "figure": "2(a), 2(b)", "pymupdf_version": fitz.VersionBind,
                    "extraction": "page.get_drawings(): connected line segments; method labels from same-color legend swatches",
                    "coordinate_system": "PDF page coordinates, origin top-left; y increases downward",
                    "calibration": "Independent affine axes fitted to all 5 x ticks and all 6 y ticks per panel",
                    "raw_data": False, "team_reproduction": False, "checkpoint_inference": False,
                    "smoothing": False, "symmetry_enforced": False, "points_added_or_removed": False,
                    "uncertainty": "Approximate values from published vector coordinates, not original author raw measurements; extra digits describe geometry, not measurement precision.",
                    "gradient_protocol_limit": "Figure 2 does not fully specify loss targets/input coordinates; no independent redefinition or claim of recovered evaluation protocol.",
                    "panels": panels, "total_points": len(rows)}
        return rows, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    rows, metadata = extract(args.pdf)
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "figure2_curves.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata["csv_sha256"] = digest(csv_path)
    metadata["extractor_sha256"] = digest(__file__)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"points": len(rows), "output": str(args.output), "panels": metadata["panels"]}, indent=2))


if __name__ == "__main__":
    main()
