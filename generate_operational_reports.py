#!/usr/bin/env python3
"""
Create three clean operational PDF reports from the committed decision-analysis CSVs.
Run from the repository root:
    python generate_operational_reports.py
Requires:
    pip install reportlab
The script does NOT rerun NSGA-II and does NOT regenerate route graphs.
It embeds the existing PNG route maps.
"""

import csv
import os
from collections import defaultdict
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, KeepTogether
)
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results", "decision_analysis")
SIZES = (10, 40, 80)

CONFIG_LABELS = {
    "standard": "Standard NSGA-II",
    "uniqueness_only": "Uniqueness Only",
    "full_diversity": "Full Diversity",
}
PREFERENCE_LABELS = {
    "makespan_priority": "Makespan priority",
    "weighted_arrival_priority": "Weighted arrival priority",
    "balanced": "Balanced preference",
}
PREFERENCE_ORDER = ("makespan_priority", "weighted_arrival_priority", "balanced")
CONFIG_ORDER = ("standard", "uniqueness_only", "full_diversity")

# Landscape gives the route map and the schedule tables enough horizontal space.
PAGE = landscape(A4)
PAGE_W, PAGE_H = PAGE

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=20, leading=24, alignment=TA_LEFT, textColor=colors.HexColor("#18324B"),
    spaceAfter=5
))
styles.add(ParagraphStyle(
    name="Section", parent=styles["Heading2"], fontName="Helvetica-Bold",
    fontSize=12, leading=15, textColor=colors.HexColor("#18324B"),
    spaceBefore=5, spaceAfter=5
))
styles.add(ParagraphStyle(
    name="Subtle", parent=styles["Normal"], fontSize=8, leading=10,
    textColor=colors.HexColor("#596775")
))
styles.add(ParagraphStyle(
    name="Small", parent=styles["Normal"], fontSize=7, leading=8
))
styles.add(ParagraphStyle(
    name="Tiny", parent=styles["Normal"], fontSize=6, leading=7
))
styles.add(ParagraphStyle(
    name="Metric", parent=styles["Normal"], fontSize=9, leading=12,
    alignment=TA_CENTER
))

def read_csv(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Required file not found: {path}")
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def fnum(row, key, digits=2):
    value = row.get(key, "")
    if value in ("", None):
        return "—"
    try:
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)

def intfmt(value):
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value)

def make_table(data, widths=None, font_size=7, repeat=1):
    t = Table(data, colWidths=widths, repeatRows=repeat, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF3")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#18324B")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 2),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D2DA")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F7F9FB")]),
    ]))
    return t

def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(colors.HexColor("#667481"))
    canvas.drawString(15 * mm, 9 * mm, "Multi-UAV Disaster Routing | Operational Decision Report")
    canvas.drawRightString(PAGE_W - 15 * mm, 9 * mm, f"Page {doc.page}")
    canvas.restoreState()

def group_by(rows, key):
    out = defaultdict(list)
    for row in rows:
        out[row[key]].append(row)
    return out

def validate_files(n, point_rows, trip_rows, drone_rows, validation_rows):
    expected = {
        f"{c}_{p}" for c in CONFIG_ORDER for p in PREFERENCE_ORDER
    }
    got = {r["selection_id"] for r in validation_rows}
    if got != expected:
        raise ValueError(f"n={n}: expected 9 validation entries, found {len(got)}")
    failed = [r["selection_id"] for r in validation_rows
              if r.get("all_checks_passed", "").strip().lower() != "true"]
    if failed:
        raise ValueError(f"n={n}: failed schedule checks: {failed}")
    for label, rows in (("point", point_rows), ("trip", trip_rows), ("drone", drone_rows)):
        missing = expected - {r["selection_id"] for r in rows}
        if missing:
            raise ValueError(f"n={n}: {label} schedule missing selections: {sorted(missing)}")

def create_report(n):
    folder = os.path.join(RESULTS, f"n{n}")
    points = read_csv(os.path.join(folder, "point_schedule.csv"))
    trips = read_csv(os.path.join(folder, "trip_schedule.csv"))
    drones = read_csv(os.path.join(folder, "drone_summary.csv"))
    solutions = read_csv(os.path.join(folder, "decision_solutions.csv"))
    checks = read_csv(os.path.join(folder, "schedule_validation.csv"))
    validate_files(n, points, trips, drones, checks)

    point_groups = group_by(points, "selection_id")
    trip_groups = group_by(trips, "selection_id")
    drone_groups = group_by(drones, "selection_id")
    solution_map = {
        f'{r["configuration"]}_{r["preference"]}': r for r in solutions
    }
    check_map = {r["selection_id"]: r for r in checks}

    output = os.path.join(folder, f"Operational_Report_N{n}.pdf")
    doc = SimpleDocTemplate(
        output, pagesize=PAGE,
        rightMargin=13*mm, leftMargin=13*mm,
        topMargin=12*mm, bottomMargin=15*mm,
        title=f"Operational Decision Report - {n} demand points",
        author="Multi-UAV Disaster Routing Research"
    )
    story = []

    # Opening page: report scope and how to read the selected schedules.
    story.append(Paragraph(f"Operational Decision Report — {n} Demand Points", styles["ReportTitle"]))
    story.append(Paragraph(
        "Selected operational plans produced by the three NSGA-II configurations. "
        "Each configuration is represented by three decision preferences. "
        "These are selected best-observed solutions from the pooled runs, not averages "
        "and not proofs of global optimality.",
        styles["Normal"]))
    story.append(Spacer(1, 5*mm))
    intro = [
        ["Instance size", "Fleet size", "Configurations", "Decision preferences", "Selected plans"],
        [str(n), str(len({r["drone_id"] for r in drones})),
         "3", "3", "9"]
    ]
    story.append(make_table(intro, [35*mm, 30*mm, 35*mm, 48*mm, 35*mm], 9))
    story.append(Spacer(1, 5*mm))
    story.append(Paragraph("How to read this report", styles["Section"]))
    story.append(Paragraph(
        "For each selected plan, the first page shows the objective values, the existing "
        "route-map image and a fleet summary. The following pages list every trip and "
        "every serviced demand point with its timing. Trip completion includes the return "
        "to the depot. The fixed loading/recharging interval is shown separately before "
        "the next trip; no loading interval is added after a drone's final trip.",
        styles["Normal"]))
    story.append(Spacer(1, 3*mm))
    story.append(Paragraph(
        "Validation: each selected route is checked against the problem constraints, "
        "and the recomputed Makespan, Weighted Arrival Time and Total Energy are compared "
        "with the values stored in the decision-analysis output.",
        styles["Normal"]))
    story.append(Spacer(1, 5*mm))
    check_data = [["Selection", "Route feasible", "Makespan match", "Weighted arrival match",
                   "Energy match", "All checks"]]
    for c in CONFIG_ORDER:
        for p in PREFERENCE_ORDER:
            sid = f"{c}_{p}"
            r = check_map[sid]
            check_data.append([
                sid, r["route_validation_passed"], r["makespan_matches"],
                r["weighted_arrival_matches"], r["energy_matches"], r["all_checks_passed"]
            ])
    story.append(make_table(check_data, [62*mm, 28*mm, 30*mm, 38*mm, 25*mm, 22*mm], 7))
    story.append(PageBreak())

    for ci, config in enumerate(CONFIG_ORDER):
        for pi, pref in enumerate(PREFERENCE_ORDER):
            sid = f"{config}_{pref}"
            sol = solution_map[sid]
            check = check_map[sid]
            story.append(Paragraph(
                f"{CONFIG_LABELS[config]} — {PREFERENCE_LABELS[pref]}",
                styles["ReportTitle"]))
            story.append(Paragraph(
                f"Selection ID: {sid} | Source run seed: {sol['seed']} | "
                f"Solution index: {sol['solution_index']} | "
                f"Validation: {'PASS' if check['all_checks_passed'].lower() == 'true' else 'CHECK'}",
                styles["Subtle"]))
            story.append(Spacer(1, 3*mm))

            metrics = [
                ["Makespan (min)", "Weighted Arrival Time", "Total Energy (Wh)"],
                [fnum(sol, "makespan_min"), fnum(sol, "weighted_arrival"),
                 fnum(sol, "total_energy_wh")]
            ]
            story.append(make_table(metrics, [55*mm, 65*mm, 55*mm], 9))
            story.append(Spacer(1, 3*mm))

            # Embed the already-committed route graph; do not recreate it.
            graph_path = os.path.join(folder, f"{sid}.png")
            if os.path.isfile(graph_path):
                img = Image(graph_path)
                max_w, max_h = 230*mm, 65*mm
                scale = min(max_w / img.imageWidth, max_h / img.imageHeight)
                img.drawWidth = img.imageWidth * scale
                img.drawHeight = img.imageHeight * scale
                story.append(Paragraph("Existing route graph", styles["Section"]))
                story.append(img)
            else:
                story.append(Paragraph(
                    f"Route graph image not found at {graph_path}. "
                    "The route schedule tables below remain available.",
                    styles["Subtle"]))
            story.append(Spacer(1, 3*mm))

            story.append(Paragraph("Fleet summary", styles["Section"]))
            drows = sorted(drone_groups[sid], key=lambda x: int(x["drone_id"]))
            ddata = [["Drone", "Trips", "Points served", "Completion (min)",
                      "Flight/service duration (min)", "Loading/recharge (min)", "Energy (Wh)"]]
            for d in drows:
                ddata.append([
                    f"UAV {intfmt(d['drone_id'])}",
                    intfmt(d["number_of_trips"]), intfmt(d["number_of_served_points"]),
                    fnum(d, "completion_time_min"), fnum(d, "sum_trip_durations_min"),
                    fnum(d, "total_loading_recharging_time_min"), fnum(d, "total_energy_wh")
                ])
            story.append(make_table(ddata,
                [22*mm, 17*mm, 25*mm, 30*mm, 43*mm, 38*mm, 25*mm], 7))
            story.append(PageBreak())

            # Trip-level operations, one compact table per selection.
            story.append(Paragraph(f"{sid} — Trip Schedule", styles["ReportTitle"]))
            story.append(Paragraph(
                "Each row is one depot-to-depot trip. Point sequence is the service order. "
                "The next-trip start includes the fixed loading/recharging interval.",
                styles["Subtle"]))
            tdata = [["Drone", "Trip", "Point sequence", "Start (min)", "Return/completion (min)",
                      "Duration (min)", "Energy (Wh)", "Load/charge (min)", "Next start (min)"]]
            trows = sorted(trip_groups[sid],
                           key=lambda x: (int(x["drone_id"]), int(x["trip_number"])))
            for t in trows:
                tdata.append([
                    f"UAV {intfmt(t['drone_id'])}", intfmt(t["trip_number"]),
                    t["point_sequence"], fnum(t, "trip_start_time_min"),
                    fnum(t, "trip_completion_time_min"), fnum(t, "trip_duration_min"),
                    fnum(t, "trip_energy_wh"), fnum(t, "loading_recharging_duration_min"),
                    fnum(t, "next_trip_start_time_min")
                ])
            story.append(make_table(tdata,
                [19*mm, 13*mm, 34*mm, 25*mm, 34*mm, 25*mm, 23*mm, 27*mm, 25*mm], 6))
            story.append(PageBreak())

            # Point-level timing, sorted by drone, trip, visit order.
            story.append(Paragraph(f"{sid} — Demand-Point Service Schedule", styles["ReportTitle"]))
            story.append(Paragraph(
                "Arrival and service-start times are identical under the current model. "
                "Service-end time is the end of the fixed service operation at that point.",
                styles["Subtle"]))
            pdata = [["Drone", "Trip", "Visit", "Point", "Demand (kg)", "Priority",
                      "Arrival (min)", "Service start (min)", "Service end (min)"]]
            prows = sorted(point_groups[sid], key=lambda x: (
                int(x["drone_id"]), int(x["trip_number"]), int(x["visit_order"])))
            for p in prows:
                pdata.append([
                    f"UAV {intfmt(p['drone_id'])}", intfmt(p["trip_number"]),
                    intfmt(p["visit_order"]), intfmt(p["point_id"]),
                    fnum(p, "demand_kg", 1), intfmt(p["priority"]),
                    fnum(p, "arrival_time_min"), fnum(p, "service_start_time_min"),
                    fnum(p, "service_end_time_min")
                ])
            story.append(make_table(pdata,
                [20*mm, 14*mm, 14*mm, 15*mm, 25*mm, 17*mm, 30*mm, 34*mm, 30*mm], 6))
            if pi != len(PREFERENCE_ORDER)-1 or ci != len(CONFIG_ORDER)-1:
                story.append(PageBreak())

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    return output

def main():
    outputs = []
    for n in SIZES:
        outputs.append(create_report(n))
    print("Operational reports generated successfully:")
    for path in outputs:
        print(f"  {os.path.relpath(path, ROOT)}")

if __name__ == "__main__":
    main()
