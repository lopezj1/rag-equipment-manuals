"""Two tiny synthetic manuals, generated with reportlab (no binaries in the repo).

They exercise what real manuals need: headings, facts on specific pages, and a spec table
(torque values). ``eval/fixture_questions.yaml`` asks questions about them; tests and
``python -m eval.benchmark --fixture`` use them to check the pipeline offline.

The facts are invented for testing; they are not taken from any real manual.
"""

from __future__ import annotations

from pathlib import Path

#: file name -> pages; a page is a list of ("h1" | "h2" | "p", text) or ("table", rows).
MANUALS: dict[str, list[list[tuple[str, object]]]] = {
    "tractor-x100.pdf": [
        [
            ("h1", "X100 Compact Tractor Owner's Manual"),
            ("p", "Read this manual before operating the tractor. Keep it with the machine."),
            ("h2", "Safety"),
            ("p", "Engage the parking brake before leaving the operator seat."),
        ],
        [
            ("h1", "Maintenance"),
            ("h2", "Engine oil"),
            (
                "p",
                "Change the engine oil every 100 hours of operation. Engine oil capacity "
                "with filter is 3.2 quarts. Use SAE 10W-30 engine oil.",
            ),
            ("h2", "Air filter"),
            ("p", "Clean the air filter element every 50 hours; replace it every 200 hours."),
        ],
        [
            ("h1", "Specifications"),
            ("h2", "Torque values"),
            (
                "table",
                [
                    ["Fastener", "Size", "Torque"],
                    ["Front wheel lug nut", "M12", "75 ft-lb"],
                    ["Rear wheel lug nut", "M14", "110 ft-lb"],
                    ["Oil drain plug", "M18", "30 ft-lb"],
                ],
            ),
        ],
    ],
    "mower-m20.pdf": [
        [
            ("h1", "M20 Push Mower Operator's Guide"),
            ("h2", "Blade sharpening"),
            (
                "p",
                "Sharpen the mower blade every 25 hours. Remove the spark plug wire before "
                "removing the blade.",
            ),
        ],
        [
            ("h1", "Storage"),
            ("h2", "Fuel stabilizer"),
            (
                "p",
                "Before winter storage add fuel stabilizer and run the engine for five "
                "minutes. Engine oil capacity is 0.6 quarts.",
            ),
        ],
    ],
}


def write_manual(pages: list[list[tuple[str, object]]], dest: Path) -> Path:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle

    styles = getSampleStyleSheet()
    style = {"h1": styles["Heading1"], "h2": styles["Heading2"], "p": styles["BodyText"]}
    story: list = []
    for number, page in enumerate(pages):
        if number:
            story.append(PageBreak())
        for kind, content in page:
            if kind == "table":
                table = Table(content)
                table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
                story.append(table)
            else:
                story.append(Paragraph(str(content), style[kind]))
    dest.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(dest), pagesize=letter, invariant=1).build(story)
    return dest


def write_fixture_manuals(directory: Path) -> dict[str, Path]:
    """Write every fixture manual into ``directory``; returns file name -> path."""
    return {name: write_manual(pages, directory / name) for name, pages in MANUALS.items()}
