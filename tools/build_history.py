"""Build the formal development record from Markdown and executed result tables."""

from pathlib import Path
from io import BytesIO
from xml.sax.saxutils import escape
import json
import hashlib
import re
import numpy as np
import pandas as pd
from PIL import Image as PILImage
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parent.parent
FONT = ROOT / "assets/fonts"
for name, file in [
    ("Body", "DejaVuSerif.ttf"),
    ("BodyBold", "DejaVuSerif-Bold.ttf"),
    ("Heading", "DejaVuSans.ttf"),
    ("HeadingBold", "DejaVuSans-Bold.ttf"),
    ("Mono", "DejaVuSansMono.ttf"),
]:
    pdfmetrics.registerFont(TTFont(name, str(FONT / file)))
pdfmetrics.registerFontFamily(
    "Body", normal="Body", bold="BodyBold", italic="Body", boldItalic="BodyBold"
)

WIDTH = A4[0] - 100
STYLES = {
    "Title": ParagraphStyle(
        "Title", fontName="HeadingBold", fontSize=22, leading=28, spaceAfter=12
    ),
    "Subtitle": ParagraphStyle(
        "Subtitle", fontName="Heading", fontSize=11, leading=16, spaceAfter=12
    ),
    "Section": ParagraphStyle(
        "Section",
        fontName="HeadingBold",
        fontSize=12,
        leading=16,
        spaceBefore=12,
        spaceAfter=7,
        keepWithNext=True,
    ),
    "Body": ParagraphStyle(
        "Body",
        fontName="Body",
        fontSize=9.8,
        leading=14,
        spaceAfter=7,
        allowWidows=0,
        allowOrphans=0,
        splitLongWords=True,
    ),
    "Table": ParagraphStyle("Table", fontName="Heading", fontSize=8.1, leading=11, spaceAfter=0),
    "TableHead": ParagraphStyle(
        "TableHead",
        fontName="HeadingBold",
        fontSize=8.1,
        leading=11,
        textColor=colors.HexColor("#243a50"),
    ),
    "Small": ParagraphStyle("Small", fontName="Heading", fontSize=8.3, leading=11, spaceAfter=7),
    "Reference": ParagraphStyle(
        "Reference", fontName="Heading", fontSize=8.1, leading=10.2, spaceAfter=3
    ),
}


def inline(text):
    text = escape(text)
    text = re.sub(r"`([^`]+)`", r'<font name="Mono" size="8.2">\1</font>', text)
    return text


def paragraph(text, style="Body"):
    return Paragraph(inline(text), STYLES[style])


def table(rows, widths=None):
    n = len(rows[0])
    if widths is None:
        proportions = {
            3: [0.31, 0.28, 0.41],
            4: [0.16, 0.27, 0.27, 0.30],
            5: [0.19, 0.15, 0.22, 0.22, 0.22],
            6: [0.12, 0.16, 0.16, 0.19, 0.18, 0.19],
        }.get(n, [1 / n] * n)
        widths = [WIDTH * x for x in proportions]
    cells = [
        [paragraph(cell, "TableHead" if i == 0 else "Table") for cell in row]
        for i, row in enumerate(rows)
    ]
    result = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#edf2f6")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#536777")),
                ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#d2d9df")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return result


def equation(expression):
    expression = (
        expression.replace(r"\hbox", r"\mathrm")
        .replace(r"\bar d", r"\bar{d}")
        .replace(r"\sqrt n", r"\sqrt{n}")
        .replace(r"\mathcal L", r"\mathcal{L}")
    )
    expression = re.sub(r"\\le\b", r"\\leq", expression)
    expression = re.sub(r"\\ge\b", r"\\geq", expression)
    buffer = BytesIO()
    math_to_image(
        "$" + expression + "$", buffer, prop=FontProperties(size=11), dpi=220, format="png"
    )
    buffer.seek(0)
    im = PILImage.open(buffer)
    w, h = im.size
    buffer.seek(0)
    display_width = min(WIDTH, w * 72 / 220)
    result = Image(buffer, width=display_width, height=display_width * h / w)
    result.hAlign = "CENTER"
    return result


class HistoryDocument(SimpleDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name == "Section":
            text = flowable.getPlainText()
            if text == "Contents":
                return
            key = "section" + hashlib.sha256(text.encode()).hexdigest()[:16]
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, 0, False)
            self.notify("TOCEntry", (0, text, self.page, key))


def page_frame(canvas, doc):
    canvas.setStrokeColor(colors.HexColor("#bfcbd4"))
    canvas.setLineWidth(0.4)
    canvas.line(50, A4[1] - 38, A4[0] - 50, A4[1] - 38)
    canvas.setFont("Heading", 8)
    canvas.setFillColor(colors.HexColor("#3c5061"))
    canvas.drawString(50, A4[1] - 30, "CONSERVATIVE FLUX LEARNING FOR BURGERS' EQUATION")
    canvas.setFont("Heading", 8)
    canvas.drawString(50, 29, "Development record and computational method")
    canvas.drawRightString(A4[0] - 50, 29, str(doc.page))


def parse_markdown(text):
    lines = text.splitlines()
    story = []
    i = 0
    contents_added = False
    reference_section = False
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("# "):
            story.append(paragraph(line[2:], "Title"))
            i += 1
            continue
        if line == "## Project development and computational decisions":
            story.append(paragraph("Development record - 28 November 2026", "Subtitle"))
            i += 1
            continue
        if line.startswith("## "):
            reference_section = line == "## Source record and method references"
            if not contents_added:
                story.append(Spacer(1, 12))
                story.append(paragraph("Study at a glance", "Subtitle"))
                overview = [
                    ["Physical problem", "Periodic, unforced viscous Burgers equation"],
                    ["Schemes", "Explicit Euler, semi-implicit Euler and backward Euler"],
                    ["Spatial learning", "One shared conservative face-flux network"],
                    ["Main flux", "Exact scalar Godunov flux; original unlearned Rusanov control"],
                    [
                        "Final sampling",
                        "Five fitting seeds and 64 fresh test profiles at each viscosity",
                    ],
                    [
                        "Step selection",
                        "Largest step meeting the 10% target with a 0.1%-noise gain of at most 10",
                    ],
                    [
                        "Computational measures",
                        "Accuracy, time step, repeated runtime and direct perturbation growth",
                    ],
                    [
                        "Payback definition",
                        "Data generation plus training, recovered through measured rollout savings",
                    ],
                ]
                story.append(table(overview, [118, WIDTH - 118]))
                story.append(Spacer(1, 12))
                story.append(
                    paragraph(
                        "Historical results, final scope decisions, numerical definitions and verification are recorded in sequence. "
                        "The accompanying project retains the original source and measured results.",
                        "Small",
                    )
                )
                story.append(PageBreak())
                story.append(paragraph("Contents", "Section"))
                toc = TableOfContents()
                toc.levelStyles = [
                    ParagraphStyle(
                        "ContentsEntry",
                        fontName="Heading",
                        fontSize=8.8,
                        leading=13,
                        leftIndent=0,
                        firstLineIndent=0,
                        spaceBefore=2,
                    )
                ]
                story.append(toc)
                story.append(PageBreak())
                contents_added = True
            story.append(paragraph(line[3:], "Section"))
            i += 1
            continue
        if line.startswith("$$"):
            expression = line[2:]
            if expression.endswith("$$"):
                expression = expression[:-2]
                i += 1
            else:
                i += 1
                while i < len(lines) and "$$" not in lines[i]:
                    expression += " " + lines[i].strip()
                    i += 1
                if i < len(lines):
                    expression += " " + lines[i].replace("$$", "").strip()
                    i += 1
            story.extend([Spacer(1, 4), equation(expression.strip()), Spacer(1, 10)])
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [x.strip() for x in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[:\- ]+", x or "-") for x in cells):
                    rows.append(cells)
                i += 1
            story.extend([table(rows), Spacer(1, 9)])
            continue
        if line.startswith("- "):
            items = [line[2:]]
            i += 1
            while (
                i < len(lines)
                and lines[i].strip()
                and not lines[i].lstrip().startswith(("- ", "##"))
            ):
                items.append(lines[i].strip())
                i += 1
            story.append(
                paragraph(" - " + " ".join(items), "Reference" if reference_section else "Body")
            )
            continue
        paragraph_lines = [line]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "$$", "|", "- "))
        ):
            paragraph_lines.append(lines[i].strip())
            i += 1
        story.append(
            paragraph(" ".join(paragraph_lines), "Reference" if reference_section else "Body")
        )
    return story


def execution_appendix(folder):
    folder = Path(folder)
    story = [PageBreak(), paragraph("Execution record of the current study", "Section")]
    progress = folder / "progress.json"
    complete = progress.exists() and json.loads(progress.read_text()) == [
        "data",
        "training",
        "validation",
        "evaluation",
        "stability",
        "summaries",
    ]
    if not complete:
        return story + [
            paragraph(
                "The complete study has not yet finished. No reduced verification result is presented as final evidence."
            )
        ]
    config = json.loads((folder / "run_metadata.json").read_text())["config"]
    story.append(
        paragraph(
            "The complete direct computational study finished with "
            + f"{len(config['training_seeds'])} fitting seeds, {len(config['profile_seeds']['test'])} final profile shapes, "
            + f"{len(config['viscosities'])} viscosities and {config['timing_repeats']} timing repetitions per profile. "
            + "The following table is calculated from the executed summary, not from the earlier pilot."
        )
    )
    summary = pd.read_csv(folder / "summary.csv")
    rows = [["Viscosity", "Scheme", "Learning", "Mean error", "Mean time", "Passes/model"]]
    for nu in config["viscosities"]:
        for solver in ("Explicit", "Semi-implicit", "Implicit"):
            for learning in ("none", "shared"):
                g = summary[
                    (summary.nu == nu)
                    & (summary.solver == solver)
                    & (summary.learning == learning)
                    & (summary.flux == "godunov")
                ]
                errors = g.mean_error.to_numpy()
                times = g.mean_seconds.to_numpy()
                error = (
                    f"{100*np.mean(errors):.3f}%" if np.isfinite(errors).all() else "unavailable"
                )
                runtime = (
                    f"{1000*np.mean(times):.3f} ms" if np.isfinite(times).all() else "unavailable"
                )
                low, high = g.passes.min(), g.passes.max()
                passes = f"{int(low)}" if low == high else f"{int(low)}-{int(high)}"
                rows.append(
                    [
                        f"{nu:g}",
                        solver,
                        "shared" if learning == "shared" else "off",
                        error,
                        runtime,
                        passes + "/" + str(len(config["profile_seeds"]["test"])),
                    ]
                )
    story.append(table(rows))
    story.append(Spacer(1, 7))
    story.append(
        paragraph(
            "Shared entries average the per-model means across fitting seeds. Pass counts remain per model. "
            "Unavailable means that a qualified complete comparison is not available; failed cases are not dropped. "
            "Detailed per-seed values, achieved steps, standard deviations and raw repetitions remain in the accompanying CSV tables.",
            "Small",
        )
    )
    schedules = pd.read_csv(folder / "schedules.csv")
    validation = pd.read_csv(folder / "validation.csv")
    rows = [
        [
            "Viscosity",
            "Scheme",
            "Learning",
            "Accuracy-only step",
            "Selected step",
            "Worst noise gain: accuracy-only / selected",
        ]
    ]

    def worst_gain(group, step):
        runs = group[np.isclose(group.dt, step)]
        if runs.noise_gain.isna().any() or not np.isfinite(runs.noise_gain).all():
            return "failed"
        return f"{runs.noise_gain.max():.3g}"

    for nu in config["viscosities"]:
        for solver in ("Explicit", "Semi-implicit", "Implicit"):
            for learning in ("none", "shared"):
                g = schedules[
                    (schedules.nu == nu)
                    & (schedules.solver == solver)
                    & (schedules.learning == learning)
                    & (schedules.flux == "godunov")
                ]
                v = validation[validation["method"].isin(g["method"]) & (validation.nu == nu)]
                steps = []
                for column in ("accuracy_only_dt", "dt"):
                    values = sorted(set(g[column].dropna()))
                    steps.append(
                        "none"
                        if g[column].isna().all()
                        else ", ".join(f"{x:g}" for x in values)
                        + (" (some none)" if g[column].isna().any() else "")
                    )
                gains = []
                for column in ("accuracy_only_dt", "dt"):
                    values = sorted(set(g[column].dropna()))
                    gains.append("-" if not values else ", ".join(worst_gain(v, x) for x in values))
                rows.append(
                    [
                        f"{nu:g}",
                        solver,
                        "shared" if learning == "shared" else "off",
                        steps[0],
                        steps[1],
                        " / ".join(gains),
                    ]
                )
    story.extend([paragraph("Noise-robust step selection", "Section"), table(rows)])
    story.append(Spacer(1, 7))
    changed = schedules[
        ~(
            (schedules.dt.isna() & schedules.accuracy_only_dt.isna())
            | np.isclose(schedules.dt, schedules.accuracy_only_dt)
        )
    ]
    story.append(
        paragraph(
            "Gains are the largest values over validation profiles and, for shared rows, over fitting seeds. "
            f"The limit is {config['noise_gain_limit']:g} at an initial noise of "
            f"{100 * config['noise_level']:g}% of the state norm. "
            f"The noise check changed {len(changed)} of {len(schedules)} frozen schedules; "
            "unchanged rows show the same step in both columns.",
            "Small",
        )
    )
    costs = pd.read_csv(folder / "break_even.csv")
    rows = [["Baseline", "Viscosity", "Scheme", "Models with finite payback", "Payback range"]]
    for (flux, nu, solver), g in costs.groupby(["baseline_flux", "nu", "solver"], sort=False):
        finite = g[g.status == "finite payback"].payback_rollouts
        extent = f"{int(finite.min())}-{int(finite.max())}" if len(finite) else "none"
        rows.append(
            [
                "Godunov" if flux == "godunov" else "original Rusanov",
                f"{nu:g}",
                solver,
                f"{len(finite)}/{len(g)}",
                extent,
            ]
        )
    story.extend([paragraph("Data-and-training payback", "Section"), table(rows)])
    story.append(Spacer(1, 7))
    story.append(
        paragraph(
            "A finite count requires a positive measured saving and the accuracy criterion "
            "on both sides. The range includes only rows with a finite payback; the number of such models is shown explicitly. "
            "The full table distinguishes unavailable accuracy comparisons from learned rollouts that are not faster.",
            "Small",
        )
    )
    statuses = costs.status.value_counts()
    story.append(
        paragraph(
            f"Of the {len(costs)} recorded model-and-baseline comparisons, "
            f"{int(statuses.get('finite payback',0))} have a finite payback estimate, "
            f"{int(statuses.get('no payback: learned rollout is not faster',0))} have no positive mean rollout saving, and "
            f"{int(statuses.get('accuracy comparison unavailable',0))} lack an accuracy-eligible comparison. "
            "These counts describe this fixed study and its 10% requirement. They do not establish a universal result for other meshes, tolerances or workloads."
        )
    )
    return story


def main():
    text = (ROOT / "docs/decision_history.md").read_text()
    destination = ROOT / "reports/decision_history.pdf"
    destination.parent.mkdir(exist_ok=True)
    doc = HistoryDocument(
        str(destination),
        pagesize=A4,
        leftMargin=50,
        rightMargin=50,
        topMargin=52,
        bottomMargin=48,
        title="Conservative flux learning: project development and computational decisions",
        author="",
        allowSplitting=True,
    )
    story = parse_markdown(text) + execution_appendix(ROOT / "results/computation_study")
    doc.multiBuild(story, onFirstPage=page_frame, onLaterPages=page_frame)
    print(destination)


if __name__ == "__main__":
    main()
