from pathlib import Path
from datetime import datetime
import re

from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth


W, H = A4
M = 32
GAP = 9

BG = "#07121B"
PANEL = "#10232B"
PANEL2 = "#132C32"
LINE = "#28505A"
GREEN = "#38F4B2"
CYAN = "#67DCE7"
WHITE = "#F0F8F8"
MUTED = "#9BB4BB"
YELLOW = "#F8D58B"
RED = "#FF7987"


def ink(hex_value):
    return HexColor(hex_value)


def txt(c, x, y, value, size=9, color=WHITE,
        bold=False, align="left", width=None):

    value = str(value if value is not None else "N/A")
    font = "Helvetica-Bold" if bold else "Helvetica"

    if width:
        original = value
        while (
            len(value) > 3
            and stringWidth(value, font, size) > width
        ):
            value = value[:-1]

        if value != original:
            while (
                value
                and stringWidth(
                    value + "...", font, size
                ) > width
            ):
                value = value[:-1]
            value += "..."

    c.setFont(font, size)
    c.setFillColor(ink(color))

    if align == "right":
        c.drawRightString(x, y, value)
    elif align == "center":
        c.drawCentredString(x, y, value)
    else:
        c.drawString(x, y, value)


def box(c, x, y, w, h, fill=PANEL,
        border=LINE, radius=9):

    c.setFillColor(ink(fill))

    if border:
        c.setStrokeColor(ink(border))

    c.roundRect(
        x, y, w, h, radius,
        fill=1,
        stroke=int(bool(border))
    )


def divider(c, x1, y1, x2, y2):
    c.setStrokeColor(ink(LINE))
    c.setLineWidth(0.6)
    c.line(x1, y1, x2, y2)


def get(data, key, default="N/A"):
    value = data.get(key)
    if value is None or value == "":
        return default
    return value


def percent(value):
    if value is None:
        return "N/A"

    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        match = re.search(
            r"\d+(?:\.\d+)?%",
            str(value)
        )
        return match.group(0) if match else "N/A"


def frame_file(item):
    if isinstance(item, dict):
        return (
            item.get("image_path")
            or item.get("frame_path")
            or item.get("path")
        )
    return item


def image(c, path, x, y, w, h):
    box(c, x, y, w, h, PANEL2, None, 5)

    if not path or not Path(str(path)).is_file():
        txt(
            c, x + w / 2, y + h / 2,
            "Not available", 8, MUTED,
            align="center"
        )
        return

    try:
        with Image.open(path) as img:
            img = img.convert("RGB")

            iw, ih = img.size
            scale = min(w / iw, h / ih)
            dw = iw * scale
            dh = ih * scale

            c.drawImage(
                ImageReader(img),
                x + (w - dw) / 2,
                y + (h - dh) / 2,
                dw, dh,
                mask="auto"
            )

    except Exception:
        txt(
            c, x + w / 2, y + h / 2,
            "Image unavailable", 8, MUTED,
            align="center"
        )


def header(c, page, title, report_id):
    c.setFillColor(ink(BG))
    c.rect(0, 0, W, H, fill=1, stroke=0)

    c.setFillColor(ink("#0B2028"))
    c.rect(
        0, H - 102, W, 102,
        fill=1, stroke=0
    )

    c.setFillColor(ink(GREEN))
    c.rect(
        32, H - 82, 4, 50,
        fill=1, stroke=0
    )

    txt(
        c, 48, H - 52,
        "VIGIL", 27, GREEN, True
    )

    txt(
        c, 49, H - 73,
        "AI FOR A TRUSTED TOMORROW",
        8, MUTED, True
    )

    txt(
        c, W - 32, H - 48,
        "FORENSIC ANALYSIS",
        10, WHITE, True, "right"
    )

    txt(
        c, W - 32, H - 69,
        f"VIDEO ID: {report_id}",
        8, MUTED, align="right"
    )

    txt(
        c, 32, H - 128,
        title, 16, WHITE, True
    )

    divider(c, 32, 35, W - 32, 35)

    txt(
        c, 32, 22,
        "VIGIL / VIDEO FORENSICS",
        8, MUTED, True
    )

    txt(
        c, W - 32, 22,
        f"{page} / 4",
        8, MUTED, True, "right"
    )


def metric(c, x, y, w, h, title, value,
           accent=GREEN):

    box(c, x, y, w, h)

    txt(
        c, x + 13, y + h - 21,
        title.upper(),
        8, MUTED, True,
        width=w - 22
    )

    txt(
        c, x + 13, y + 17,
        value, 19, accent, True,
        width=w - 22
    )


def section(c, y, title):
    txt(c, 32, y, title, 11, GREEN, True)


def page_one(c, data, report_id):
    header(
        c, 1,
        "Video authenticity assessment",
        report_id
    )

    prediction = str(
        get(data, "prediction", "UNKNOWN")
    ).upper()

    verdict_color = (
        GREEN if prediction == "REAL"
        else RED if prediction == "FAKE"
        else YELLOW
    )

    confidence = percent(data.get("confidence"))

    # Prediction card
    box(c, 32, H - 260, W - 64, 112)

    txt(
        c, 50, H - 175,
        "MODEL VERDICT", 9, MUTED, True
    )

    txt(
        c, 50, H - 221,
        prediction, 35, verdict_color, True
    )

    txt(
        c, 207, H - 186,
        "PREDICTION CONFIDENCE",
        9, MUTED, True
    )

    txt(
        c, 207, H - 220,
        confidence, 29, WHITE, True
    )

    box(
        c, 207, H - 239,
        340, 7, "#27434B", None, 3
    )

    try:
        ratio = max(
            0,
            min(1, float(data["confidence"]) / 100)
        )
    except (ValueError, TypeError, KeyError):
        ratio = 0

    if ratio:
        box(
            c, 207, H - 239,
            340 * ratio, 7,
            verdict_color, None, 3
        )

    # Summary metrics
    metric(
        c, 32, H - 349, 166, 73,
        "Test accuracy",
        percent(data.get("accuracy"))
    )

    metric(
        c, 214, H - 349, 166, 73,
        "F1 score",
        percent(data.get("f1_score")),
        CYAN
    )

    metric(
        c, 396, H - 349, 167, 73,
        "Compression",
        get(data, "compression_prediction"),
        YELLOW
    )

    # Video details
    section(c, H - 378, "VIDEO DETAILS")

    box(c, 32, H - 547, W - 64, 153)

    details = [
        ("File name", get(data, "filename")),
        ("Video ID", f"#{report_id}"),
        ("Duration", get(data, "duration")),
        ("Resolution", get(data, "resolution")),
        ("Frame rate", get(data, "fps")),
        ("Total frames", get(data, "frame_count")),
        ("File size", get(data, "file_size")),
        (
            "Sampled frames",
            len(data.get("frames") or [])
        ),
    ]

    for i, (name, value) in enumerate(details):
        col = i % 2
        row = i // 2

        x = 48 + col * 259
        y = H - 422 - row * 34

        txt(c, x, y, name, 8.5, MUTED)

        txt(
            c, x + 113, y,
            value, 8.5, WHITE, True,
            width=127
        )

        if row < 3:
            divider(
                c, x, y - 11,
                x + 240, y - 11
            )

    # Evaluation
    section(
        c, H - 574,
        "MODEL EVALUATION - HELD-OUT TEST SET"
    )

    box(c, 32, H - 673, W - 64, 83)

    evaluation = [
        ("Precision", data.get("precision")),
        ("Recall", data.get("recall")),
        (
            "Compression accuracy",
            data.get("compression_accuracy")
        ),
    ]

    for i, (name, value) in enumerate(evaluation):
        x = 49 + i * 175

        txt(
            c, x, H - 617,
            name.upper(), 8, MUTED, True,
            width=163
        )

        txt(
            c, x, H - 647,
            percent(value),
            19, WHITE, True
        )

    # Interpretation
    section(c, 137, "FINAL ASSESSMENT")

    box(c, 32, 69, W - 64, 56)

    txt(
        c, 45, 103,
        f"RESULT: {prediction}",
        11, verdict_color, True
    )

    txt(
        c, 45, 87,
        "Automated VIGIL classification; "
        "confidence is not proof of authenticity.",
        8, WHITE,
        width=W - 90
    )

    txt(
        c, 45, 75,
        "Page 2: frames. Page 3: attribution and evaluation. "
        "Page 4: timeline and reasons.",
        7, MUTED,
        width=W - 90
    )

    c.showPage()


def page_two(c, data, report_id):
    header(
        c, 2,
        "Frame-by-frame video evidence",
        report_id
    )

    frames = data.get("frames") or []

    txt(
        c, 32, H - 149,
        f"{len(frames)} SAMPLED FRAMES",
        10, GREEN, True
    )

    txt(
        c, W - 32, H - 149,
        "SOURCE VIDEO TIMESTAMPS",
        8, MUTED, align="right"
    )

    columns = 4
    rows = max(
        1,
        (len(frames) + columns - 1) // columns
    )

    cell_w = (
        W - 64 - 3 * GAP
    ) / columns

    row_gap = 9
    available_h = H - 230

    cell_h = min(
        119,
        (
            available_h - (rows - 1) * row_gap
        ) / rows
    )

    if cell_h < 36:
        raise ValueError(
            "Too many frames to fit legibly "
            "on one A4 page."
        )

    top = H - 165

    for i, item in enumerate(frames):
        row = i // columns
        col = i % columns

        x = 32 + col * (cell_w + GAP)

        y = (
            top
            - cell_h
            - row * (cell_h + row_gap)
        )

        box(c, x, y, cell_w, cell_h)

        image(
            c,
            frame_file(item),
            x + 5,
            y + 24,
            cell_w - 10,
            cell_h - 29
        )

        txt(
            c, x + 8, y + 10,
            f"FRAME {i + 1:02d}",
            8, GREEN, True
        )

        timestamp = (
            item.get("timestamp", 0)
            if isinstance(item, dict)
            else 0
        )

        try:
            stamp = f"{float(timestamp):.2f}s"
        except (ValueError, TypeError):
            stamp = "N/A"

        txt(
            c, x + cell_w - 8,
            y + 10,
            stamp, 8, MUTED,
            align="right"
        )

    txt(
        c, 32, 49,
        "All sampled frames are shown with "
        "their source-video timestamps.",
        8, MUTED,
        width=W - 64
    )

    c.showPage()


def page_three(c, data, report_id):
    header(
        c, 3,
        "Face-focused model attribution",
        report_id
    )

    method = get(
        data,
        "explanation_method",
        get(data, "gradcam_status", "Not generated")
    )

    txt(
        c, 32, H - 149,
        f"METHOD: {method}",
        9, CYAN, True,
        width=W - 64
    )

    images = [
        (
            data.get("gradcam_original"),
            "ORIGINAL FRAME"
        ),
        (
            data.get("gradcam_heatmap"),
            "FACE ATTRIBUTION"
        ),
        (
            data.get("gradcam_overlay"),
            "ATTRIBUTION OVERLAY"
        ),
    ]

    card_w = (
        W - 64 - 18
    ) / 3

    for i, (path, name) in enumerate(images):
        x = 32 + i * (card_w + 9)
        y = H - 371

        box(c, x, y, card_w, 198)

        image(
            c, path,
            x + 6,
            y + 28,
            card_w - 12,
            158
        )

        txt(
            c, x + 8, y + 11,
            name, 8, GREEN, True,
            width=card_w - 16
        )

    # Explanation
    box(c, 32, H - 430, W - 64, 43)

    txt(
        c, 46, H - 405,
        "Colors show Grad-CAM sensitivity of the forgery "
        "network on the detected face crop.",
        9, WHITE,
        width=W - 90
    )

    txt(
        c, 46, H - 420,
        "Highlighted pixels are not verified "
        "manipulation locations.",
        9, MUTED,
        width=W - 90
    )

    # Performance
    section(
        c, H - 466,
        "HELD-OUT TEST PERFORMANCE"
    )

    metric(
        c, 32, H - 556, 166, 72,
        "Accuracy",
        percent(data.get("accuracy"))
    )

    metric(
        c, 214, H - 556, 166, 72,
        "Compression accuracy",
        percent(data.get("compression_accuracy")),
        CYAN
    )

    metric(
        c, 396, H - 556, 167, 72,
        "F1 score",
        percent(data.get("f1_score")),
        YELLOW
    )

    # Confusion matrix
    section(c, H - 588, "CONFUSION MATRIX")

    box(c, 32, 105, W - 64, 133)

    matrix = data.get("confusion_matrix") or [
        ["N/A", "N/A"],
        ["N/A", "N/A"]
    ]

    txt(
        c, 242, 215,
        "PREDICTED REAL",
        8, MUTED, True, "center"
    )

    txt(
        c, 415, 215,
        "PREDICTED FAKE",
        8, MUTED, True, "center"
    )

    for row in range(2):
        y = 164 - row * 47

        txt(
            c, 47, y + 13,
            "ACTUAL REAL"
            if row == 0
            else "ACTUAL FAKE",
            8, MUTED, True
        )

        for col in range(2):
            x = 179 + col * 173
            correct = row == col

            box(
                c, x, y, 150, 37,
                "#173B3B" if correct
                else "#3A302D",
                None, 6
            )

            txt(
                c, x + 75, y + 12,
                matrix[row][col],
                15,
                GREEN if correct else YELLOW,
                True, "center"
            )

    txt(
        c, 32, 78,
        "Evaluation metrics describe the "
        "held-out test set, not the uploaded video.",
        8, MUTED,
        width=W - 64
    )

    c.showPage()


def page_four(c, data, report_id):
    from reportlab.lib.utils import simpleSplit

    header(
        c, 4,
        "Forgery timeline and reasons",
        report_id
    )

    timeline = data.get("timeline")

    section(c, H - 150, "TASK 3 - FORGERY TIMELINE (TEMPORAL LOCALIZATION)")

    cx, cy, cw, ch = 32, H - 340, W - 64, 175

    box(c, cx, cy, cw, ch)

    threshold = 0.40

    if not timeline or not timeline.get("points"):
        txt(
            c, cx + cw / 2, cy + ch / 2,
            "Timeline not available for this video.",
            9, MUTED, align="center"
        )

    else:
        points = timeline["points"]
        threshold = float(timeline.get("threshold", 0.40))

        t_end = max(float(p["end"]) for p in points) or 1.0

        x0, y0 = cx + 45, cy + 28
        pw, ph = cw - 65, ch - 65

        def X(t):
            return x0 + float(t) / t_end * pw

        def Y(p):
            return y0 + float(p) * ph

        # 1. Visual Legend at top of box
        c.setFillColor(ink(GREEN))
        c.rect(x0, cy + ch - 16, 8, 8, fill=1, stroke=0)
        txt(c, x0 + 12, cy + ch - 15, "Authentic (<40%)", 7, MUTED)

        c.setFillColor(ink(RED))
        c.rect(x0 + 95, cy + ch - 16, 8, 8, fill=1, stroke=0)
        txt(c, x0 + 107, cy + ch - 15, "Suspicious (>=40%)", 7, MUTED)

        c.setStrokeColor(ink(RED))
        c.setLineWidth(1)
        c.setDash(3, 2)
        c.line(x0 + 205, cy + ch - 12, x0 + 225, cy + ch - 12)
        c.setDash()
        txt(c, x0 + 230, cy + ch - 15, f"Threshold ({threshold*100:.0f}%)", 7, RED)

        # 2. Timeline Track Bar (Chronological Scrubber)
        bar_y = cy + ch - 30
        bar_h = 9
        for p in points:
            hot = float(p["p_fake"]) >= threshold
            c.setFillColor(ink(RED if hot else GREEN))
            c.setFillAlpha(0.75)
            c.rect(X(p["start"]), bar_y, X(p["end"]) - X(p["start"]), bar_h, fill=1, stroke=0)
        c.setFillAlpha(1)
        txt(c, x0 - 6, bar_y + 2, "TRACK", 6, MUTED, align="right")

        # 3. Grid lines & Levels
        for level, label in [(0.0, "0%"), (0.4, f"{threshold*100:.0f}%"), (1.0, "100%")]:
            is_thr = abs(level - threshold) < 0.01
            c.setStrokeColor(ink(RED if is_thr else LINE))
            c.setLineWidth(0.8 if is_thr else 0.5)
            if is_thr:
                c.setDash(4, 3)
            else:
                c.setDash()
            c.line(x0, Y(level), x0 + pw, Y(level))
            c.setDash()
            txt(c, x0 - 6, Y(level) - 3, label, 7, RED if is_thr else MUTED, align="right")

        # 4. Shaded Areas Under Windows
        for p in points:
            hot = float(p["p_fake"]) >= threshold
            c.setFillColor(ink(RED if hot else GREEN))
            c.setFillAlpha(0.20)
            c.rect(
                X(p["start"]), y0,
                X(p["end"]) - X(p["start"]),
                float(p["p_fake"]) * ph,
                fill=1, stroke=0
            )
        c.setFillAlpha(1)

        # 5. Connect points with smooth white curve line
        c.setStrokeColor(ink(WHITE))
        c.setLineWidth(1.4)
        path = c.beginPath()
        for i, p in enumerate(points):
            mx = X((float(p["start"]) + float(p["end"])) / 2)
            my = Y(p["p_fake"])
            if i == 0:
                path.moveTo(mx, my)
            else:
                path.lineTo(mx, my)
        c.drawPath(path, stroke=1, fill=0)

        # 6. Distinct circular marker dots
        for p in points:
            mx = X((float(p["start"]) + float(p["end"])) / 2)
            my = Y(p["p_fake"])
            hot = float(p["p_fake"]) >= threshold
            c.setFillColor(ink(RED if hot else GREEN))
            c.circle(mx, my, 2.5, fill=1, stroke=0)

        # 7. X-Axis Time Ticks
        for fraction in (0, 0.25, 0.5, 0.75, 1):
            t_val = fraction * t_end
            txt(c, X(t_val), cy + 10, f"{t_val:.1f}s", 7, MUTED, align="center")
        txt(c, x0 + pw / 2, cy + 2, "Video Timeline in Seconds", 6.5, MUTED, align="center")

    if timeline and timeline.get("points"):
        segments = [p for p in timeline["points"] if float(p["p_fake"]) >= threshold]
        peak_pct = timeline.get("peak", 0) * 100
        mean_pct = timeline.get("mean", 0) * 100

        if segments:
            summary = "Suspicious Segments Detected (>=40%): " + ", ".join(
                f"{float(s['start']):.1f}s - {float(s['end']):.1f}s (P(Fake): {float(s['p_fake'])*100:.0f}%)"
                for s in segments
            )
            color_sum = RED
        else:
            summary = f"No windows exceeded the {threshold * 100:.0f}% threshold. Authentic temporal consistency confirmed."
            color_sum = GREEN

        txt(
            c, 32, cy - 16, summary,
            8.5, color_sum, True, width=W - 64
        )

        txt(
            c, 32, cy - 28,
            f"Evaluated over {timeline.get('n_windows', len(points))} overlapping windows | Peak: {peak_pct:.1f}% | Mean: {mean_pct:.1f}% | Threshold: {threshold*100:.0f}%.",
            7.5, MUTED, width=W - 64
        )

    section(c, cy - 62, "REASONS / EVIDENCE")

    y = cy - 80
    reasons = data.get("reasons") or []

    if not reasons:
        txt(c, 32, y, "No reasons available for this analysis.", 8.5, MUTED)

    for reason in reasons:
        lines = simpleSplit(
            "- " + str(reason), "Helvetica", 8.5, W - 70
        )

        if y - 11 * len(lines) < 168:
            txt(c, 32, y, "(see the dashboard for the full text)", 8, MUTED)
            break

        for line in lines:
            txt(c, 36, y, line, 8.5, WHITE)
            y -= 11

        y -= 3

    panels = (data.get("evidence_panels") or [])[:3]

    section(c, 146, "ATTENTION EVIDENCE (face crop | attention map)")

    card_w = (W - 64 - 18) / 3

    for i in range(3):
        x = 32 + i * (card_w + 9)

        path = panels[i] if i < len(panels) else None

        image(c, path, x, 56, card_w, 80)

    txt(
        c, 32, 44,
        "Attention maps show where the network looked; "
        "they are not proof of a specific manipulation.",
        7.5, MUTED, width=W - 64
    )

    c.showPage()


def generate_forensic_report(report_data, output_path):
    """
    Main function called by backend/app.py.
    """

    data = report_data or {}

    output = Path(output_path)
    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    video_id = get(
        data, "video_id", get(data, "analysis_id", get(data, "report_id", "N/A"))
    )
    if isinstance(video_id, str) and "/" in video_id:
        video_id = video_id.split("/")[0]

    c = canvas.Canvas(
        str(output),
        pagesize=A4,
        pageCompression=1
    )

    c.setTitle(
        f"VIGIL Forensic Report - Video {video_id}"
    )

    c.setAuthor(
        "VIGIL Deepfake Detection System"
    )

    page_one(c, data, video_id)
    page_two(c, data, video_id)
    page_three(c, data, video_id)
    page_four(c, data, video_id)

    c.save()

    print(
        f"[VIGIL] Attractive forensic PDF generated: "
        f"{output}"
    )

    return str(output)