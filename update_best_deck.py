from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation


ROOT = Path("/Users/amlfarhad/Downloads/Hackathon")
DECK = ROOT / "A-Lightweight-Hybrid-System-for-Doppelganger-Prediction.pptx"
BACKUP = ROOT / "A-Lightweight-Hybrid-System-for-Doppelganger-Prediction.backup-before-final-refresh.pptx"
ASSET_DIR = ROOT / "_deck_assets"


BG = "#040507"
INK = "#FAEBEB"
MUTED = "#FFE5E5"
ACCENT = "#F27373"
ACCENT_2 = "#FF8A8A"
SOFT = "#740B0B"
SOFT_2 = "#3B0909"
LINE = "#C86A6A"
WHITE = "#1A0A0A"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates += [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        ]
    else:
        candidates += [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT_H1 = load_font(72, bold=True)
FONT_H2 = load_font(54, bold=True)
FONT_BODY = load_font(34, bold=False)
FONT_SMALL = load_font(28, bold=False)
FONT_CAP = load_font(26, bold=True)


def draw_box(draw: ImageDraw.ImageDraw, xy, fill, outline=LINE, radius=30, width=3):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def fit_multiline_text(draw, box, text, font, fill=INK, align="center", pad=22):
    x0, y0, x1, y1 = box
    max_width = x1 - x0 - 2 * pad
    lines = []
    for raw_line in text.split("\n"):
        words = raw_line.split()
        if not words:
            lines.append("")
            continue
        cur = words[0]
        for word in words[1:]:
            test = cur + " " + word
            bbox = draw.multiline_textbbox((0, 0), test, font=font)
            if bbox[2] - bbox[0] <= max_width:
                cur = test
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)
    wrapped = "\n".join(lines)
    bbox = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=8, align=align)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = x0 + (x1 - x0 - tw) / 2 if align == "center" else x0 + pad
    ty = y0 + (y1 - y0 - th) / 2
    draw.multiline_text((tx, ty), wrapped, font=font, fill=fill, spacing=8, align=align)


def draw_arrow(draw, start, end, fill=ACCENT, width=10, head=20):
    sx, sy = start
    ex, ey = end
    draw.line((sx, sy, ex, ey), fill=fill, width=width)
    if abs(ex - sx) >= abs(ey - sy):
        sign = 1 if ex >= sx else -1
        pts = [(ex, ey), (ex - sign * head, ey - head / 2), (ex - sign * head, ey + head / 2)]
    else:
        sign = 1 if ey >= sy else -1
        pts = [(ex, ey), (ex - head / 2, ey - sign * head), (ex + head / 2, ey - sign * head)]
    draw.polygon(pts, fill=fill)


def draw_poly_arrow(draw, points, fill=ACCENT, width=10, head=20):
    for a, b in zip(points, points[1:]):
        draw.line((a[0], a[1], b[0], b[1]), fill=fill, width=width)
    sx, sy = points[-2]
    ex, ey = points[-1]
    if abs(ex - sx) >= abs(ey - sy):
        sign = 1 if ex >= sx else -1
        pts = [(ex, ey), (ex - sign * head, ey - head / 2), (ex - sign * head, ey + head / 2)]
    else:
        sign = 1 if ey >= sy else -1
        pts = [(ex, ey), (ex - head / 2, ey - sign * head), (ex + head / 2, ey - sign * head)]
    draw.polygon(pts, fill=fill)


def draw_elbow_arrow(draw, start, end, via_x=None, via_y=None, fill=ACCENT, width=10, head=20):
    sx, sy = start
    ex, ey = end
    if via_x is not None:
        points = [(sx, sy), (via_x, sy), (via_x, ey), (ex, ey)]
    elif via_y is not None:
        points = [(sx, sy), (sx, via_y), (ex, via_y), (ex, ey)]
    else:
        raise ValueError("draw_elbow_arrow requires via_x or via_y")
    draw_poly_arrow(draw, points, fill=fill, width=width, head=head)


def make_architecture_diagram(path: Path):
    img = Image.new("RGB", (1800, 2700), BG)
    draw = ImageDraw.Draw(img)

    fit_multiline_text(draw, (120, 80, 1680, 240), "Hybrid System Overview", FONT_H1, fill=INK)

    input_box = (220, 300, 1580, 610)
    draw_box(draw, input_box, SOFT_2, outline=ACCENT_2)
    fit_multiline_text(
        draw,
        input_box,
        "Survey Responses + Survey Labels\nKnown people, latent traits, and anchor signals",
        FONT_BODY,
    )

    b1 = (250, 820, 1550, 1150)
    b2 = (250, 1320, 1550, 1700)
    b3 = (250, 1880, 1550, 2260)
    draw_box(draw, b1, WHITE, outline=ACCENT, width=5)
    draw_box(draw, b2, WHITE, outline=ACCENT, width=5)
    draw_box(draw, b3, WHITE, outline=ACCENT, width=5)

    fit_multiline_text(draw, (320, 860, 1480, 950), "1. Psychometric Backbone", FONT_H2, fill=ACCENT_2)
    fit_multiline_text(
        draw,
        (320, 965, 1480, 1115),
        "Builds person representations from latent traits,\nderived dimensions, and survey anchors.",
        FONT_BODY,
    )

    fit_multiline_text(draw, (320, 1360, 1480, 1450), "2. Semantic Interpreter", FONT_H2, fill=ACCENT_2)
    fit_multiline_text(
        draw,
        (320, 1465, 1480, 1660),
        "Turns unseen questions into trait relevance,\ncue importance, and source-aware signals.",
        FONT_BODY,
    )

    fit_multiline_text(draw, (320, 1920, 1480, 2010), "3. Statistical Closer", FONT_H2, fill=ACCENT_2)
    fit_multiline_text(
        draw,
        (320, 2025, 1480, 2220),
        "Stabilizes the structured signals into final predictions\nand targeted reranking on weak blocks.",
        FONT_BODY,
    )

    out_box = (390, 2410, 1410, 2605)
    draw_box(draw, out_box, SOFT, outline=ACCENT_2, width=4)
    fit_multiline_text(draw, out_box, "Final Predictions\n0.1638 corr / 59.1% acc", FONT_H2, fill=INK)

    draw_arrow(draw, (900, 610), (900, 820))
    draw_arrow(draw, (900, 1150), (900, 1320))
    draw_arrow(draw, (900, 1700), (900, 1880))
    draw_arrow(draw, (900, 2260), (900, 2410))

    img.save(path)


def make_backbone_diagram(path: Path):
    img = Image.new("RGB", (1400, 1900), BG)
    draw = ImageDraw.Draw(img)

    fit_multiline_text(draw, (80, 50, 1320, 170), "Backbone Scoring Pipeline", FONT_H1, fill=INK)

    top = [
        ((90, 230, 640, 470), "Survey 1\nDemographics + politics"),
        ((760, 230, 1310, 470), "Survey 2/3\nBehavior + psychometrics"),
    ]
    for box, text in top:
        draw_box(draw, box, SOFT_2, outline=ACCENT_2, width=4)
        fit_multiline_text(draw, box, text, FONT_BODY)

    mid = [
        ((120, 620, 610, 900), "Latent Traits\nopenness, discipline,\nreflection, prosociality"),
        ((790, 620, 1280, 900), "Derived Dimensions\nvisibility, skepticism,\nimage-awareness, fairness"),
    ]
    for box, text in mid:
        draw_box(draw, box, WHITE, outline=ACCENT, width=4)
        fit_multiline_text(draw, box, text, FONT_BODY)

    anchor = (250, 1020, 1150, 1260)
    option = (250, 1380, 1150, 1620)
    out = (250, 1710, 1150, 1845)
    draw_box(draw, anchor, SOFT, outline=ACCENT, width=4)
    draw_box(draw, option, WHITE, outline=ACCENT, width=4)
    draw_box(draw, out, SOFT_2, outline=ACCENT_2, width=4)
    fit_multiline_text(draw, anchor, "Survey Anchors + Neighbor Signals", FONT_H2, fill=ACCENT_2)
    fit_multiline_text(draw, option, "Option Scoring per Person", FONT_H2, fill=ACCENT_2)
    fit_multiline_text(draw, out, "Answer distribution, not just one hard label", FONT_BODY, fill=INK)

    draw_arrow(draw, (365, 470), (365, 620))
    draw_arrow(draw, (1035, 470), (1035, 620))
    # Route the combined mid-layer signal cleanly into the anchor block.
    draw_elbow_arrow(draw, (610, 760), (700, 1020), via_x=700)
    draw.line((700, 760, 790, 760), fill=ACCENT, width=10)
    draw_arrow(draw, (700, 1260), (700, 1380))
    draw_arrow(draw, (700, 1620), (700, 1710))

    img.save(path)


def make_semantic_diagram(path: Path):
    img = Image.new("RGB", (1800, 2700), BG)
    draw = ImageDraw.Draw(img)

    fit_multiline_text(draw, (100, 70, 1700, 220), "Semantic Interpretation + Closing", FONT_H1, fill=INK)

    q_box = (220, 280, 1580, 540)
    draw_box(draw, q_box, SOFT_2, outline=ACCENT_2, width=4)
    fit_multiline_text(draw, q_box, "Unseen question text + article/source context", FONT_H2)

    semantic = (220, 740, 1580, 1180)
    draw_box(draw, semantic, WHITE, outline=ACCENT, width=5)
    fit_multiline_text(draw, (300, 780, 1500, 860), "Semantic Packet", FONT_H2, fill=ACCENT_2)
    fit_multiline_text(
        draw,
        (300, 875, 1500, 1120),
        "Trait weights\nCue importance\nSource-sensitive trust/share signals\nQuestion-type flags",
        FONT_BODY,
    )

    closer = (220, 1390, 1580, 1800)
    draw_box(draw, closer, WHITE, outline=ACCENT, width=5)
    fit_multiline_text(draw, (300, 1430, 1500, 1510), "Closer + Targeted Reranking", FONT_H2, fill=ACCENT_2)
    fit_multiline_text(
        draw,
        (300, 1525, 1500, 1740),
        "Combines backbone option scores with semantic packet,\nthen stabilizes the hardest blocks instead of rewriting everything.",
        FONT_BODY,
    )

    blocks = [
        ((220, 1990, 760, 2260), "Article-grid behavior\nbiggest late correlation jump"),
        ((1040, 1990, 1580, 2260), "Source trust\nsecond late correlation jump"),
    ]
    for box, text in blocks:
        draw_box(draw, box, SOFT, outline=ACCENT, width=4)
        fit_multiline_text(draw, box, text, FONT_BODY)

    out_box = (420, 2415, 1380, 2605)
    draw_box(draw, out_box, SOFT_2, outline=ACCENT_2, width=4)
    fit_multiline_text(draw, out_box, "Stable final answer for each person-question pair", FONT_BODY)

    draw_arrow(draw, (900, 540), (900, 740))
    draw_arrow(draw, (900, 1180), (900, 1390))
    # Split the closer output into the two lower blocks with continuous elbows.
    draw_elbow_arrow(draw, (900, 1800), (490, 1990), via_y=1935)
    draw_elbow_arrow(draw, (900, 1800), (1310, 1990), via_y=1935)
    draw_arrow(draw, (900, 2260), (900, 2415))

    img.save(path)


def replace_picture(slide, old_shape, image_path: Path):
    left, top, width, height = old_shape.left, old_shape.top, old_shape.width, old_shape.height
    old_shape._element.getparent().remove(old_shape._element)
    slide.shapes.add_picture(str(image_path), left, top, width=width, height=height)


def remove_gamma_watermarks(prs: Presentation):
    for layout in prs.slide_layouts:
        for shape in list(layout.shapes):
            if (
                shape.shape_type == 13
                and shape.left == 12839215
                and shape.top == 7749540
                and shape.width == 1722605
                and shape.height == 411480
            ):
                shape._element.getparent().remove(shape._element)


def set_text(shape, text: str):
    tf = shape.text_frame
    if not tf.paragraphs:
        shape.text = text
        return
    paragraphs = text.split("\n")
    while len(tf.paragraphs) < len(paragraphs):
        tf.add_paragraph()
    for p_idx, p in enumerate(tf.paragraphs):
        target = paragraphs[p_idx] if p_idx < len(paragraphs) else ""
        if p.runs:
            p.runs[0].text = target
            for run in p.runs[1:]:
                run.text = ""
        else:
            p.text = target


def find_shape_containing(slide, needle: str):
    for shape in slide.shapes:
        if hasattr(shape, "text") and shape.text and needle in shape.text:
            return shape
    raise KeyError(f"Could not find shape containing {needle!r}")


def find_shape_any(slide, needles):
    for needle in needles:
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text and needle in shape.text:
                return shape
    raise KeyError(f"Could not find shape containing any of {needles!r}")


def main():
    ASSET_DIR.mkdir(exist_ok=True)
    if not BACKUP.exists():
        shutil.copy2(DECK, BACKUP)

    arch = ASSET_DIR / "diagram_architecture.png"
    backbone = ASSET_DIR / "diagram_backbone.png"
    semantic = ASSET_DIR / "diagram_semantic.png"
    make_architecture_diagram(arch)
    make_backbone_diagram(backbone)
    make_semantic_diagram(semantic)

    prs = Presentation(str(DECK))
    remove_gamma_watermarks(prs)

    # Slide 1
    s1 = prs.slides[0]
    set_text(find_shape_any(s1, ["0.1554", "0.1638"]), "0.1638")
    set_text(find_shape_any(s1, ["59.3%", "59.1%"]), "59.1%")
    set_text(
        find_shape_any(s1, ["Final chosen submission", "Final best submission"]),
        "Final best submission: article-grid latent reranking + source-trust reranking pushed the hybrid to a 0.1638 correlation score.",
    )

    # Slide 4
    s4 = prs.slides[3]
    replace_picture(s4, s4.shapes[0], arch)
    set_text(find_shape_any(s4, ["Survey data becomes latent traits", "Survey data becomes person representations", "Survey data becomes"]), "Survey data becomes latent traits, derived dimensions, and option-score traces")
    set_text(find_shape_any(s4, ["Question wording becomes cue importance", "Question semantics become trait-relevance", "Question semantics become"]), "Question wording becomes cue importance, source-sensitive trust, and reranking signals")
    set_text(find_shape_any(s4, ["Structured signals become stable final predictions", "Structured signals convert to stable final predictions", "Structured signals convert"]), "Structured signals become stable final predictions through selective closing")

    # Slide 5
    s5 = prs.slides[4]
    replace_picture(s5, s5.shapes[3], backbone)
    set_text(
        find_shape_any(s5, ["Our core model converts survey responses", "Our core model builds"]),
        "Our core model converts survey responses into latent traits, derived dimensions, and anchor signals. It then scores every answer option per person instead of jumping straight to a hard label.",
    )
    set_text(find_shape_any(s5, ["Lightweight and interpretable | Person-specific differentiation | Stable option-score traces", "Lightweight and interpretable"]), "Lightweight and interpretable | Person-specific differentiation | Stable option-score traces")
    set_text(
        find_shape_containing(s5, "Key strength:"),
        "Key strength: This backbone gave us a reusable person model that every later gain depended on.",
    )

    # Slide 6
    s6 = prs.slides[5]
    replace_picture(s6, s6.shapes[0], semantic)
    set_text(
        find_shape_any(s6, ["Translates unseen wording", "Interprets unseen wording"]),
        "Translates unseen wording into trait weights, cue importance, and source-sensitive trust/share signals. It acts as a translator, not a free-form answer generator.",
    )
    set_text(
        find_shape_any(s6, ["Uses structured closing", "Uses stacked prediction"]),
        "Uses structured closing and targeted reranking so semantic gains help where the backbone is weakest without destabilizing everything else.",
    )
    set_text(
        find_shape_containing(s6, "Synthesis:"),
        "Synthesis: semantics tells us what matters in the question; the closer makes that usable at scale while preserving person ranking.",
    )

    # Slide 7
    s7 = prs.slides[6]
    set_text(find_shape_any(s7, ["Fixed question identity collisions"]), "Fixed question identity collisions")
    set_text(find_shape_any(s7, ["Prompt variants were no longer merged into the same question bucket", "Prompt variants were no longer merged incorrectly"]), "Prompt variants were no longer merged into the same question bucket")
    set_text(find_shape_any(s7, ["Reduced answer collapse"]), "Reduced answer collapse")
    set_text(find_shape_any(s7, ["Restored spread where the system had become too midpoint-heavy", "Restored spread"]), "Restored spread where the system had become too midpoint-heavy")
    set_text(find_shape_any(s7, ["Re-ranked the article grid with a", "Used semantic rescue selectively"]), "Re-ranked the article grid with a behavior latent")
    set_text(find_shape_any(s7, ["This was the biggest late jump in news-sharing correlation", "Only on rows where question meaning was truly the bottleneck"]), "This was the biggest late jump in news-sharing correlation")
    set_text(find_shape_any(s7, ["Re-ranked source trust with a trust latent", "Recovered mixed reused-ID information-sharing rows"]), "Re-ranked source trust with a trust latent")
    set_text(find_shape_any(s7, ["This produced the second biggest late jump on the board", "With targeted semantic intervention"]), "This produced the second biggest late jump on the board")
    set_text(
        find_shape_containing(s7, "Key takeaway:"),
        "Key takeaway: The biggest gains came from structural fixes and targeted latent reranking, not from making the model bigger.",
    )

    # Slide 8
    s8 = prs.slides[7]
    set_text(find_shape_any(s8, ["Final chosen submission", "Article-grid + trust rerank finale"]), "Article-grid + trust rerank finale")
    set_text(find_shape_any(s8, ["0.1554 corr / 59.3% acc", "0.1638 corr / 59.1% acc"]), "0.1638 corr / 59.1% acc")
    set_text(
        find_shape_containing(s8, "Once the structural bottlenecks were fixed"),
        "Once the structural bottlenecks were fixed, the last gains came from targeted reranking on the biggest weak blocks.",
    )

    # Slide 9
    s9 = prs.slides[8]
    set_text(find_shape_any(s9, ["0.1554", "0.1638"]), "0.1638")
    set_text(find_shape_any(s9, ["59.3%", "59.1%"]), "59.1%")
    set_text(find_shape_any(s9, ["0.276", "0.277"]), "0.277")
    set_text(find_shape_any(s9, ["0.334", "0.338"]), "0.338")
    set_text(find_shape_any(s9, ["0.091", "0.098"]), "0.098")
    set_text(find_shape_any(s9, ["56.9%", "57.0%"]), "57.0%")
    set_text(find_shape_any(s9, ["0.127", "0.153"]), "0.153")
    set_text(find_shape_any(s9, ["68.1%", "68.5%"]), "68.5%")
    set_text(find_shape_any(s9, ["59.0%", "58.9%"]), "58.9%")
    set_text(find_shape_any(s9, ["0.052", "0.067"]), "0.067")
    set_text(
        find_shape_containing(s9, "Interpretation:"),
        "Interpretation: the system was strongest where person structure was clear and improved most when we selectively reranked the hardest media behavior blocks.",
    )

    # Slide 10
    s10 = prs.slides[9]
    set_text(
        find_shape_containing(s10, "Our main win:"),
        "Our main win: building a lightweight hybrid that kept climbing because every module stayed interpretable and swappable.",
    )
    set_text(
        find_shape_containing(s10, "Future work:"),
        "Future work: stronger preference and information-sharing ranking, because those remained the last major weak blocks.",
    )

    prs.save(str(DECK))


if __name__ == "__main__":
    main()
