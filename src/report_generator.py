"""In-memory CSV and ReportLab PDF report generation for NoticeLens analyses."""

import csv
from datetime import datetime
import io
from typing import Any
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import DEFAULT_TIMEZONE


def _sanitize_for_pdf(value: Any) -> str:
    """Convert text safely for ReportLab Helvetica rendering with XML escaping."""
    if value is None:
        return "Not specified"
    text = str(value).strip()
    if not text:
        return "Not specified"

    # Replace common non-Latin-1 punctuation/currency symbols cleanly
    replacements = {
        "₹": "INR ",
        "–": "-",
        "—": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "•": "*",
        "≥": ">=",
        "≤": "<=",
    }
    for src_ch, dst_ch in replacements.items():
        text = text.replace(src_ch, dst_ch)

    # Encode/decode gracefully so rare non-Latin-1 glyphs never crash ReportLab
    text = text.encode("latin-1", errors="replace").decode("latin-1")
    escaped = escape(text)
    return escaped.replace("\n", "<br/>")


def _wrap_cell(text: Any, style: ParagraphStyle) -> Paragraph:
    """Wrap cell content inside a Paragraph for automatic line wrapping in Tables."""
    return Paragraph(_sanitize_for_pdf(text), style)


def _styled_table(
    rows: list[list[Any]],
    col_widths: list[float],
    header_bg: colors.Color = colors.HexColor("#1E3A8A"),
) -> Table:
    """Build a cleanly padded ReportLab table with repeating header row."""
    table = Table(rows, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
                ("TOPPADDING", (0, 0), (-1, 0), 6),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 1), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 5),
            ]
        )
    )
    return table


def generate_csv_report(analysis: dict[str, Any]) -> bytes:
    """Serialize structured notice analysis into a UTF-8 CSV byte payload."""
    if not isinstance(analysis, dict):
        raise TypeError("analysis must be a dictionary.")

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["field_type", "value", "source_sentence"])

    writer.writerow(["category", analysis.get("category", "Unknown"), ""])
    writer.writerow(["confidence", analysis.get("confidence", ""), ""])
    writer.writerow(["processing_time_ms", analysis.get("processing_time_ms", ""), ""])

    for dl in analysis.get("deadlines", []):
        date_val = dl.get("date") or dl.get("original_expression") or "Unresolved"
        time_val = dl.get("time") or "Not specified"
        writer.writerow(
            [
                f"deadline:{dl.get('type', 'deadline')}",
                f"{date_val} ({time_val})",
                dl.get("source_sentence", ""),
            ]
        )

    for ev in analysis.get("event_dates", []):
        date_val = ev.get("date") or ev.get("original_expression") or "Unresolved"
        time_val = ev.get("time") or "Not specified"
        writer.writerow(
            [
                f"event:{ev.get('type', 'other')}",
                f"{date_val} ({time_val})",
                ev.get("source_sentence", ""),
            ]
        )

    eligibility = analysis.get("eligibility", {})
    for key, val in eligibility.items():
        if val is None or val == []:
            formatted = "Not specified"
        elif isinstance(val, list):
            formatted = ", ".join(str(x) for x in val)
        elif isinstance(val, bool):
            formatted = "Allowed" if val else "Not allowed"
        else:
            formatted = str(val)
        writer.writerow([f"eligibility:{key}", formatted, ""])

    for act in analysis.get("required_actions", []):
        writer.writerow(
            [
                f"action:{act.get('requirement_level', 'instruction')}",
                act.get("action", ""),
                act.get("source_sentence", ""),
            ]
        )

    for doc in analysis.get("required_documents", []):
        writer.writerow(["required_document", doc, ""])

    entities = analysis.get("entities", {})
    for ent_type, values in entities.items():
        for val in values:
            writer.writerow([f"entity:{ent_type}", val, ""])

    for link in analysis.get("links", []):
        writer.writerow(["link", link, ""])

    for email in analysis.get("email_addresses", []):
        writer.writerow(["email_address", email, ""])

    for warning in analysis.get("warnings", []):
        writer.writerow(["warning", warning, ""])

    return output.getvalue().encode("utf-8")


def generate_pdf_report(
    analysis: dict[str, Any],
    notice_text: str,
    score_label: str = "Calibrated Probability",
) -> bytes:
    """Build an in-memory multi-page ReportLab PDF report for an analyzed notice."""
    if not isinstance(analysis, dict):
        raise TypeError("analysis must be a dictionary.")
    if not isinstance(notice_text, str):
        raise TypeError("notice_text must be a string.")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="NoticeLens Academic Notice Analysis Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "NLTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "NLSubtitle",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "NLSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "NLBody",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#0F172A"),
        wordWrap="CJK",
    )
    notice_para_style = ParagraphStyle(
        "NLNotice",
        parent=body_style,
        backColor=colors.HexColor("#F8FAFC"),
        borderWidth=0.75,
        borderColor=colors.HexColor("#CBD5E1"),
        borderPadding=8,
        spaceAfter=6,
    )
    cell_style = ParagraphStyle(
        "NLCell",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#0F172A"),
        wordWrap="CJK",
    )
    header_cell_style = ParagraphStyle(
        "NLHeaderCell",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=11,
        textColor=colors.white,
    )

    avail_width = A4[0] - 1.3 * inch
    generated_at = datetime.now(ZoneInfo(DEFAULT_TIMEZONE)).strftime(
        "%d %B %Y, %H:%M %Z"
    )

    story: list[Any] = []

    # 1 & 2. Heading and report date
    story.append(Paragraph("NoticeLens - Academic Notice Analysis Report", title_style))
    story.append(
        Paragraph(
            f"Generated on: {_sanitize_for_pdf(generated_at)} | "
            "Siddaganga Institute of Technology, Tumakuru (NLP Course S7CCSI03)",
            subtitle_style,
        )
    )

    # 3 & 4. Category and confidence summary
    story.append(Paragraph("1. Classification Summary", section_style))
    category = analysis.get("category", "Not specified")
    confidence = analysis.get("confidence")
    conf_str = f"{float(confidence):.2%}" if isinstance(confidence, (int, float)) else "Not specified"
    proc_ms = analysis.get("processing_time_ms")
    proc_str = f"{proc_ms} ms" if proc_ms is not None else "Not specified"

    summary_rows = [
        [
            Paragraph("Metric", header_cell_style),
            Paragraph("Value", header_cell_style),
        ],
        [_wrap_cell("Notice Category", cell_style), _wrap_cell(category, cell_style)],
        [_wrap_cell(f"Confidence ({score_label})", cell_style), _wrap_cell(conf_str, cell_style)],
        [_wrap_cell("Processing Time", cell_style), _wrap_cell(proc_str, cell_style)],
    ]
    story.append(_styled_table(summary_rows, [avail_width * 0.4, avail_width * 0.6]))
    story.append(Spacer(1, 8))

    # 5. Original notice (splittable Paragraph flowables support arbitrarily long multi-page notices)
    story.append(Paragraph("2. Original Notice", section_style))
    notice_paragraphs = [p.strip() for p in notice_text.split("\n\n") if p.strip()] or [notice_text]
    for para_text in notice_paragraphs:
        story.append(Paragraph(_sanitize_for_pdf(para_text), notice_para_style))
    story.append(Spacer(1, 8))

    # 6. Important deadlines
    story.append(Paragraph("3. Important Deadlines", section_style))
    deadlines = analysis.get("deadlines", [])
    if deadlines:
        dl_rows = [
            [
                Paragraph("Type", header_cell_style),
                Paragraph("Date", header_cell_style),
                Paragraph("Time", header_cell_style),
                Paragraph("Source Sentence", header_cell_style),
            ]
        ]
        for dl in deadlines:
            dl_date = dl.get("date") or dl.get("original_expression") or "Unresolved"
            dl_time = dl.get("time") or "Not specified"
            dl_rows.append(
                [
                    _wrap_cell(dl.get("type", "deadline").replace("_", " ").title(), cell_style),
                    _wrap_cell(dl_date, cell_style),
                    _wrap_cell(dl_time, cell_style),
                    _wrap_cell(dl.get("source_sentence", ""), cell_style),
                ]
            )
        story.append(
            _styled_table(
                dl_rows,
                [avail_width * 0.18, avail_width * 0.16, avail_width * 0.14, avail_width * 0.52],
            )
        )
    else:
        story.append(Paragraph("No explicit deadline found in this notice.", body_style))
    story.append(Spacer(1, 8))

    # 7. Event information
    story.append(Paragraph("4. Event Information", section_style))
    events = analysis.get("event_dates", [])
    entities = analysis.get("entities", {})
    orgs = ", ".join(entities.get("organizations", [])) or "Not specified"
    locs = ", ".join(entities.get("locations", [])) or "Not specified"
    if events:
        ev_rows = [
            [
                Paragraph("Event Type", header_cell_style),
                Paragraph("Date", header_cell_style),
                Paragraph("Time", header_cell_style),
                Paragraph("Source Sentence", header_cell_style),
            ]
        ]
        for ev in events:
            ev_date = ev.get("date") or ev.get("original_expression") or "Unresolved"
            ev_time = ev.get("time") or "Not specified"
            ev_rows.append(
                [
                    _wrap_cell(ev.get("type", "other").replace("_", " ").title(), cell_style),
                    _wrap_cell(ev_date, cell_style),
                    _wrap_cell(ev_time, cell_style),
                    _wrap_cell(ev.get("source_sentence", ""), cell_style),
                ]
            )
        story.append(
            _styled_table(
                ev_rows,
                [avail_width * 0.18, avail_width * 0.16, avail_width * 0.14, avail_width * 0.52],
            )
        )
        story.append(Spacer(1, 4))
    else:
        story.append(Paragraph("No explicit event dates extracted.", body_style))
    story.append(
        Paragraph(
            f"<b>Organizations:</b> {_sanitize_for_pdf(orgs)}<br/>"
            f"<b>Locations / Venues:</b> {_sanitize_for_pdf(locs)}",
            body_style,
        )
    )
    story.append(Spacer(1, 8))

    # 8. Eligibility criteria
    story.append(Paragraph("5. Eligibility Criteria", section_style))
    elig = analysis.get("eligibility", {})
    backlogs = elig.get("active_backlogs_allowed")
    if backlogs is True:
        backlog_str = "Allowed (within specified limit)"
    elif backlogs is False:
        backlog_str = "No active backlogs allowed"
    else:
        backlog_str = "Not specified"

    elig_rows = [
        [Paragraph("Criterion", header_cell_style), Paragraph("Extracted Value", header_cell_style)],
        [
            _wrap_cell("Minimum CGPA", cell_style),
            _wrap_cell(elig.get("minimum_cgpa") if elig.get("minimum_cgpa") is not None else "Not specified", cell_style),
        ],
        [
            _wrap_cell("Minimum Percentage", cell_style),
            _wrap_cell(
                f"{elig['minimum_percentage']}%" if elig.get("minimum_percentage") is not None else "Not specified",
                cell_style,
            ),
        ],
        [
            _wrap_cell("Eligible Branches", cell_style),
            _wrap_cell(", ".join(elig.get("eligible_branches", [])) or "Not specified", cell_style),
        ],
        [
            _wrap_cell("Graduation Batch", cell_style),
            _wrap_cell(
                ", ".join(str(b) for b in elig.get("graduation_batches", [])) or "Not specified",
                cell_style,
            ),
        ],
        [
            _wrap_cell("Eligible Semesters", cell_style),
            _wrap_cell(
                ", ".join(str(s) for s in elig.get("eligible_semesters", [])) or "Not specified",
                cell_style,
            ),
        ],
        [
            _wrap_cell("Degree Requirements", cell_style),
            _wrap_cell(", ".join(elig.get("degree_requirements", [])) or "Not specified", cell_style),
        ],
        [_wrap_cell("Backlog Restrictions", cell_style), _wrap_cell(backlog_str, cell_style)],
    ]
    story.append(_styled_table(elig_rows, [avail_width * 0.35, avail_width * 0.65]))
    story.append(Spacer(1, 8))

    # 9. Required and prohibited actions
    story.append(Paragraph("6. Required & Prohibited Actions", section_style))
    actions = analysis.get("required_actions", [])
    if actions:
        act_rows = [
            [
                Paragraph("Action", header_cell_style),
                Paragraph("Type", header_cell_style),
                Paragraph("Requirement Level", header_cell_style),
            ]
        ]
        for act in actions:
            act_rows.append(
                [
                    _wrap_cell(act.get("action", ""), cell_style),
                    _wrap_cell(act.get("action_type", "general").title(), cell_style),
                    _wrap_cell(act.get("requirement_level", "instruction").title(), cell_style),
                ]
            )
        story.append(
            _styled_table(act_rows, [avail_width * 0.60, avail_width * 0.20, avail_width * 0.20])
        )
    else:
        story.append(Paragraph("No explicit student actions extracted.", body_style))
    story.append(Spacer(1, 8))

    # 10. Required documents
    story.append(Paragraph("7. Required Documents", section_style))
    docs = analysis.get("required_documents", [])
    if docs:
        story.append(Paragraph(", ".join(_sanitize_for_pdf(d) for d in docs), body_style))
    else:
        story.append(Paragraph("No specific documents mentioned.", body_style))
    story.append(Spacer(1, 8))

    # 11. Named entities
    story.append(Paragraph("8. Named Entities", section_style))
    entity_rows = [
        [Paragraph("Entity", header_cell_style), Paragraph("Entity Type", header_cell_style)]
    ]
    label_map = {
        "organizations": "Organization",
        "persons": "Person",
        "dates": "Date",
        "times": "Time",
        "locations": "Location / Facility",
        "monetary_amounts": "Monetary Amount",
    }
    for ent_key, ent_label in label_map.items():
        for ent_val in entities.get(ent_key, []):
            entity_rows.append(
                [_wrap_cell(ent_val, cell_style), _wrap_cell(ent_label, cell_style)]
            )
    if len(entity_rows) > 1:
        story.append(_styled_table(entity_rows, [avail_width * 0.65, avail_width * 0.35]))
    else:
        story.append(Paragraph("No named entities extracted.", body_style))
    story.append(Spacer(1, 8))

    # 12. Registration links and email addresses
    story.append(Paragraph("9. Registration Links & Contact Details", section_style))
    links = analysis.get("links", [])
    emails = analysis.get("email_addresses", [])
    links_str = ", ".join(links) if links else "Not specified"
    emails_str = ", ".join(emails) if emails else "Not specified"
    story.append(
        Paragraph(
            f"<b>Links:</b> {_sanitize_for_pdf(links_str)}<br/>"
            f"<b>Email Addresses:</b> {_sanitize_for_pdf(emails_str)}",
            body_style,
        )
    )
    story.append(Spacer(1, 8))

    # 13. Warnings
    story.append(Paragraph("10. Warnings & Advisories", section_style))
    warnings = analysis.get("warnings", [])
    if warnings:
        for warn in warnings:
            story.append(Paragraph(f"- {_sanitize_for_pdf(warn)}", body_style))
    else:
        story.append(Paragraph("No warnings reported.", body_style))

    doc.build(story)
    return buffer.getvalue()
