import io
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

def generate_stress_report_pdf_bytes(title, perf_opt, perf_eq, opt_shock_res, eq_shock_res, plots={}):
    """
    Return PDF bytes that include summary tables and optional plots (dict of name->matplotlib.figure).
    """
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    width, height = letter
    margin = 40
    y = height - margin

    c.setFont("Helvetica-Bold", 16)
    c.drawString(margin, y, title)
    y -= 30

    c.setFont("Helvetica", 10)
    c.drawString(margin, y, "Optimized portfolio performance:")
    y -= 14
    for k, v in perf_opt.items():
        c.drawString(margin + 10, y, f"{k}: {v}")
        y -= 12

    y -= 6
    c.drawString(margin, y, "Equal-weight portfolio performance:")
    y -= 14
    for k, v in perf_eq.items():
        c.drawString(margin + 10, y, f"{k}: {v}")
        y -= 12

    y -= 10
    c.drawString(margin, y, "Optimized portfolio stress result (summary):")
    y -= 14
    for k, v in opt_shock_res.items():
        if k == "details":
            continue
        c.drawString(margin + 10, y, f"{k}: {v}")
        y -= 12

    y -= 10
    c.drawString(margin, y, "Equal-weight portfolio stress result (summary):")
    y -= 14
    for k, v in eq_shock_res.items():
        if k == "details":
            continue
        c.drawString(margin + 10, y, f"{k}: {v}")
        y -= 12

    # embed plots
    for name, fig in (plots or {}).items():
        if y < 200:
            c.showPage()
            y = height - margin
        img_buf = io.BytesIO()
        fig.savefig(img_buf, format="png", bbox_inches="tight")
        img_buf.seek(0)
        img = ImageReader(img_buf)
        iw, ih = img.getSize()
        max_w = width - 2 * margin
        scale = min(1.0, max_w / iw)
        draw_w = iw * scale
        draw_h = ih * scale
        c.drawImage(img, margin, y - draw_h, width=draw_w, height=draw_h)
        y -= draw_h + 10

    c.save()
    buf.seek(0)
    return buf.getvalue()
