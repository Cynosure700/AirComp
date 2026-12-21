import re
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.platypus import ListFlowable, ListItem, Preformatted
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase import pdfmetrics


def md_file_to_pdf(input_md_path, output_pdf_path):
    """
    读取 Markdown 文件并转换为 PDF
    不依赖 LaTeX
    """

    # 读取文件
    with open(input_md_path, "r", encoding="utf-8") as f:
        md_text = f.read()

    # 创建 PDF 文档
    doc = SimpleDocTemplate(output_pdf_path)
    elements = []

    # 注册中文字体（必须）
    pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))

    styles = getSampleStyleSheet()

    normal_style = ParagraphStyle(
        'ChineseNormal',
        parent=styles['Normal'],
        fontName='STSong-Light',
        fontSize=12,
        leading=16,
    )

    heading_style = ParagraphStyle(
        'ChineseHeading',
        parent=styles['Heading1'],
        fontName='STSong-Light',
        fontSize=18,
        leading=22,
        spaceAfter=10
    )

    code_style = ParagraphStyle(
        'CodeStyle',
        parent=styles['Normal'],
        fontName='STSong-Light',
        fontSize=10,
        backColor=colors.whitesmoke,
        leftIndent=10
    )

    lines = md_text.split("\n")
    in_code_block = False
    code_buffer = []

    for line in lines:

        # 处理代码块
        if line.strip().startswith("```"):
            if not in_code_block:
                in_code_block = True
                code_buffer = []
            else:
                in_code_block = False
                elements.append(
                    Preformatted("\n".join(code_buffer), code_style)
                )
                elements.append(Spacer(1, 0.2 * inch))
            continue

        if in_code_block:
            code_buffer.append(line)
            continue

        # 处理标题
        if line.startswith("# "):
            elements.append(Paragraph(line[2:], heading_style))
            elements.append(Spacer(1, 0.2 * inch))
            continue

        # 处理无序列表
        if line.startswith("- "):
            bullet = Paragraph(line[2:], normal_style)
            elements.append(
                ListFlowable(
                    [ListItem(bullet)],
                    bulletType='bullet'
                )
            )
            continue

        # 普通段落
        if line.strip():
            elements.append(Paragraph(line, normal_style))
            elements.append(Spacer(1, 0.2 * inch))

    doc.build(elements)
    print("PDF 生成完成:", output_pdf_path)


if __name__ == "__main__":
    md_file_to_pdf(
        "GOALNG_INTERVIEW_COLLECTION.md",
        "GOALNG_INTERVIEW_COLLECTION.pdf"
    )
