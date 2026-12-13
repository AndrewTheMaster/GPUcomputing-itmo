#!/usr/bin/env python3
"""Build the coursework DOCX from report.md without running experiments.

Optional --pages-json supplies rendered page numbers for the static linked TOC.
Run with the bundled documents Python (python-docx and Pillow are required).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def element(tag, **attrs):
    el = OxmlElement(tag)
    for key, value in attrs.items():
        el.set(qn('w:' + key), str(value))
    return el


def font(style, size=14, bold=False, name='Times New Roman'):
    style.font.name = name
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    rfonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for key in list(rfonts.attrib):
        if 'Theme' in key:
            del rfonts.attrib[key]
    for key in ['ascii', 'hAnsi', 'eastAsia', 'cs']:
        rfonts.set(qn('w:' + key), name)


def add_link(p, text, url=None, anchor=None):
    link = OxmlElement('w:hyperlink')
    if anchor:
        link.set(qn('w:anchor'), anchor)
    else:
        if url.startswith('../'):
            relative = (HERE / url).resolve().relative_to(REPO).as_posix()
            url = 'https://github.com/AndrewTheMaster/GPUcomputing-itmo/blob/17785458688ed798124ee17b91bf6616c05f6726/' + relative
        link.set(qn('r:id'), p.part.relate_to(url, RT.HYPERLINK, is_external=True))
    link.set(qn('w:history'), '1')
    r = OxmlElement('w:r')
    rpr = OxmlElement('w:rPr')
    rpr.append(element('w:color', val='000000'))
    r.append(rpr)
    t = OxmlElement('w:t')
    t.text = text
    r.append(t)
    link.append(r)
    p._p.append(link)


def inline(p, text):
    pattern = r'\[([^\]]+)\]\(([^)]+)\)|`([^`]+)`|\*\*([^*]+)\*\*'
    start = 0
    for match in re.finditer(pattern, text):
        p.add_run(text[start:match.start()])
        if match[1] is not None:
            add_link(p, match[1], url=match[2])
        else:
            run = p.add_run(match[3] or match[4])
            if match[3]:
                run.font.name = 'Courier New'
                run.font.size = Pt(12)
            if match[4]:
                run.bold = True
        start = match.end()
    p.add_run(text[start:])


def numbering(doc):
    root = doc.part.numbering_part.element
    abstract_id = max(int(x.get(qn('w:abstractNumId'))) for x in root.findall(qn('w:abstractNum'))) + 1
    ab = element('w:abstractNum', abstractNumId=abstract_id)
    ab.append(element('w:multiLevelType', val='multilevel'))
    for level, fmt in [(0, '%1'), (1, '%1.%2')]:
        lv = element('w:lvl', ilvl=level)
        lv.append(element('w:start', val=1))
        lv.append(element('w:numFmt', val='decimal'))
        lv.append(element('w:lvlText', val=fmt))
        lv.append(element('w:lvlJc', val='left'))
        lv.append(element('w:suff', val='space'))
        if level:
            lv.append(element('w:lvlRestart', val=1))
        ab.append(lv)
    root.append(ab)
    num_id = max(int(x.get(qn('w:numId'))) for x in root.findall(qn('w:num'))) + 1
    nu = element('w:num', numId=num_id)
    nu.append(element('w:abstractNumId', val=abstract_id))
    root.append(nu)
    return num_id


def add_number(p, num_id, level):
    numpr = OxmlElement('w:numPr')
    numpr.append(element('w:ilvl', val=level))
    numpr.append(element('w:numId', val=num_id))
    p._p.get_or_add_pPr().append(numpr)


def add_bookmark(p, name, ident):
    start = element('w:bookmarkStart', id=ident, name=name)
    p._p.insert(0, start)
    p._p.append(element('w:bookmarkEnd', id=ident))


def table_widths(number, cols):
    custom = {
        1: [4.1, 12.4], 2: [3.0, 3.4, 3.35, 3.35, 3.4],
        3: [4.5, 6.0, 6.0], 4: [2.4, 2.6, 3.0, 3.3, 2.6, 2.6],
        5: [1.4, 3.8, 3.8, 3.8, 3.7], 6: [5.0, 5.75, 5.75],
        7: [3.4, 3.3, 3.1, 3.3, 3.4], 8: [1.5, 3.0, 3.0, 3.0, 3.0, 3.0],
        9: [8.0, 4.25, 4.25], 10: [1.5, 5.0, 5.0, 5.0],
        11: [4.0, 6.25, 6.25], 12: [6.0, 3.5, 4.0, 3.0],
        13: [6.0, 5.0, 5.5], 14: [1.6, 4.5, 4.5, 2.0, 3.9],
        15: [2.5, 4.6, 4.6, 4.8], 16: [2.1, 5.0, 3.1, 3.1, 3.2],
        17: [4.6, 6.5, 5.4], 18: [4.0, 3.0, 4.0, 5.5],
        19: [3.5, 3.0, 4.0, 3.0, 3.0], 20: [4.0, 3.0, 3.2, 3.2, 3.1],
        21: [2.0, 5.8, 8.7],
    }
    widths = custom.get(number, [16.5 / cols] * cols)
    assert len(widths) == cols, (number, widths, cols)
    assert abs(sum(widths) - 16.5) < 0.01, (number, widths)
    return widths


def add_table(doc, lines, number):
    cells = [[c.strip() for c in row.strip().strip('|').split('|')] for row in lines]
    cells = [cells[0]] + cells[2:]
    widths = table_widths(number, len(cells[0]))
    t = doc.add_table(rows=0, cols=len(widths))
    t.autofit = False
    t.style = 'Table Grid'
    t.alignment = 1
    props = t._tbl.tblPr
    margins = OxmlElement('w:tblCellMar')
    for side in ['top', 'left', 'bottom', 'right']:
        margins.append(element('w:' + side, w=75 if side in ['top', 'bottom'] else 65, type='dxa'))
    props.append(margins)
    for col, width in zip(t.columns, widths):
        col.width = Cm(width)
    for ri, data in enumerate(cells):
        row = t.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        if ri == 0:
            row._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for cell, text, width in zip(row.cells, data, widths):
            cell.width = Cm(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.style = 'Table Text'
            p.paragraph_format.keep_with_next = ri == 0
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            if re.fullmatch(r'[−+\d\s,./×%·⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+', text):
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            inline(p, text)
    # A minimal paragraph separates tables from following content.
    sep = doc.add_paragraph(style='Table Spacer')
    return t


def build(pages):
    md = (HERE / 'report.md').read_text()
    body = md[md.index('## Введение'):]
    blocks = re.split(r'\n\s*\n', body.strip())
    headings = []
    for b in blocks:
        if b.startswith('## '):
            headings.append((1, b[3:].strip()))
        elif b.startswith('### '):
            headings.append((2, b[4:].strip()))
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin, sec.right_margin = Cm(3), Cm(1.5)
    sec.top_margin, sec.bottom_margin = Cm(2), Cm(2)
    sec.footer_distance = Cm(1)
    sec.different_first_page_header_footer = True
    styles = doc.styles
    for name in ['Normal', 'Title', 'Heading 1', 'Heading 2', 'Caption', 'List Bullet']:
        font(styles[name])
    normal = styles['Normal'].paragraph_format
    normal.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.line_spacing = 1.5
    normal.space_before = normal.space_after = Pt(0)
    normal.first_line_indent = Cm(1.25)
    normal.widow_control = True
    for name in ['Table Text', 'TOC Entry', 'Code Text', 'Table Spacer']:
        styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        styles[name].base_style = styles['Normal']
        font(styles[name], 12, name='Courier New' if name == 'Code Text' else 'Times New Roman')
        pf = styles[name].paragraph_format
        pf.first_line_indent = Cm(0)
        pf.line_spacing = 1.0 if name != 'TOC Entry' else 1.15
        pf.space_after = Pt(3 if name == 'Table Text' else 0)
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    font(styles['Table Spacer'], 2)
    styles['Table Spacer'].paragraph_format.line_spacing = Pt(2)
    for name in ['Heading 1', 'Heading 2']:
        font(styles[name], 14, True)
        pf = styles[name].paragraph_format
        pf.keep_with_next = True
        pf.keep_together = True
        pf.space_after = Pt(10 if name == 'Heading 1' else 6)
        pf.space_before = Pt(0 if name == 'Heading 1' else 12)
        pf.page_break_before = name == 'Heading 1'
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    font(styles['Caption'], 12)
    styles['Caption'].paragraph_format.first_line_indent = Cm(0)
    styles['Caption'].paragraph_format.line_spacing = 1.0
    styles['Caption'].paragraph_format.space_after = Pt(9)
    # Eliminate inherited theme font attributes in every used style.
    for name in ['Hyperlink', 'Footer']:
        if name in styles:
            font(styles[name], 14)
    for node in styles['Title'].element.xpath('./w:pPr/w:pBdr'):
        node.getparent().remove(node)

    footer = sec.footer.paragraphs[0]
    footer.paragraph_format.first_line_indent = Cm(0)
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = element('w:fldSimple', instr='PAGE')
    field.append(OxmlElement('w:r'))
    footer._p.append(field)

    def title_line(text, before=0, after=0, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
        p = doc.add_paragraph()
        p.alignment = align
        pf = p.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.line_spacing = 1.0
        pf.space_before, pf.space_after = Pt(before), Pt(after)
        p.add_run(text).bold = bold
        return p

    title_line('Министерство науки и высшего образования Российской Федерации', after=5)
    title_line('Федеральное государственное автономное образовательное\nучреждение высшего образования', after=5)
    title_line('«Национальный исследовательский университет ИТМО»', after=12)
    title_line('Факультет программной инженерии и компьютерной техники')
    title_line('КУРСОВАЯ РАБОТА', before=75, after=14, bold=True)
    title_line('по дисциплине «Вычисления на GPU»', after=16)
    title_line('Разработка и исследование параллельных\nалгоритмов на GPU средствами CUDA', bold=True, after=50)
    title_line('Выполнил: студент группы P4235\nБаряев Андрей Алексеевич', align=WD_ALIGN_PARAGRAPH.RIGHT, after=14)
    title_line('Проверил: Лукашов И. В.', align=WD_ALIGN_PARAGRAPH.RIGHT, after=90)
    title_line('Санкт-Петербург\n2026')

    p = doc.add_paragraph('СОДЕРЖАНИЕ', style='Heading 1')
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    for i, (level, title) in enumerate(headings):
        p = doc.add_paragraph(style='TOC Entry')
        p.paragraph_format.left_indent = Cm(0.65 if level == 2 else 0)
        p.paragraph_format.right_indent = Cm(0.6)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16.45 - (0.65 if level == 2 else 0)), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        add_link(p, title, anchor=f'section_{i}')
        p.add_run('\t' + str(pages.get(str(i), '')))
        p.paragraph_format.keep_with_next = False

    number_id = numbering(doc)
    heading_index = 0
    current_table = 0
    for block in blocks:
        if block.startswith(('## ', '### ')):
            level = 1 if block.startswith('## ') else 2
            text = block[3:] if level == 1 else block[4:]
            numeric = re.match(r'^([1-4](?:\.[1-5])?) (.+)$', text)
            if numeric:
                p = doc.add_paragraph(numeric[2], style=f'Heading {level}')
                add_number(p, number_id, level - 1)
            else:
                p = doc.add_paragraph(text.upper() if level == 1 else text, style=f'Heading {level}')
                if level == 1:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.first_line_indent = Cm(0)
            add_bookmark(p, f'section_{heading_index}', heading_index + 10)
            if text.startswith('А.3.'):
                p.paragraph_format.page_break_before = True
            heading_index += 1
        elif block.startswith('!['):
            m = re.fullmatch(r'!\[([^\]]+)\]\(([^)]+)\)', block)
            assert m, block
            path = (HERE / m[2]).resolve()
            w, h = Image.open(path).size
            width_cm = min(16.5, 10.6 * w / h)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(str(path), width=Cm(width_cm))
            pic = doc.inline_shapes[-1]
            for prop in pic._inline.xpath('./wp:docPr'):
                prop.set('descr', m[1])
            p = doc.add_paragraph(m[1], style='Caption')
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif block.startswith('|'):
            add_table(doc, block.splitlines(), current_table)
        elif block.startswith('```'):
            lines = block.splitlines()[1:-1]
            for n, line in enumerate(lines):
                p = doc.add_paragraph(line, style='Code Text')
                p.paragraph_format.keep_with_next = n < len(lines) - 1
                p.paragraph_format.keep_together = True
        elif block.startswith('$$'):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(10)
            math = OxmlElement('m:oMath')
            run = OxmlElement('m:r')
            t = OxmlElement('m:t')
            formula = block.strip('$')
            if 'Σ_{c,r,s}' in formula:
                left, right = formula.split('Σ_{c,r,s}')
                t.text = left
                run.append(t)
                math.append(run)
                nary = OxmlElement('m:nary')
                props = OxmlElement('m:naryPr')
                for tag, val in [('chr', '∑'), ('limLoc', 'undOvr'), ('supHide', '1')]:
                    node = OxmlElement('m:' + tag)
                    node.set(qn('m:val'), val)
                    props.append(node)
                nary.append(props)
                for tag, text in [('sub', 'c,r,s'), ('sup', ''), ('e', right)]:
                    node = OxmlElement('m:' + tag)
                    r = OxmlElement('m:r')
                    t = OxmlElement('m:t')
                    t.text = text
                    r.append(t)
                    node.append(r)
                    nary.append(node)
                math.append(nary)
            else:
                t.text = formula
                run.append(t)
                math.append(run)
            p._p.append(math)
        elif block.startswith('- '):
            for line in block.splitlines():
                p = doc.add_paragraph(style='List Bullet')
                p.paragraph_format.first_line_indent = Cm(-0.45)
                p.paragraph_format.left_indent = Cm(1.25)
                inline(p, line[2:])
        else:
            p = doc.add_paragraph()
            inline(p, block)
            if re.match(r'^Таблица \d+ -', block):
                current_table = int(re.match(r'Таблица (\d+)', block)[1])
                p.style = 'Caption'
                p.paragraph_format.keep_with_next = True
                p.paragraph_format.space_before = Pt(8)
                p.paragraph_format.space_after = Pt(5)
            elif re.match(r'^\[\d+\]', block):
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.space_after = Pt(6)

    # Keep each chapter conclusion readable on one page.
    in_conclusion = False
    conclusion_paragraphs = []
    for p in doc.paragraphs:
        if p.style.name.startswith('Heading'):
            if conclusion_paragraphs:
                for cp in conclusion_paragraphs[:-1]:
                    cp.paragraph_format.keep_with_next = True
                for cp in conclusion_paragraphs:
                    cp.paragraph_format.keep_together = True
            conclusion_paragraphs = []
            in_conclusion = p.text == 'Выводы по разделу'
        elif in_conclusion:
            conclusion_paragraphs.append(p)

    doc.core_properties.title = 'Разработка и исследование параллельных алгоритмов на GPU средствами CUDA'
    doc.core_properties.author = 'Баряев Андрей Алексеевич'
    doc.core_properties.subject = 'Курсовая работа по дисциплине «Вычисления на GPU»'
    doc.core_properties.language = 'ru-RU'
    doc.core_properties.comments = ''
    settings = doc.settings.element
    settings.append(element('w:defaultTabStop', val=708))
    doc.save(HERE / 'term_work.docx')
    return headings


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pages-json', type=Path, default=HERE / 'toc_pages.json', help='JSON map of heading index to rendered page')
    args = parser.parse_args()
    page_map = json.loads(args.pages_json.read_text()) if args.pages_json.exists() else {}
    hs = build(page_map)
    print(json.dumps({'docx': str(HERE / 'term_work.docx'), 'headings': hs}, ensure_ascii=False))
