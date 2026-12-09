"""Word-файл із таблицями підтвердження (крок 16) з CSV у tests/results/v4_confirm_summary.

Запуск із кореня репозиторію (після analyze_confirm.py):  py colab/v4/make_tables_docx.py
"""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.oxml import OxmlElement
from docx.shared import Mm, Pt

SRC = Path('tests/results/v4_confirm_summary')
OUT = SRC / 'Таблиці_результатів.docx'

NAMES = {'random': 'Random', 'loss': 'Loss', 'margin_proxy': 'margin', 'dynamics_only': 'C+D',
         'semantic_only': 'S', 'proposed_adaptive': 'R0', 'r4': 'R4', 'r5': 'R5', 'cleanlab_oof': 'Cleanlab',
         'noisy_baseline': 'без очищення', 'random_remove': 'Random', 'margin_remove': 'margin',
         'r0_adaptive_remove': 'R0', 'r4_remove': 'R4', 'r5_remove': 'R5', 'cleanlab_remove': 'Cleanlab',
         'oracle_remove': 'Oracle'}


def num(x, digits=3, sign=False):
    return f'{x:{"+" if sign else ""}.{digits}f}'.replace('.', ',').replace('-', '–')


def pval(x):
    return '< 0,001' if x < 0.001 else num(x)


def noise(kind, rate):
    return f'{kind} {round(rate * 100)} %'


def table(doc, title, header, rows):
    doc.add_paragraph(title).paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = 'Table Grid'
    for cells, values in [(t.rows[0].cells, header)] + [(t.add_row().cells, r) for r in rows]:
        for cell, value in zip(cells, values):
            cell.text = str(value)
            cell.paragraphs[0].paragraph_format.space_after = Pt(0)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for cell in t.rows[0].cells:
        cell.paragraphs[0].runs[0].bold = True
    doc.add_paragraph()


def contrast_rows(res):
    return [[noise(r.kind, r.rate), NAMES[r.method], NAMES[r.base], r.n, num(r['mean'], sign=True),
             f'{num(r.lo, sign=True)}; {num(r.hi, sign=True)}', pval(r.p_holm), r.verdict] for _, r in res.iterrows()]


def main():
    doc = Document()
    s = doc.sections[0]
    s.orientation = WD_ORIENT.LANDSCAPE
    s.page_width, s.page_height = Mm(297), Mm(210)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Mm(15)
    style = doc.styles['Normal']
    style.font.name, style.font.size = 'Times New Roman', Pt(11)

    doc.add_heading('Результати підтверджувальних експериментів', level=1)
    doc.add_paragraph(
        'Корпус UA-News, навчальна вибірка 2000 текстів, модель DistilBERT. Методи зафіксовано до перевірки. '
        'S – семантична ознака, C+D – поєднання динамічних ознак, R0 – попередня версія методу, R4 і R5 – '
        'модифікації. n – кількість запусків (seeds). Різниця додатна, якщо метод кращий за базовий. '
        'Висновок «краще» чи «гірше» – лише за p після поправки Холма < 0,05 і різниці не меншої за 0,01.')

    ap = pd.read_csv(SRC / 'ap_by_condition.csv')
    methods = [c for c in ap.columns if c not in ('kind', 'rate')]
    table(doc, 'Таблиця 1 – Середній AP виявлення помилок розмітки', ['Шум'] + [NAMES[m] for m in methods],
          [[noise(r.kind, r.rate)] + [num(r[m]) for m in methods] for _, r in ap.iterrows()])

    head = ['Шум', 'Метод', 'База', 'n', 'Різниця', '95 % ДІ', 'p (Холм)', 'Висновок']
    h1 = pd.read_csv(SRC / 'h1_ap_contrasts.csv')
    table(doc, f'Таблиця 2 – Парні різниці AP (поправка Холма на {len(h1)} перевірок; ДІ без поправки)',
          head, contrast_rows(h1))

    f1 = pd.read_csv(SRC / 'h2_macro_f1.csv')
    table(doc, 'Таблиця 3 – Macro-F1 після вилучення 15 % прикладів, шум 20 %',
          ['Шум', 'Стратегія', 'n', 'Macro-F1', 'Станд. відхилення'],
          [[noise(r.kind, r.rate), NAMES[r.method], r['count'], num(r['mean']), num(r['std'])] for _, r in f1.iterrows()])

    h2 = pd.read_csv(SRC / 'h2_f1_contrasts.csv')
    table(doc, f'Таблиця 4 – Парні різниці Macro-F1 (поправка Холма на {len(h2)} перевірок; ДІ без поправки)',
          head, contrast_rows(h2))

    doc.add_paragraph(
        'Обмеження: навчальну вибірку зменшено через ліміти GPU; для шуму 10 і 40 % лише 3 запуски; '
        'symmetric 20 % не виконано; очищення перевірено лише з бюджетом 15 % для semantic і asymmetric 20 %; '
        'R0, Cleanlab і Oracle в очищенні мають не всі запуски; перевірку з довжиною 256 токенів не виконано.')
    doc.save(OUT)
    print(OUT)


if __name__ == '__main__':
    main()
