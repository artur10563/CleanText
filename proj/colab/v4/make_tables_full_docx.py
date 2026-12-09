"""Word-файл із таблицями за повним корпусом (4000 текстів) і за реалістичним шумом (етап 2).

Запуск із кореня репозиторію (після analyze_confirm.py full та analyze_annot.py):
  py colab/v4/make_tables_full_docx.py
Усі числа беруться з CSV у tests/results/v4_confirm_full_summary і v4_annot_summary.
"""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.shared import Mm, Pt

from make_tables_docx import NAMES, contrast_rows, noise, num, pval, table

FULL = Path('tests/results/v4_confirm_full_summary')
ANNOT = Path('tests/results/v4_annot_summary')
OUT = FULL / 'Таблиці_результатів_повний_корпус.docx'


def main():
    doc = Document()
    s = doc.sections[0]
    s.orientation = WD_ORIENT.LANDSCAPE
    s.page_width, s.page_height = Mm(297), Mm(210)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Mm(15)
    style = doc.styles['Normal']
    style.font.name, style.font.size = 'Times New Roman', Pt(11)

    doc.add_heading('Результати підтверджувальних експериментів (повний корпус)', level=1)
    doc.add_paragraph(
        'Корпус UA-News, навчальна вибірка 4000 текстів, модель DistilBERT. Методи зафіксовано до перевірки. '
        'S – семантична ознака, C+D – поєднання динамічних ознак, R0 – попередня версія методу, R4 і R5 – '
        'модифікації. n – кількість запусків (seeds). Різниця додатна, якщо метод кращий за базовий. '
        'Висновок «краще» чи «гірше» – лише за p після поправки Холма < 0,05 і різниці не меншої за 0,01.')

    ap = pd.read_csv(FULL / 'ap_by_condition.csv')
    methods = [c for c in ap.columns if c not in ('kind', 'rate')]
    table(doc, 'Таблиця 1 – Середній AP виявлення помилок розмітки', ['Шум'] + [NAMES[m] for m in methods],
          [[noise(r.kind, r.rate)] + [num(r[m]) for m in methods] for _, r in ap.iterrows()])

    head = ['Шум', 'Метод', 'База', 'n', 'Різниця', '95 % ДІ', 'p (Холм)', 'Висновок']
    h1 = pd.read_csv(FULL / 'h1_ap_contrasts.csv')
    table(doc, f'Таблиця 2 – Парні різниці AP, гіпотеза H1 (поправка Холма на {len(h1)} перевірок; ДІ без поправки)',
          head, contrast_rows(h1))

    f1 = pd.read_csv(FULL / 'h2_macro_f1.csv')
    table(doc, 'Таблиця 3 – Macro-F1 після вилучення 15 % прикладів',
          ['Шум', 'Стратегія', 'n', 'Macro-F1', 'Станд. відхилення'],
          [[noise(r.kind, r.rate), NAMES[r.method], r['count'], num(r['mean']), num(r['std'])] for _, r in f1.iterrows()])

    h2 = pd.read_csv(FULL / 'h2_f1_contrasts.csv')
    table(doc, f'Таблиця 4 – Парні різниці Macro-F1, гіпотеза H2 (поправка Холма на {len(h2)} перевірок; ДІ без поправки)',
          head, contrast_rows(h2))

    am = pd.read_csv(ANNOT / 'ap_by_model.csv')
    models = list(am.model.unique())
    meth = list(am.method.unique())
    table(doc, 'Таблиця 5 – Середній AP за реалістичного шуму (слабкий анотатор, 5 seeds)',
          ['Модель', 'Частка шуму'] + [NAMES[m] for m in meth],
          [[m, num(am[am.model == m].noise_rate.iloc[0])] +
           [num(am[(am.model == m) & (am.method == x)].AP.iloc[0]) for x in meth] for m in models])

    h4 = pd.read_csv(ANNOT / 'h4_ap_contrasts.csv')
    table(doc, f'Таблиця 6 – Парні різниці AP за реалістичного шуму, гіпотеза H4 (поправка Холма на {len(h4)} перевірок)',
          ['Модель', 'Метод', 'База', 'n', 'Різниця', '95 % ДІ', 'p (Холм)', 'Висновок'],
          [[r.model, NAMES[r.method], NAMES[r.base], r.n, num(r['mean'], sign=True),
            f'{num(r.lo, sign=True)}; {num(r.hi, sign=True)}', pval(r.p_holm), r.verdict] for _, r in h4.iterrows()])

    doc.add_paragraph(
        'Обмеження: з 21 запланованого сценарію виявлення на повному корпусі виконано 4 (вичерпано ліміт GPU); '
        'умови з менш ніж 3 запусками не тестувалися. Очищення перевірено лише для шумів, наведених у таблиці 3. '
        'Реалістичний шум перевірено лише на виявленні.')
    doc.save(OUT)
    print(OUT)


if __name__ == '__main__':
    main()
