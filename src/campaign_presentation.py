"""Section 3-only notebook presentation helpers; no Section 2 code imports."""
import os
import sys
sys.dont_write_bytecode = True
from io import BytesIO
from pathlib import Path
from tempfile import gettempdir
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', str(Path(gettempdir()) / 'retail-campaign-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image

plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10, 'figure.dpi': 110,
                     'axes.spines.top': False, 'axes.spines.right': False})


def heading(payload, text, level=2):
    payload['blocks'].append({'kind': 'heading', 'text': text, 'level': level})
    display(Markdown('#' * level + ' ' + text))


def paragraph(payload, text):
    payload['blocks'].append({'kind': 'paragraph', 'text': text})
    display(Markdown(text))


def formatted(value):
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return 'undefined'
        return f'{value:.3g}' if 0 < abs(value) < 1e-4 else f'{value:.4f}'
    return str(value)


def show_table(payload, frame, caption):
    headers = list(map(str, frame.columns))
    rows = [[formatted(value) for value in row] for row in frame.itertuples(index=False, name=None)]
    payload['blocks'].append({'kind': 'table', 'headers': headers, 'rows': rows, 'caption': caption})
    escape = lambda value: str(value).replace('|', '/').replace('\n', ' ')
    markdown = '| ' + ' | '.join(map(escape, headers)) + ' |\n'
    markdown += '| ' + ' | '.join(['---'] * len(headers)) + ' |\n'
    markdown += '\n'.join('| ' + ' | '.join(map(escape, row)) + ' |' for row in rows)
    display(Markdown(markdown + '\n\n*' + caption + '*'))


def show_figure(payload, fig, caption):
    fig.tight_layout()
    buffer = BytesIO()
    fig.savefig(buffer, format='png', dpi=170, bbox_inches='tight')
    plt.close(fig)
    png = buffer.getvalue()
    payload['blocks'].append({'kind': 'figure', 'png': png, 'caption': caption})
    display(Image(data=png))
    display(Markdown('*' + caption + '*'))
