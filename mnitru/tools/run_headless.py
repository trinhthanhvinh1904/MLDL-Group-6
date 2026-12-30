"""Run one of the course scripts without opening windows.

Every matplotlib figure the script would show is saved as PNG instead, so runs can be checked
from a terminal and the figures reused in the presentation.

    uv run python ../tools/run_headless.py <script.py> [script args...]

Environment: FIG_DIR (output folder, default ../results/figures), FIG_PREFIX (default: script name).
"""
import os
import runpy
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

script = os.path.abspath(sys.argv[1])
out_dir = os.path.abspath(os.environ.get('FIG_DIR', os.path.join(os.path.dirname(script), '..', 'results', 'figures')))
prefix = os.environ.get('FIG_PREFIX', os.path.splitext(os.path.basename(script))[0])
os.makedirs(out_dir, exist_ok=True)
_count = [0]


def _save_all(*_args, **_kwargs):
    for num in plt.get_fignums():
        _count[0] += 1
        path = os.path.join(out_dir, '{}_{:02d}.png'.format(prefix, _count[0]))
        plt.figure(num).savefig(path, dpi=100)
        print('... figure saved: {}'.format(path))
    plt.close('all')


plt.show = _save_all
sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name='__main__')
_save_all()
