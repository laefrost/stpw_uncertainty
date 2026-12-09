"""Lightweight stage timing for the uncertainty pipeline.

``StageTimer`` accumulates wall-clock time per named stage ("embed/meaning",
"nli/model", "metric/vne ...") together with a per-stage item count, so a run
yields both the total spent in a stage and its cost per unit of work
(ms per encoded sentence, ms per scored NLI pair, ms per step).

CUDA kernels launch asynchronously, so a naive ``time.perf_counter()`` around a
GPU call measures the launch, not the work, and the cost silently lands on
whichever later block happens to synchronize. ``StageTimer`` therefore calls
``torch.cuda.synchronize()`` on entry and exit of every tracked block when CUDA
is in use; the sync itself costs microseconds next to the stages being measured.

Usage::

    timer = StageTimer()
    with timer.track('embed/meaning', items=len(sentences)):
        ems = model.encode(sentences)
    timer.log_summary()
    timer.to_csv('run_timings.csv')
"""

import logging
import time
from collections import OrderedDict
from contextlib import contextmanager

import torch


class StageTimer:
    def __init__(self, sync_cuda=True, enabled=True):
        self.enabled = enabled
        self.sync_cuda = sync_cuda and torch.cuda.is_available()
        # stage -> {'seconds', 'calls', 'items'}
        self.totals = OrderedDict()
        # one row per (generation, stage) block, for per-generation analysis
        self.records = []
        self.generation = None

    def _sync(self):
        if self.sync_cuda:
            torch.cuda.synchronize()

    def set_generation(self, index):
        """Tag subsequent measurements with a generation index."""
        self.generation = index

    def add(self, stage, seconds, items=0):
        if not self.enabled:
            return
        entry = self.totals.setdefault(stage, {'seconds': 0.0, 'calls': 0, 'items': 0})
        entry['seconds'] += seconds
        entry['calls'] += 1
        entry['items'] += items
        self.records.append({'generation': self.generation, 'stage': stage,
                             'seconds': seconds, 'items': items})

    @contextmanager
    def track(self, stage, items=0):
        if not self.enabled:
            yield
            return
        self._sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            self._sync()
            self.add(stage, time.perf_counter() - start, items)

    def summary_rows(self, total_stages=None):
        """Per-stage totals, slowest first.

        ``total_stages`` names the stages whose sum is treated as 100% for the
        share column; by default every stage counts, which double-counts nested
        stages (e.g. "se/nli/model" inside "se_clustering").
        """
        if total_stages is None:
            denom = sum(v['seconds'] for v in self.totals.values())
        else:
            denom = sum(self.totals[s]['seconds'] for s in total_stages if s in self.totals)
        rows = []
        for stage, v in self.totals.items():
            rows.append({
                'stage': stage,
                'seconds': v['seconds'],
                'share_pct': 100.0 * v['seconds'] / denom if denom else 0.0,
                'calls': v['calls'],
                'items': v['items'],
                'ms_per_item': 1000.0 * v['seconds'] / v['items'] if v['items'] else float('nan'),
            })
        rows.sort(key=lambda r: r['seconds'], reverse=True)
        return rows

    def format_summary(self, total_stages=None, title='Stage timings'):
        rows = self.summary_rows(total_stages)
        if not rows:
            return f'{title}: nothing recorded.'
        width = max(len(r['stage']) for r in rows)
        header = f"{'stage'.ljust(width)}  {'seconds':>10}  {'share':>7}  {'calls':>7}  {'items':>9}  {'ms/item':>9}"
        lines = [title, header, '-' * len(header)]
        for r in rows:
            per_item = '' if r['items'] == 0 else f"{r['ms_per_item']:9.3f}"
            lines.append(f"{r['stage'].ljust(width)}  {r['seconds']:10.2f}  {r['share_pct']:6.1f}%  "
                         f"{r['calls']:7d}  {r['items']:9d}  {per_item:>9}")
        return '\n'.join(lines)

    def log_summary(self, total_stages=None, title='Stage timings'):
        """Print the table, and log a one-line digest.

        The root logger writes to stdout, so logging the full table as well
        would print everything twice.
        """
        text = self.format_summary(total_stages, title)
        print(text)
        rows = self.summary_rows(total_stages)
        if rows:
            top = ', '.join(f"{r['stage']} {r['seconds']:.1f}s" for r in rows[:3])
            logging.info(f'Stage timings — total {sum(r["seconds"] for r in rows):.1f}s; slowest: {top}')
        return text

    def to_csv(self, path):
        """Write the per-(generation, stage) records; aggregate with pandas."""
        if not self.enabled:
            return
        import pandas as pd
        pd.DataFrame(self.records).to_csv(path, index=False)
        logging.info(f'Wrote {len(self.records)} timing records to {path}.')
