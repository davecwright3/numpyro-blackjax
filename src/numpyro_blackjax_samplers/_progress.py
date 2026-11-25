"""Progress bars for the samplers' compiled loops.

tqdm draws the bars on the host. The compiled loops report to them through
``jax.debug.callback``, as NumPyro's MCMC progress bar does. A loop with a
known length reports about 20 times. An SMC run reports once per temperature
step. A disabled :class:`Progress` adds nothing to the compiled program.
"""

from __future__ import annotations

import jax

UPDATES_PER_BAR = 20


class Progress:
    """The tqdm bars of one sampler run.

    Parameters
    ----------
    enabled
        If False, every method returns at once and nothing is compiled in.
    """

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._bars: dict = {}

    def _bar(self, label, total, **kwargs):
        bar = self._bars.get(label)
        if bar is None:
            from tqdm.auto import tqdm

            bar = tqdm(total=total, desc=label, position=len(self._bars), **kwargs)
            self._bars[label] = bar
        return bar

    def steps(self, label, step, total, *, grow_by=None, **stats):
        """Report step ``step`` (0-based, traced) of a loop of ``total`` steps.

        The bar shows ``stats``, which are traced scalars, after the count.
        With ``grow_by``, the bar's total grows in multiples of ``grow_by``
        when the loop runs past it. The first ChEES warmup phase uses this when
        it extends itself.
        """
        if not self.enabled:
            return
        every = max(1, total // UPDATES_PER_BAR)
        names = tuple(stats)

        def host(step, *values):
            step = int(step)
            bar = self._bar(label, total, unit="step")
            if grow_by and step + 1 > bar.total:
                bar.total = -(-(step + 1) // grow_by) * grow_by
            bar.n = step + 1
            bar.set_postfix(
                {n: f"{float(v):.3g}" for n, v in zip(names, values, strict=True)},
                refresh=False,
            )
            bar.refresh()

        report = (step % every == 0) | ((step + 1) % total == 0)
        jax.lax.cond(
            report,
            lambda: jax.debug.callback(host, step, *stats.values()),
            lambda: None,
        )

    def tempering(self, label, run, step, tempering_param, **stats):
        """Report one SMC temperature step. The bar shows lambda from 0 to 1."""
        if not self.enabled:
            return
        names = tuple(stats)

        def host(run, step, lam, *values):
            bar = self._bar(
                f"{label} run {int(run)}",
                100,
                bar_format=(
                    "{desc}: lambda {percentage:3.0f}%|{bar}| {elapsed}{postfix}"
                ),
            )
            bar.n = min(int(100 * float(lam)), 100)
            postfix = {"step": int(step) + 1, "lambda": f"{float(lam):.2g}"} | {
                n: f"{float(v):.3g}" for n, v in zip(names, values, strict=True)
            }
            bar.set_postfix(postfix, refresh=False)
            bar.refresh()

        jax.debug.callback(host, run, step, tempering_param, *stats.values())

    def close(self):
        """Close the bars."""
        for bar in self._bars.values():
            bar.close()
        self._bars.clear()
