"""Run the stock `chemprop` CLI with one tracking-only change: Lightning's CSVLogger flushes metrics.csv every step.

chemprop falls back to Lightning's CSVLogger when tensorboard is absent, and that logger writes metrics.csv every 100
steps by default, so a small dataset would show nothing until the end of training. Flushing every logged step lets the
live curves follow the run. Nothing about training changes. Usage: python chemprop_launch.py train --epochs 5 ...
"""

from lightning.pytorch.loggers import CSVLogger

_original_init = CSVLogger.__init__


def _init(self, *args, **kwargs):
    kwargs.setdefault("flush_logs_every_n_steps", 1)
    _original_init(self, *args, **kwargs)


CSVLogger.__init__ = _init

from chemprop.cli.main import main

if __name__ == "__main__":
    main()
