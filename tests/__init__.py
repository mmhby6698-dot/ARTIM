"""Test package setup.

v0.10: tests must never write champion files into the project's ``champions/``
folder. Every engine built during the test run uses a throw-away directory
unless a test sets ``champions_dir`` itself.
"""

import atexit
import shutil
import tempfile

from storage.champions import ChampionStore

_ORIGINAL_INIT = ChampionStore.__init__
_TEST_CHAMPIONS = tempfile.mkdtemp(prefix="bazosho_test_champions_")


def _isolated_init(self, directory="champions"):
    if not directory or directory == "champions":
        directory = _TEST_CHAMPIONS
    _ORIGINAL_INIT(self, directory)


ChampionStore.__init__ = _isolated_init


@atexit.register
def _cleanup():
    shutil.rmtree(_TEST_CHAMPIONS, ignore_errors=True)
