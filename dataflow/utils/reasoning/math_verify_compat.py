"""
Platform-aware wrappers around math_verify's ``parse`` and ``verify``.

On Windows, math_verify runs its timeouts in a separate process and the
function it sends there cannot be pickled (huggingface/Math-Verify#79). The
error is swallowed, so ``parse`` returns ``[]`` and ``verify`` returns
``False`` even for "42" vs "42". There the built-in timeouts are turned off;
every other platform keeps math_verify's defaults. An explicit timeout passed
by the caller is always respected.
"""
import sys

from math_verify import parse as _parse
from math_verify import verify as _verify


def _timeouts_broken() -> bool:
    return sys.platform.startswith("win")


def parse(pred, **kwargs):
    if _timeouts_broken():
        kwargs.setdefault("parsing_timeout", None)
    return _parse(pred, **kwargs)


def verify(gold, target, **kwargs):
    if _timeouts_broken():
        kwargs.setdefault("timeout_seconds", None)
    return _verify(gold, target, **kwargs)
