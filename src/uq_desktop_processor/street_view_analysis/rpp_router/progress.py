"""Progress-bar compatibility helper with a lightweight fallback when tqdm is unavailable."""

import logging
from collections.abc import Iterable
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


try:
    from tqdm import tqdm
except ImportError:

    def tqdm[T](iterable: Iterable[T], desc: str = "", total: int | None = None, **kwargs: Any) -> Iterable[T]:
        """
        Provide a minimal fallback when ``tqdm`` is unavailable.

        Logs a status message and returns the original iterable unchanged.
        Additional arguments are accepted for compatibility with ``tqdm``.

        :param iterable: Iterable being processed.
        :param desc: Optional progress description.
        :param total: Optional expected item count; ignored by the fallback.
        :param kwargs: Additional ``tqdm`` options; ignored by the fallback.
        :return: Original iterable without progress tracking.

        Example::
            In: tqdm(items, desc="Processing files")
            Out: original items iterable
        """
        _ = total, kwargs
        if desc:
            logger.info("   %s...", desc)
        return iterable
