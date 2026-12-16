import logging
import os

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def configure_logging(level: str | None = None) -> int:
    name = (level or os.getenv("KB_LOG_LEVEL", "INFO")).upper()
    numeric = getattr(logging, name, logging.INFO)
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=logging.WARNING, format=LOG_FORMAT)
    else:
        root.setLevel(logging.WARNING)
    logging.getLogger("app").setLevel(numeric)
    return numeric
