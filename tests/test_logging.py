import logging

from app.core.logging import configure_logging


def test_configure_logging_keeps_app_info_and_root_warning():
    try:
        assert configure_logging("DEBUG") == logging.DEBUG
        assert logging.getLogger("app").level == logging.DEBUG
        assert logging.getLogger().level == logging.WARNING
    finally:
        configure_logging("WARNING")


def test_invalid_level_falls_back_to_info():
    try:
        assert configure_logging("NOT-A-LEVEL") == logging.INFO
        assert logging.getLogger("app").level == logging.INFO
    finally:
        configure_logging("WARNING")
