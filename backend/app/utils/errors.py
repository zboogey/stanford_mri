import logging

logger = logging.getLogger("app")


class ValidationError(ValueError):
    """A validation failure whose message is safe to show the client — it
    never echoes server-side file paths or other internal details."""


def log_and_sanitize(exc: Exception, safe_message: str) -> str:
    """Log the real exception server-side (it may embed server file paths,
    e.g. from nibabel/torchio) and return a fixed, client-safe message that
    never echoes them."""
    logger.exception(safe_message)
    return safe_message
