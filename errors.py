"""Exceptions whose message is safe and useful to show to an end user.

Anything that is *not* a ``UserFacingError`` is treated as internal: it is logged server-side and
the user sees a generic message (see ``service.friendly_error``).
"""


class UserFacingError(Exception):
    """An error whose message is safe to show to a visitor."""
