"""The tool's own errors (FINDINGS B4)."""


class ErasureProofError(RuntimeError):
    """A failure the user can fix, raised with a message written for them.

    The CLI prints it as one line. Any other exception, a plain RuntimeError included, is a
    bug and keeps its traceback. A RuntimeError subclass, so existing `except RuntimeError`
    handlers still catch it.
    """
