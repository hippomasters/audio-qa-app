"""Errors with a message that the user can read."""


class JobError(Exception):
    """The job failed. The message says what happened and what to do."""


GPU_FULL = "The graphics card ran out of memory. Close other programs that use it (games, video editors) and try again."
