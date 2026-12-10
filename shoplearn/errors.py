"""Errors the program reports to the user as a short message (never as a traceback)."""


class ShoplearnError(Exception):
    """Base class: anything the command line turns into ``error: <message>`` and exit code 1."""


class CheckpointError(ShoplearnError):
    """A checkpoint is missing, damaged, truncated or of a format version we do not read."""


class SettingsMismatchError(ShoplearnError):
    """``--resume`` was given settings that differ from the ones saved in the checkpoint."""