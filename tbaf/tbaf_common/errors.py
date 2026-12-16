"""Exception types used across TBAF.

All failures are explicit. The framework never converts a failure into a
successful measurement and never silently falls back to a different tokenizer.
"""
from __future__ import annotations


class TbafError(Exception):
    """Base class for TBAF errors."""


class AdapterLoadError(TbafError):
    """A tokenizer adapter could not be loaded by its declared identity."""


class HashMismatchError(TbafError):
    """A file hash did not match the declared/expected hash."""


class UnsupportedOperation(TbafError):
    """The operation is not supported by the tokenizer's declared contract.

    This is deliberately distinct from a bug and must be reported as
    NOT MEASURED / NOT SUPPORTED, never as a successful measurement.
    """


class SchemaValidationError(TbafError):
    """An output document failed JSON-schema validation."""


class PreregistrationDriftError(TbafError):
    """Configuration or protocol changed after the preregistration lock."""


class NotMeasuredError(TbafError):
    """A requested measurement could not be produced."""


class ModelBehaviorNotAuthorized(TbafError):
    """Downstream model-behavior execution was attempted without authorization."""
