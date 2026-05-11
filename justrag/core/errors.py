from __future__ import annotations


class JustragError(Exception):
    """Base class for all domain-specific errors."""

    def __init__(self, message: str, *, code: str, remediation: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.remediation = remediation


class ConfigError(JustragError):
    """Invalid justrag.yaml."""


class CorpusError(JustragError):
    """Cannot load/parse corpus documents."""


class ConnectorError(JustragError):
    """Provider call failed."""


class ProviderAuthError(ConnectorError):
    """Authentication failed (401/403)."""


class ProviderQuotaError(ConnectorError):
    """Quota exceeded or rate-limited (429)."""


class CostBudgetError(JustragError):
    """Estimated or actual cost exceeded budget."""


class ModuleError(JustragError):
    """Module-level execution failure."""


class FixApplyError(JustragError):
    """Could not safely rewrite justrag.yaml."""
