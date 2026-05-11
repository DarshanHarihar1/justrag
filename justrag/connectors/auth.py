from __future__ import annotations

import os

from justrag.core.errors import ConfigError, ProviderAuthError


def resolve_api_key(
    explicit_api_key: str | None,
    *,
    env_var: str | None = None,
    required: bool = True,
) -> str | None:
    if explicit_api_key:
        return explicit_api_key
    if env_var:
        value = os.getenv(env_var)
        if value:
            return value
    if required:
        raise ConfigError(
            "Missing API key for connector.",
            code="config.missing_api_key",
            remediation=f"Set {env_var} or provide api_key in config." if env_var else "Provide api_key in config.",
        )
    return None


def ensure_auth_available(api_key: str | None, *, provider: str) -> None:
    if api_key:
        return
    raise ProviderAuthError(
        f"Authentication is required for provider '{provider}'.",
        code="connector.auth.missing",
        remediation="Set provider API credentials using BYOK configuration.",
    )
