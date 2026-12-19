"""Authentication dependency hook shared across all routers.

In production, replace the X-User-Id header fallback with verified JWT / Firebase Auth
or session middleware. All module services already scope assets, jobs, and credits by user_id.
"""

from __future__ import annotations

from fastapi import Header


def get_current_user_id(
    x_user_id: str | None = Header(default=None, alias="X-User-Id"),
) -> str:
    """Resolve the acting user ID from request headers (defaults to 'dev-user' locally)."""
    if x_user_id and x_user_id.strip():
        return x_user_id.strip()
    return "dev-user"
