from fastapi import APIRouter

from companion import __version__

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    """Liveness for Docker's healthcheck. Does not touch Homebox or the LLM."""
    return {"status": "ok", "version": __version__}
