"""Which addresses are this computer (THREATS T25)."""

from urllib.parse import urlsplit

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def is_local(url: str) -> bool:
    """A local service must be reached directly: with HTTP_PROXY set, both urllib and httpx send
    even localhost traffic, so every chunk and the API key, to the proxy."""
    return (urlsplit(url).hostname or "") in LOCAL_HOSTS
