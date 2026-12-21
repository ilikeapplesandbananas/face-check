"""Security utilities: SSRF URL validation, bounded streaming downloads, and rate limiting."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import threading
import time
from collections import deque
from urllib.parse import urljoin, urlparse

import httpx


class UnsafeURLError(ValueError):
    """Raised when a remote URL fails SSRF / public-origin validation."""


_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".home.arpa")
_BLOCKED_EXACT_HOSTS = {"localhost", "metadata.google.internal", "metadata"}
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}


def _is_global_ip(raw_ip: str) -> bool:
    """Return True only if the IP (and any IPv4-mapped form) is globally routable."""
    try:
        ip = ipaddress.ip_address(raw_ip)
    except ValueError:
        return False

    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def validate_public_http_url(url: str) -> str:
    """Validate that a URL is a credential-free public HTTP(S) endpoint.

    Resolves DNS and rejects any URL resolving to private, loopback, link-local,
    cloud-metadata, multicast, or reserved IPv4/IPv6 ranges.
    """
    cleaned = (url or "").strip()
    if not cleaned:
        raise UnsafeURLError("URL must not be empty.")
    if len(cleaned) > 2048:
        raise UnsafeURLError("URL exceeds maximum allowed length.")

    try:
        parsed = urlparse(cleaned)
    except Exception as exc:
        raise UnsafeURLError("Malformed URL.") from exc

    if parsed.scheme.lower() not in ("http", "https"):
        raise UnsafeURLError("Only http:// and https:// URLs are allowed.")
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeURLError("URLs with embedded credentials are not allowed.")

    hostname = (parsed.hostname or "").strip().rstrip(".").lower()
    if not hostname:
        raise UnsafeURLError("URL must include a valid hostname.")
    if hostname in _BLOCKED_EXACT_HOSTS or any(hostname.endswith(sfx) for sfx in _BLOCKED_HOST_SUFFIXES):
        raise UnsafeURLError("Local and internal hostnames are not allowed.")

    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)

    # Direct IP literal check first
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        if not _is_global_ip(hostname):
            raise UnsafeURLError("Private, loopback, or reserved IP addresses are not allowed.")
        return cleaned

    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"Could not resolve hostname '{hostname}'.") from exc

    if not addr_info:
        raise UnsafeURLError(f"Hostname '{hostname}' did not resolve to any address.")

    for entry in addr_info:
        sockaddr = entry[4]
        resolved_ip = sockaddr[0]
        if not _is_global_ip(resolved_ip):
            raise UnsafeURLError("Target URL resolves to a non-public IP address.")

    return cleaned


async def safe_download_bytes(
    client: httpx.AsyncClient,
    url: str,
    max_bytes: int = 10 * 1024 * 1024,
    timeout: float = 8.0,
    max_redirects: int = 3,
) -> bytes:
    """Safely download a public HTTP(S) resource with per-hop SSRF validation and size cap."""
    current_url = url
    for _ in range(max_redirects + 1):
        current_url = await asyncio.to_thread(validate_public_http_url, current_url)
        async with client.stream(
            "GET",
            current_url,
            timeout=timeout,
            follow_redirects=False,
        ) as resp:
            if resp.status_code in _REDIRECT_STATUSES:
                location = resp.headers.get("location")
                if not location:
                    raise ValueError("Redirect response missing Location header.")
                current_url = urljoin(current_url, location)
                continue

            if resp.status_code != 200:
                raise ValueError(f"Remote resource returned HTTP {resp.status_code}.")

            content_length = resp.headers.get("content-length")
            if content_length is not None:
                try:
                    if int(content_length) > max_bytes:
                        raise ValueError("Remote resource exceeds maximum allowed size.")
                except ValueError as exc:
                    if "exceeds" in str(exc):
                        raise

            buf = bytearray()
            async for chunk in resp.aiter_bytes(chunk_size=65536):
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise ValueError("Remote resource exceeds maximum allowed size.")
            return bytes(buf)

    raise ValueError("Too many redirects while fetching remote resource.")


class SlidingWindowRateLimiter:
    """Thread-safe bounded in-memory sliding-window rate limiter."""

    def __init__(self, max_keys: int = 10_000) -> None:
        self._max_keys = max_keys
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window_seconds: float) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            if key not in self._buckets and len(self._buckets) >= self._max_keys:
                self._prune(now, window_seconds)

            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= limit:
                retry_after = max(1, int(window_seconds - (now - bucket[0])) + 1)
                return False, retry_after

            bucket.append(now)
            return True, 0

    def _prune(self, now: float, window_seconds: float) -> None:
        cutoff = now - window_seconds
        stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
        for k in stale:
            del self._buckets[k]
        # If still at capacity, drop oldest-active keys
        while len(self._buckets) >= self._max_keys:
            oldest_key = min(self._buckets, key=lambda k: self._buckets[k][-1] if self._buckets[k] else 0.0)
            del self._buckets[oldest_key]
