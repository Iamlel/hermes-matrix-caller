"""Scoped push egress for the isolated Synapse: an HTTPS CONNECT proxy for exact host:port pairs only.

Optional scoped push egress proxy run via ``infra/compose.push-egress.yaml``. Synapse's pusher uses its proxied, blocklisted HTTP client: it
reaches this proxy without the IP blocklist and sends ``CONNECT host:port``. Name resolution therefore
happens here, so this proxy enforces what the blocklist would have:
- only allowlisted pairs;
- only global unicast addresses outside Synapse's default blocklist, resolved here; every answer must pass,
  and the connection goes to a vetted address, never back to the name;
- no plain HTTP forwarding;
- bounded headers, concurrency, idle time and tunnel lifetime.

TLS stays end to end between Synapse and the gateway. This proxy never sees push content. It logs only
fixed outcome classes and counts: no addresses, paths, push keys or payload bytes.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import logging
import socket
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable

LOG = logging.getLogger("push-egress")
MAX_HEADER_BYTES = 4096
HEADER_TIMEOUT_S = 5.0
CONNECT_TIMEOUT_S = 10.0
IDLE_TIMEOUT_S = 120.0
MAX_TUNNEL_S = 600.0
MAX_CONNECTIONS = 32

Resolver = Callable[[str, int], Awaitable[list[str]]]
Connector = Callable[[str, int], Awaitable[tuple[asyncio.StreamReader, asyncio.StreamWriter]]]


async def system_resolver(host: str, port: int) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


def parse_allow(values: Iterable[str]) -> frozenset[tuple[str, int]]:
    pairs = set()
    for value in values:
        host, sep, port = value.rpartition(":")
        if not sep or not host or not port.isdigit() or not 0 < int(port) < 65536:
            raise ValueError("allow entries must be host:port")
        host = host.lower().rstrip(".")
        if not host.replace("-", "").replace(".", "").isalnum() or host.startswith(".") or ".." in host:
            raise ValueError("allow entries must be plain DNS names")
        if host == "invalid" or host.endswith(".invalid"):
            raise ValueError("reserved .invalid names cannot be allowed")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            pairs.add((host, int(port)))
            continue
        raise ValueError("allow entries must be DNS names, not addresses")
    if not pairs:
        raise ValueError("at least one allow entry is required")
    return frozenset(pairs)


# Pinned Synapse 1.165 DEFAULT_IP_RANGE_BLOCKLIST, plus translation and tunnelling prefixes that can wrap a
# private IPv4 address. The proxy stands in for Synapse's blocklist, which a proxied request bypasses.
BLOCKED = tuple(ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "192.0.0.0/24",
    "169.254.0.0/16", "192.88.99.0/24", "198.18.0.0/15", "192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24",
    "224.0.0.0/4", "::1/128", "fe80::/10", "fc00::/7", "2001:db8::/32", "ff00::/8", "fec0::/10",
    "0.0.0.0/8", "240.0.0.0/4", "::/96", "64:ff9b::/96", "64:ff9b:1::/48", "2002::/16", "2001::/32", "100::/64"))


def public(address: str) -> bool:
    if "%" in address:
        return False  # zoned addresses are link-scoped
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not any(ip in net for net in BLOCKED if net.version == ip.version)


class EgressProxy:
    def __init__(self, allow: frozenset[tuple[str, int]], *, resolver: Resolver = system_resolver,
                 address_check: Callable[[str], bool] = public, connector: Connector = asyncio.open_connection,
                 max_connections: int = MAX_CONNECTIONS,
                 idle_timeout_s: float = IDLE_TIMEOUT_S, max_tunnel_s: float = MAX_TUNNEL_S) -> None:
        self.allow = allow
        self.resolver = resolver
        self.address_check = address_check
        self.connector = connector
        self.idle_timeout_s = idle_timeout_s
        self.max_tunnel_s = max_tunnel_s
        self.slots = asyncio.Semaphore(max_connections)
        self.counts: Counter[str] = Counter()

    def _outcome(self, kind: str) -> None:
        self.counts[kind] += 1
        # Healthcheck probes are refused like any other destination, but counted apart and kept out of INFO,
        # so real refusals stay visible.
        LOG.log(logging.DEBUG if kind == "health_probe" else logging.INFO, "push_egress outcome=%s", kind)

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self.slots.locked():
            self._outcome("busy")
            await self._reply(writer, 503, "Busy")
            return
        async with self.slots:
            try:
                await self._serve(reader, writer)
            except Exception:
                self._outcome("error")
            finally:
                writer.close()
                await asyncio.gather(writer.wait_closed(), return_exceptions=True)

    async def _reply(self, writer: asyncio.StreamWriter, code: int, reason: str) -> None:
        # RFC 9110: a 2xx to CONNECT carries no Content-Length.
        extra = "" if code == 200 else "Content-Length: 0\r\nConnection: close\r\n"
        writer.write(f"HTTP/1.1 {code} {reason}\r\n{extra}\r\n".encode())
        await asyncio.gather(writer.drain(), return_exceptions=True)
        if code != 200:
            writer.close()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), HEADER_TIMEOUT_S)
        except (asyncio.LimitOverrunError, asyncio.IncompleteReadError, TimeoutError):
            self._outcome("bad_request")
            await self._reply(writer, 400, "Bad Request")
            return
        if len(head) > MAX_HEADER_BYTES:
            self._outcome("bad_request")
            await self._reply(writer, 431, "Request Header Fields Too Large")
            return
        try:
            method, target, version = head.split(b"\r\n", 1)[0].decode("ascii").split(" ")
        except (UnicodeDecodeError, ValueError):
            self._outcome("bad_request")
            await self._reply(writer, 400, "Bad Request")
            return
        if method != "CONNECT" or not version.startswith("HTTP/1."):
            self._outcome("method_refused")
            await self._reply(writer, 405, "Method Not Allowed")
            return
        host, sep, port = target.rpartition(":")
        key = (host.lower().rstrip("."), int(port)) if sep and port.isdigit() else None
        if key is None or key not in self.allow:
            self._outcome("health_probe" if key == HEALTH_KEY else "destination_refused")
            await self._reply(writer, 403, "Forbidden")
            return
        try:
            addresses = await asyncio.wait_for(self.resolver(*key), CONNECT_TIMEOUT_S)
        except Exception:
            self._outcome("resolve_failed")
            await self._reply(writer, 502, "Bad Gateway")
            return
        if not addresses or not all(self.address_check(a) for a in addresses):
            self._outcome("address_refused")  # any non-global answer refuses the whole name (rebinding)
            await self._reply(writer, 403, "Forbidden")
            return
        upstream = None
        for address in addresses:  # every answer was vetted above; connect to a vetted address, never the name
            try:
                upstream = await asyncio.wait_for(self.connector(address, key[1]), CONNECT_TIMEOUT_S)
                break
            except Exception:
                continue
        if upstream is None:
            self._outcome("connect_failed")
            await self._reply(writer, 502, "Bad Gateway")
            return
        up_reader, up_writer = upstream
        await self._reply(writer, 200, "Connection Established")
        self._outcome("tunnel")
        try:
            await asyncio.wait_for(asyncio.gather(self._pipe(reader, up_writer), self._pipe(up_reader, writer)),
                                   self.max_tunnel_s)
        except TimeoutError:
            self._outcome("tunnel_lifetime")
        finally:
            up_writer.close()
            await asyncio.gather(up_writer.wait_closed(), return_exceptions=True)

    async def _pipe(self, source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
        try:
            while chunk := await asyncio.wait_for(source.read(65536), self.idle_timeout_s):
                sink.write(chunk)
                await sink.drain()
        except (TimeoutError, ConnectionError):
            pass
        finally:
            if sink.can_write_eof():
                try:
                    sink.write_eof()
                except (OSError, RuntimeError):
                    pass


HEALTH_KEY = ("healthcheck.invalid", 443)  # .invalid is reserved (RFC 6761); parse_allow also refuses it below
HEALTH_TARGET = b"CONNECT healthcheck.invalid:443 HTTP/1.1\r\nHost: healthcheck.invalid:443\r\n\r\n"


async def health_check(listen: str, *, timeout_s: float = 3.0) -> bool:
    """Container healthcheck: the listener is up AND refuses a non-allowlisted CONNECT with 403.

    It goes through the real request path, needs no DNS or network, and never opens a tunnel. The image's own
    HEALTHCHECK probes Synapse on :8008, which this container does not run, so the override replaces it."""
    host, _, port = listen.rpartition(":")
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, int(port)), timeout_s)
        writer.write(HEALTH_TARGET)
        await writer.drain()
        status = await asyncio.wait_for(reader.readline(), timeout_s)
        writer.close()
    except (OSError, TimeoutError, ValueError):
        return False
    return status.startswith(b"HTTP/1.1 403 ")


async def serve(listen: str, allow: frozenset[tuple[str, int]]) -> None:
    host, _, port = listen.rpartition(":")
    proxy = EgressProxy(allow)
    server = await asyncio.start_server(proxy.handle, host, int(port), limit=MAX_HEADER_BYTES)
    LOG.info("push_egress listening allow_entries=%d", len(allow))
    async with server:
        await server.serve_forever()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--listen", default="127.0.0.1:3128")
    parser.add_argument("--allow", action="append", help="exact host:port, repeatable (required to serve)")
    parser.add_argument("--check", metavar="HOST:PORT", help="healthcheck a running proxy and exit")
    args = parser.parse_args()
    if args.check:
        return 0 if asyncio.run(health_check(args.check)) else 1
    if not args.allow:
        parser.error("--allow is required to serve")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    asyncio.run(serve(args.listen, parse_allow(args.allow)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
