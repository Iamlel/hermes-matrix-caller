"""Bounded UDP media relay between a private/tailnet interface and a loopback LiveKit UDP port.

Bind address is REQUIRED (``--bind`` or ``MATRIX_CALLER_UDP_BIND``): there is no default IP.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import os
import signal
import socket
import time
from dataclasses import dataclass

DEFAULT_PORT = 7882
DEFAULT_UPSTREAM_HOST = "127.0.0.1"
DEFAULT_UPSTREAM_PORT = 17882
DEFAULT_INTERFACES = ("tailscale0", "lo")
TAILNET = ipaddress.IPv4Network("100.64.0.0/10")
MAX_DATAGRAM = 16384
MAX_FLOWS = 48
FLOW_IDLE_SECONDS = 45


@dataclass
class Flow:
    upstream: socket.socket
    last_activity: float


class MediaRelay:
    def __init__(
        self,
        loop,
        bind_ip: str,
        *,
        port: int = DEFAULT_PORT,
        upstream: tuple[str, int] = (DEFAULT_UPSTREAM_HOST, DEFAULT_UPSTREAM_PORT),
        interfaces: tuple[str, ...] = DEFAULT_INTERFACES,
        observed_peer: str | None = None,
    ):
        self.loop = loop
        self.bind_addr = (bind_ip, port)
        self.upstream = upstream
        self.interfaces = tuple(interfaces)
        self.flows: dict[tuple[socket.socket, tuple[str, int]], Flow] = {}
        self.listeners: list[socket.socket] = []
        self.tailnet_listener: socket.socket | None = None
        self.observed_peer = observed_peer
        self.peer_to_sfu = 0
        self.sfu_to_peer = 0

    def start(self):
        for interface in self.interfaces:
            listener = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.listeners.append(listener)
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, interface.encode() + b"\0")
            listener.setblocking(False)
            listener.bind(self.bind_addr)
            self.loop.add_reader(listener, self.from_peer, listener)
            if interface != "lo" and self.tailnet_listener is None:
                self.tailnet_listener = listener

    def observes(self, listener, address):
        return listener is self.tailnet_listener and address[0] == self.observed_peer

    def report_observation(self):
        if self.observed_peer is not None:
            print(
                f"UDP {self.bind_addr[1]} observation: peer_to_sfu={self.peer_to_sfu} sfu_to_peer={self.sfu_to_peer}",
                flush=True,
            )

    def from_peer(self, listener):
        try:
            packet, address = listener.recvfrom(MAX_DATAGRAM + 1)
            if not packet or len(packet) > MAX_DATAGRAM:
                return
            key = (listener, address)
            now = time.monotonic()
            flow = self.flows.get(key)
            if flow is None:
                if len(self.flows) >= MAX_FLOWS:
                    return
                upstream = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                try:
                    upstream.setblocking(False)
                    upstream.connect(self.upstream)
                    self.loop.add_reader(upstream, self.from_sfu, key)
                except OSError:
                    upstream.close()
                    return
                flow = self.flows[key] = Flow(upstream, now)
            flow.last_activity = now
            sent = flow.upstream.send(packet)
            if sent == len(packet) and self.observes(listener, address):
                self.peer_to_sfu += 1
        except OSError:
            return

    def from_sfu(self, key):
        flow = self.flows.get(key)
        if flow is None:
            return
        try:
            packet = flow.upstream.recv(MAX_DATAGRAM + 1)
            if packet and len(packet) <= MAX_DATAGRAM:
                listener, address = key
                sent = listener.sendto(packet, address)
                if sent == len(packet) and self.observes(listener, address):
                    self.sfu_to_peer += 1
        except OSError:
            return

    def drop(self, key):
        flow = self.flows.pop(key)
        self.loop.remove_reader(flow.upstream)
        flow.upstream.close()

    def expire(self):
        now = time.monotonic()
        for key, flow in list(self.flows.items()):
            if now - flow.last_activity > FLOW_IDLE_SECONDS:
                self.drop(key)

    def close(self):
        for key in list(self.flows):
            self.drop(key)
        for listener in self.listeners:
            self.loop.remove_reader(listener)
            listener.close()


def ipv4_address(value: str) -> str:
    try:
        addr = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError:
        raise argparse.ArgumentTypeError("expected an IPv4 address") from None
    if addr.is_unspecified or addr.is_multicast:
        raise argparse.ArgumentTypeError("refusing wildcard or multicast bind address")
    return str(addr)


def tailnet_peer(value: str, *, bind_ip: str | None = None) -> str:
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError:
        raise argparse.ArgumentTypeError("expected a distinct tailnet IPv4") from None
    if address not in TAILNET or (bind_ip is not None and str(address) == bind_ip):
        raise argparse.ArgumentTypeError("expected a distinct tailnet IPv4")
    return str(address)


async def run(
    bind_ip: str,
    *,
    port: int = DEFAULT_PORT,
    upstream: tuple[str, int] = (DEFAULT_UPSTREAM_HOST, DEFAULT_UPSTREAM_PORT),
    interfaces: tuple[str, ...] = DEFAULT_INTERFACES,
    observed_peer: str | None = None,
):
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop.set)
    relay = MediaRelay(loop, bind_ip, port=port, upstream=upstream, interfaces=interfaces, observed_peer=observed_peer)
    if observed_peer is not None:
        loop.add_signal_handler(signal.SIGUSR1, relay.report_observation)
    try:
        relay.start()
        print(f"Media relay bound on port {port} ({', '.join(interfaces)})", flush=True)
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), 5)
            except TimeoutError:
                relay.expire()
    finally:
        relay.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Relay LiveKit UDP media on configured private interfaces only.")
    parser.add_argument(
        "--bind",
        default=os.environ.get("MATRIX_CALLER_UDP_BIND"),
        type=ipv4_address,
        help="IPv4 address to bind (required unless MATRIX_CALLER_UDP_BIND is set)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("MATRIX_CALLER_UDP_PORT", str(DEFAULT_PORT))),
        help=f"UDP listen port (default {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--upstream-host",
        default=os.environ.get("MATRIX_CALLER_UDP_UPSTREAM_HOST", DEFAULT_UPSTREAM_HOST),
        type=ipv4_address,
        help=f"Loopback LiveKit UDP host (default {DEFAULT_UPSTREAM_HOST})",
    )
    parser.add_argument(
        "--upstream-port",
        type=int,
        default=int(os.environ.get("MATRIX_CALLER_UDP_UPSTREAM_PORT", str(DEFAULT_UPSTREAM_PORT))),
        help=f"Loopback LiveKit UDP port (default {DEFAULT_UPSTREAM_PORT})",
    )
    parser.add_argument(
        "--interface",
        action="append",
        dest="interfaces",
        help="Interface to bind with SO_BINDTODEVICE (repeatable; default: tailscale0, lo)",
    )
    parser.add_argument(
        "--observe-peer",
        help="Emit packet counters for one distinct tailnet IPv4 on SIGUSR1",
    )
    args = parser.parse_args(argv)
    if not args.bind:
        parser.error("--bind (or MATRIX_CALLER_UDP_BIND) is required")
    if not 0 < args.port < 65536 or not 0 < args.upstream_port < 65536:
        parser.error("ports must be between 1 and 65535")
    if args.observe_peer is not None:
        try:
            args.observe_peer = tailnet_peer(args.observe_peer, bind_ip=args.bind)
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    args.interfaces = tuple(args.interfaces) if args.interfaces else DEFAULT_INTERFACES
    return args


if __name__ == "__main__":
    cli = parse_args()
    asyncio.run(
        run(
            cli.bind,
            port=cli.port,
            upstream=(cli.upstream_host, cli.upstream_port),
            interfaces=cli.interfaces,
            observed_peer=cli.observe_peer,
        )
    )
