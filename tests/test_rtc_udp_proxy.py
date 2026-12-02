from argparse import ArgumentTypeError
from unittest.mock import Mock

import pytest

from infra import rtc_udp_proxy

BIND_IP = "100.64.0.10"
PEER = ("100.64.0.42", 50000)
DATAGRAM = b"synthetic datagram"


def forward(relay, listener, address, *, sent=len(DATAGRAM)):
    upstream = Mock()
    upstream.send.return_value = sent
    upstream.recv.return_value = DATAGRAM
    listener.recvfrom.return_value = DATAGRAM, address
    listener.sendto.return_value = sent
    key = (listener, address)
    relay.flows[key] = rtc_udp_proxy.Flow(upstream, 0)
    relay.from_peer(listener)
    relay.from_sfu(key)
    upstream.send.assert_called_once_with(DATAGRAM)
    listener.sendto.assert_called_with(DATAGRAM, address)


def test_counts_only_forwarded_packets_for_the_confirmed_tailnet_peer(capsys):
    relay = rtc_udp_proxy.MediaRelay(Mock(), BIND_IP, observed_peer=PEER[0])
    relay.tailnet_listener = tailnet = Mock()
    forward(relay, tailnet, PEER)
    forward(relay, tailnet, (PEER[0], 50001))
    forward(relay, tailnet, ("100.64.0.43", PEER[1]))
    forward(relay, Mock(), PEER)
    forward(relay, tailnet, PEER, sent=0)
    relay.report_observation()
    assert capsys.readouterr().out == "UDP 7882 observation: peer_to_sfu=2 sfu_to_peer=2\n"


def test_unobserved_relay_stays_silent(capsys):
    relay = rtc_udp_proxy.MediaRelay(Mock(), BIND_IP)
    relay.tailnet_listener = Mock()
    forward(relay, relay.tailnet_listener, PEER)
    relay.report_observation()
    assert (relay.peer_to_sfu, relay.sfu_to_peer) == (0, 0)
    assert not capsys.readouterr().out


@pytest.mark.parametrize("address", [BIND_IP, "127.0.0.1", "100.128.0.1", "fd7a::42", "not-an-ip"])
def test_observer_rejects_bind_ip_and_addresses_outside_tailnet_ipv4(address):
    with pytest.raises(ArgumentTypeError, match="distinct tailnet IPv4"):
        rtc_udp_proxy.tailnet_peer(address, bind_ip=BIND_IP)


def test_observer_accepts_a_distinct_tailnet_address():
    assert rtc_udp_proxy.tailnet_peer(PEER[0], bind_ip=BIND_IP) == PEER[0]


def test_cli_requires_explicit_bind_address(monkeypatch):
    monkeypatch.delenv("MATRIX_CALLER_UDP_BIND", raising=False)
    with pytest.raises(SystemExit):
        rtc_udp_proxy.parse_args([])
    args = rtc_udp_proxy.parse_args(["--bind", BIND_IP, "--observe-peer", PEER[0]])
    assert (args.bind, args.port, args.observe_peer) == (BIND_IP, 7882, PEER[0])
    with pytest.raises(SystemExit):
        rtc_udp_proxy.parse_args(["--bind", "0.0.0.0"])
