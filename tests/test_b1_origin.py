"""``matrix_caller.origin``: the one enabled DM a route key names, resolved without ever splitting on ``:``."""

import pytest

from b1_support import EVENT_V3, ROOM_CLASSIC, ROOM_V12, ROOM_V12_DASH_UNDER, dm_key
from matrix_caller.origin import OriginError, check_unambiguous_rooms, origin_room


def code(route, platform="matrix", rooms=(ROOM_V12,)):
    with pytest.raises(OriginError) as caught:
        origin_room(route, platform, rooms)
    return caught.value.code


def test_room_v12_colonless_and_classic_ids_resolve_identically():
    assert ":" not in ROOM_V12 and ":" not in ROOM_V12_DASH_UNDER
    assert "-" in ROOM_V12_DASH_UNDER and "_" in ROOM_V12_DASH_UNDER
    assert origin_room(dm_key(ROOM_V12), "matrix", [ROOM_V12]) == ROOM_V12
    assert origin_room(dm_key(ROOM_V12_DASH_UNDER), "matrix", [ROOM_V12_DASH_UNDER]) == ROOM_V12_DASH_UNDER
    assert origin_room(dm_key(ROOM_V12_DASH_UNDER), "matrix", [ROOM_V12, ROOM_V12_DASH_UNDER, ROOM_CLASSIC]) == ROOM_V12_DASH_UNDER
    assert origin_room(dm_key(ROOM_CLASSIC), "matrix", [ROOM_CLASSIC]) == ROOM_CLASSIC
    assert origin_room(dm_key(ROOM_CLASSIC), "matrix", [ROOM_V12, ROOM_CLASSIC]) == ROOM_CLASSIC


@pytest.mark.parametrize("room", [ROOM_V12, ROOM_V12_DASH_UNDER, ROOM_CLASSIC])
def test_v3_thread_tail_is_accepted(room):
    assert origin_room(dm_key(room, EVENT_V3), "matrix", [room]) == room


@pytest.mark.parametrize("tail", [
    "$legacy:example.org",           # legacy colon event id
    "$" + "A" * 42, "$" + "A" * 44,  # wrong length
    "$" + "A" * 42 + "!",            # outside the url-safe alphabet
    "A" * 43,                        # no sigil
    "$" + "A" * 43 + ":more",       # trailing garbage
    "", "x",
])
def test_legacy_or_malformed_thread_tails_are_refused(tail):
    assert code(f"agent:main:matrix:dm:{ROOM_V12}:{tail}") in ("thread_event_invalid", "room_not_enabled")


@pytest.mark.parametrize("route", [
    f"agent:main:matrix:group:{ROOM_V12}",            # group
    f"agent:main:matrix:thread:{ROOM_V12}",           # thread chat type
    f"agent:work:matrix:dm:{ROOM_V12}",               # named profile
    f"agent:main~:matrix:dm:{ROOM_V12}",              # profile literally named main
    f"agent:main:telegram:dm:{ROOM_V12}",             # other platform in the key
    f"agent:main:matrix:dm:{ROOM_V12}:@owner:example.org",  # participant tail, not a thread
    f" agent:main:matrix:dm:{ROOM_V12}", f"agent:main:matrix:dm:{ROOM_V12} ",
    f"detached:{ROOM_V12}", "", "agent:main:matrix:dm:",
])
def test_non_dm_profile_detached_and_garbled_routes_are_refused(route):
    assert code(route)


def test_platform_type_length_and_charset_fail_closed():
    assert code(dm_key(ROOM_V12), platform="telegram") == "platform_not_matrix"
    assert code(dm_key(ROOM_V12), platform="") == "platform_not_matrix"
    assert code(None) == "route_key_invalid" and code(b"agent") == "route_key_invalid"
    assert code(dm_key(ROOM_V12) + "é") == "route_key_invalid"
    assert code(dm_key(ROOM_V12) + "\n") == "route_key_invalid"
    assert code(dm_key(ROOM_V12) + "\x00") == "route_key_invalid"
    assert code("agent:main:matrix:dm:" + "!" + "a" * 1100, rooms=["!" + "a" * 1100]) == "route_key_invalid"


def test_a_room_that_is_not_enabled_is_refused():
    assert code(dm_key("!other:example.org")) == "room_not_enabled"
    assert code(dm_key(ROOM_V12), rooms=[]) == "room_not_enabled"
    assert code(dm_key(ROOM_V12[:-1])) == "room_not_enabled"  # a prefix of an enabled room is another room
    assert code(dm_key(ROOM_V12 + "x")) == "room_not_enabled"


def test_prefix_ambiguous_rooms_are_refused_at_check_and_at_resolution():
    check_unambiguous_rooms([ROOM_V12, ROOM_CLASSIC])
    with pytest.raises(OriginError) as caught:
        check_unambiguous_rooms(["!a:example.org", "!a:example.org:b"])
    assert caught.value.code == "ambiguous_rooms"
    with pytest.raises(OriginError) as caught:
        check_unambiguous_rooms(["!a", "!a"])
    assert caught.value.code == "duplicate_room"
    # ``!a`` + ``:`` prefixes ``!a:example.org`` even though they are different rooms: refuse, never guess.
    assert code("agent:main:matrix:dm:!a:example.org", rooms=["!a", "!a:example.org"]) == "ambiguous_rooms"


def test_error_never_echoes_the_input():
    secret = "agent:main:matrix:dm:!secret-room-name"
    with pytest.raises(OriginError) as caught:
        origin_room(secret, "matrix", [ROOM_V12])
    assert "secret-room-name" not in str(caught.value)
