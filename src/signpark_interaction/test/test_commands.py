"""Tests for the spot chooser and the keyword parser (no ROS, no model needed)."""
from signpark_interaction.commands import (KeywordParser, Request, SpotView, _request_from, choose,
                                           normalise_spot_id)

SPOTS = [
    SpotView('P01', 'perpendicular', 'head_in', True, True, 4, 6, 12),
    SpotView('P02', 'perpendicular', 'back_in', False, True, 7, 6, 15),
    SpotView('P03', 'perpendicular', 'head_in', False, True, 10, 6, 18),
    SpotView('P04', 'perpendicular', 'no_parking', False, True, 13, 6, 21),
    SpotView('P05', 'perpendicular', 'back_in', False, False, 16, 6, 24),   # not seen yet
    SpotView('L01', 'parallel', 'parallel', False, True, 5, -5, 14),
    SpotView('A01', 'angled', 'angled', False, True, 30, -5, 38),
    SpotView('A02', 'angled', 'unknown', False, True, 33, -5, 41),
]


def test_never_picks_illegal_spots():
    for m in ('any', 'head_in', 'back_in', 'parallel', 'angled'):
        for near in ('entrance', 'car', 'far_from_entrance', 'any'):
            c = choose(Request(maneuver=m, near=near), SPOTS, car_xy=(0, 0))
            assert c.spot is None or c.spot.id not in ('P01', 'P04', 'A02', 'P05')
            assert c.spot is None or m == 'any' or c.spot.sign_class == m


def test_ranking():
    assert choose(Request(near='entrance'), SPOTS).spot.id == 'L01'
    assert choose(Request(near='far_from_entrance'), SPOTS).spot.id == 'A01'
    assert choose(Request(maneuver='back_in', near='far_from_entrance'), SPOTS).spot.id == 'P02'  # P05 unseen
    assert choose(Request(near='car'), SPOTS, car_xy=(31, -5)).spot.id == 'A01'
    assert choose(Request(avoid=['L01'], near='entrance'), SPOTS).spot.id == 'P02'


def test_explicit_spot_explains_refusals():
    assert choose(Request(spot_id='P03'), SPOTS).spot.id == 'P03'
    for sid, word in (('P01', 'occupied'), ('P04', 'NO PARKING'), ('A02', 'not been read'),
                      ('P05', 'not been seen')):
        c = choose(Request(spot_id=sid), SPOTS)
        assert c.spot is None and word in c.message
    c = choose(Request(spot_id='P02', maneuver='head_in'), SPOTS)
    assert c.spot is None and 'back-in only' in c.message
    assert choose(Request(spot_id='Z9'), SPOTS).spot is None


def test_no_match_lists_alternatives():
    spots = [s for s in SPOTS if s.geometry != 'parallel']
    c = choose(Request(maneuver='parallel'), spots)
    assert c.spot is None and 'no free parallel spot' in c.message


def test_spot_id_normalisation():
    assert normalise_spot_id('p5') == 'P05' and normalise_spot_id('L-02') == 'L02'
    assert normalise_spot_id('A 3') == 'A03' and normalise_spot_id('spot') is None


def test_llm_output_is_sanitised():
    r = _request_from({'action': 'park', 'spot_id': 'p7', 'maneuver': 'sideways', 'near': 'moon',
                       'method': 'rl', 'avoid': ['p4']})
    assert (r.spot_id, r.maneuver, r.near, r.method, r.avoid) == ('P07', 'any', 'any', 'rl', ['P04'])
    assert _request_from({}).action == 'unknown'
    assert _request_from({'action': 'park', 'spot_id': 'null'}).spot_id is None


def test_keyword_parser():
    k = KeywordParser()
    assert k.parse('back in near the entrance').key()[2:4] == ('back_in', 'entrance')
    assert k.parse('park in p4').spot_id == 'P04'
    assert k.parse('stop').action == 'stop'
    assert k.parse('which spots are free?').action == 'list'
    assert k.parse('hello there').action == 'unknown'


def test_unseen_spots_are_never_assumed_free():
    unseen = [SpotView(s.id, s.geometry, s.sign_class, False, False, s.x, s.y, s.dist_to_entrance) for s in SPOTS]
    c = choose(Request(), unseen)
    assert c.spot is None and 'not seen by the lidar' in c.message
    assert 'not seen by the lidar' in choose(Request(action='list'), unseen).message
