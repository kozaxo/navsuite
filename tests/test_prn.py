from navsim.emitters import MAX_PRN, leo_prn, norad_from_tle

STARLINK_LINE1 = "1 44714U 19074B   26348.50000000  .00001000  00000+0  10000-3 0  9990"


def test_norad_from_tle():
    assert norad_from_tle(STARLINK_LINE1) == 44714
    assert norad_from_tle("1 00005U 58002B   26348.5") == 5
    # Alpha-5 catalog numbers: A0000 = 100000; I and O are skipped
    assert norad_from_tle("1 A0000U 26001A   26348.5") == 100000
    assert norad_from_tle("1 J1234U 26001A   26348.5") == 181234
    assert norad_from_tle("1 Z9999U 26001A   26348.5") == 339999


def test_leo_prn_is_int16_and_run_independent():
    for norad in (1, 44714, 69998, MAX_PRN, MAX_PRN + 1, 339999):
        prn = leo_prn(norad)
        assert 1 <= prn <= MAX_PRN
        assert prn == leo_prn(norad)
    assert leo_prn(44714) == 44714 - MAX_PRN
    assert leo_prn(MAX_PRN) == MAX_PRN
    assert leo_prn(MAX_PRN + 1) == 1
