from navsim.emitters import norad_from_tle

STARLINK_LINE1 = "1 44714U 19074B   26348.50000000  .00001000  00000+0  10000-3 0  9990"


def test_norad_from_tle():
    assert norad_from_tle(STARLINK_LINE1) == 44714
    assert norad_from_tle("1 00005U 58002B   26348.5") == 5
    # Alpha-5 catalog numbers: A0000 = 100000; I and O are skipped
    assert norad_from_tle("1 A0000U 26001A   26348.5") == 100000
    assert norad_from_tle("1 J1234U 26001A   26348.5") == 181234
    assert norad_from_tle("1 Z9999U 26001A   26348.5") == 339999
