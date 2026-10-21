import pytest

from potholeds.osd.parse import CAMEROON_BOX, looks_like_osd, nmea_to_decimal, parse_datetime, parse_gps_text, parse_partial
from potholeds.osd.track import GpsTrack, haversine_m


@pytest.mark.parametrize("text,lat,lon,speed", [
    ("0515.3490,N,01013.5519,E,016KM/H", 5.255817, 10.225865, 16.0),       # clean OSD
    ("0405.1621.N.01132.7658.E.059KM/H", 4.086035, 11.546097, 59.0),        # dots as separators
    ("0515.8983N01013.7303E000KM/H", 5.264972, 10.228838, 0.0),             # no separators
    ("05156127N.01013.5550E009KM/H", 5.260212, 10.225917, 9.0),             # dropped decimal dot
    ("516.2659.N.01014.2637E.000KM/H", 5.271098, 10.237728, 0.0),           # leading 0 lost
])
def test_parse_gps_text(text, lat, lon, speed):
    assert parse_gps_text(text, CAMEROON_BOX) == (lat, lon, speed)


def test_parse_gps_rejects_garbage_and_outside_box():
    assert parse_gps_text("03E000KM/H") == (None, None, None)
    assert parse_gps_text("") == (None, None, None)
    assert parse_gps_text("4830.0000,N,00220.0000,E,010KM/H", CAMEROON_BOX) == (None, None, None)  # Paris
    assert parse_gps_text("0575.1000,N,01013.5519,E,016KM/H") == (None, None, None)              # 75 minutes


def test_speed_needs_three_digits():
    assert parse_gps_text("0515.5113,N,01013.5458,E,V1KM/H")[2] is None


def test_parse_partial_and_osd_detection():
    lat, lon, _ = parse_partial("516.2659.N.01014.2637E.000KM/H")
    assert lat == pytest.approx(5.271098) and lon == pytest.approx(10.237728)
    assert looks_like_osd("0515.5654N1013.5509E023")
    assert looks_like_osd("", "24/04/2026 08:38:00[ACC:ON]")
    assert not looks_like_osd("ORDER NOW", "ADD TO CART")


def test_nmea_and_datetime():
    assert nmea_to_decimal("0515.3000", "N") == pytest.approx(5.255)
    assert nmea_to_decimal("01013.5000", "W") == pytest.approx(-10.225)
    assert parse_datetime("24/04/2026 08:38:00[ACC:ON]").isoformat() == "2026-04-24T08:38:00"
    assert parse_datetime("99/99/2026 08:38:00") is None


def test_gps_track_rejects_outlier_and_interpolates():
    fixes = [(0, 5.2500, 10.2200), (2, 5.2502, 10.2201), (4, 5.2504, 10.2202), (6, 5.9000, 10.9000),
             (8, 5.2508, 10.2204), (10, 5.2510, 10.2205)]
    tr = GpsTrack(fixes)
    assert tr.rejected == 1 and len(tr) == 5
    lat, lon, src = tr.at(5.0)
    assert src == "interp" and lat == pytest.approx(5.2505, abs=1e-6)
    assert tr.at(4.0)[2] == "fix"
    assert tr.at(100.0) is None                   # too far from any fix
    assert tr.at(-10.0)[2] == "hold"
    assert haversine_m(5.25, 10.22, 5.26, 10.22) == pytest.approx(1112, rel=0.01)


def test_besafe_layout_and_tolerant_datetime():
    # Besafe equipment (large font): GPS line with ACC suffix, dashed date at the bottom
    assert parse_gps_text("0348.2130,N,01014.8332,E,051KM/H ACC:ON", CAMEROON_BOX) == (3.80355, 10.24722, 51.0)
    assert parse_gps_text("348.4653.N.Q1Q16.9697.E.059KM/H ACC:0N", CAMEROON_BOX) == (3.807755, 10.282828, 59.0)
    assert parse_datetime("20-10-2026 14:29:42").isoformat() == "2026-10-20T14:29:42"
    # small TOTAL font: OCR loses the space and colons
    assert parse_datetime("24/04/20260833.30[ACC:0N]").isoformat() == "2026-04-24T08:33:30"


def test_layouts_copy_is_identical_to_the_api():
    from pathlib import Path
    api = Path(__file__).resolve().parents[4] / "backend/app/modules/m05_ai_detection/osd_layouts.py"
    kit = Path(__file__).resolve().parents[1] / "potholeds/osd/layouts.py"
    if api.exists():
        assert api.read_text() == kit.read_text(), "potholeds/osd/layouts.py must stay a copy of the API's osd_layouts.py"
