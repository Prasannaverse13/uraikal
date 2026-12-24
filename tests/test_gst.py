import random
from datetime import date

from uraikal import gst
from uraikal.pipeline import parse_json_obj, parse_single
from uraikal.synth import inr, make_gstin


def test_gstin_checksum_known_example():
    # widely published sample GSTIN with a valid checksum
    assert gst.gstin_valid("27AAPFU0939F1ZV")
    assert not gst.gstin_valid("27AAPFU0939F1ZW")


def test_generated_gstins_are_valid():
    rng = random.Random(1)
    for _ in range(200):
        assert gst.gstin_valid(make_gstin(rng, "29", "Kaveri Agro", "C"))


def test_bad_state_code_rejected():
    body = "99AAPFU0939F1Z"
    assert not gst.gstin_valid(body + gst.gstin_checksum(body))


def test_words_round_trip():
    for n in [1, 19, 20, 99, 100, 101, 999, 1000, 1001, 99999, 100000, 123456, 1234567,
              10000000, 123456789, 2000000000]:
        assert gst.words_to_int(gst.rupees_in_words(n)) == n, n


def test_words_examples():
    assert gst.rupees_in_words(123456) == "Rupees One Lakh Twenty Three Thousand Four Hundred Fifty Six Only"
    assert gst.words_to_int("INR Twelve Lakh Five Thousand and Paise Fifty Only") == 1205000
    assert gst.words_to_int("Rupees Forty-Two Thousand Only") == 42000
    assert gst.words_to_int("nothing numeric here") is None


def test_inr_grouping():
    assert inr(1234567.5) == "12,34,567.50"
    assert inr(999) == "999.00"
    assert inr(100000) == "1,00,000.00"


def test_normalisers():
    assert gst.norm_amount("Rs. 1,23,456.70") == 123456.7
    assert gst.norm_amount("₹ 12,000/-") == 12000.0
    assert gst.norm_date("23/12/2026 10:15 AM") == "2026-12-23"
    assert gst.norm_date("23-Dec-2026") == "2026-12-23"
    assert gst.norm_alnum("MH 12 AB 1234") == "MH12AB1234"
    assert gst.norm_statecode("Karnataka (29)") == "29"
    assert gst.norm_statecode("Delhi") == "07"


def test_vehicle_formats():
    assert gst.vehicle_format_ok("MH12AB1234")
    assert gst.vehicle_format_ok("DL1C1234")
    assert gst.vehicle_format_ok("22BH1234AB")
    assert not gst.vehicle_format_ok("MH12AB12345")


def test_ewb_validity():
    assert gst.ewb_validity_days(150) == 1
    assert gst.ewb_validity_days(200) == 1
    assert gst.ewb_validity_days(201) == 2
    assert gst.ewb_valid_until(date(2026, 12, 1), 900) == date(2026, 12, 6)


def test_json_parsing_is_tolerant():
    assert parse_json_obj('```json\n{"a": 1, "b": "x",}\n```') == {"a": 1, "b": "x"}
    assert parse_json_obj("Here you go: {'a': None}") == {"a": None}
    assert parse_json_obj('{"a": "brace } in string"} trailing') == {"a": "brace } in string"}
    assert parse_json_obj("no json") is None


def test_single_answer_parsing():
    assert parse_single("UNREADABLE", "vehicle") is None
    assert parse_single("I don't know", "id") is None
    assert parse_single("MH 12 AB 1234.", "vehicle") == "MH12AB1234"
    assert parse_single("The vehicle number is MH12AB1234", "vehicle") == "MH12AB1234"
