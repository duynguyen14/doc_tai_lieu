from app.services.kie_output import clean_field_value


def test_clean_field_value_strips_leading_and_trailing_junk():
    assert clean_field_value("issue_place", "  Hanoi, ") == "Hanoi"
    assert clean_field_value("issue_place", "Hà Nội.") == "Hà Nội"
    assert clean_field_value("issue_place", "- Hà Nội , ") == "Hà Nội"
    assert clean_field_value("job_title", "Trợ lý an ninh.") == "Trợ lý an ninh"
    assert clean_field_value("job_title", "Assistant Regional Security Officer.") == "Assistant Regional Security Officer"
    assert clean_field_value("organization", "  U.S. Embassy Hanoi, ") == "U.S. Embassy Hanoi"
    assert clean_field_value("note_number", ": 0635/26,") == "0635/26"
    assert clean_field_value("note_number", "JC. 29/2026.") == "JC. 29/2026"
    assert clean_field_value("passport_number", " x00104975, ") == "X00104975"
    assert clean_field_value("proposed_place_of_visa_collection", "Hanoi , Vietnam;") == "Hanoi, Vietnam"


def test_clean_field_value_preserves_valid_abbreviations_and_balanced_brackets():
    assert clean_field_value("organization", "U.S.") == "U.S."
    assert clean_field_value("organization", "ABC Corp.") == "ABC Corp."
    assert clean_field_value("organization", "XYZ Co., Ltd.") == "XYZ Co., Ltd."
    assert clean_field_value("proposed_place_of_visa_collection", "ĐSQ Việt Nam tại Paris (Pháp).") == "ĐSQ Việt Nam tại Paris (Pháp)"
    assert clean_field_value("issue_place", "(Hanoi") == "Hanoi"
    assert clean_field_value("issue_place", "Hanoi)") == "Hanoi"
    assert clean_field_value("issue_place", " , . - ") is None
