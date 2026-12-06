import pytest

from docqa.legal import (
    LegalReference,
    article_label,
    describe_units,
    find_references,
    matches,
    parse_section,
    render_citations,
    roman_to_int,
    source_fields,
    specificity,
)

ART63_K2 = (
    "Chương VIII ĐỊA GIỚI ĐƠN VỊ HÀNH CHÍNH, BẢN ĐỒ ĐỊA CHÍNH > "
    "Điều 63. Đăng ký lần đầu và đăng ký biến động > Khoản 2 (điểm a–d)"
)
ART34_K1 = "Chương V THU HỒI ĐẤT > Điều 34. Thu hồi đất vì lợi ích quốc gia > Khoản 1 (điểm đ–e)"
ART34_K5_7 = "Chương V THU HỒI ĐẤT > Điều 34. Thu hồi đất vì lợi ích quốc gia > Khoản 5–7"
ART1 = "Chương I QUY ĐỊNH CHUNG > Điều 1. Phạm vi điều chỉnh"
ART_GROUP = "Chương IX TÀI CHÍNH > Mục 2 GIÁ ĐẤT > Điều 76. Bảng giá đất > Khoản 6"


def test_parse_section_labels():
    s = parse_section(ART63_K2)
    assert (s.chapter, s.article, s.article_title) == (
        "Chương VIII",
        63,
        "Đăng ký lần đầu và đăng ký biến động",
    )
    assert s.clauses == ["2"] and s.points == ["a", "b", "c", "d"]
    assert parse_section(ART34_K1).points == ["đ", "e"]  # Vietnamese order: d, đ, e
    assert parse_section(ART34_K5_7).clauses == ["5", "6", "7"]
    whole = parse_section(ART1)
    assert whole.article == 1 and whole.clauses == [] and whole.points == []
    assert parse_section(ART_GROUP).group == "Mục 2 GIÁ ĐẤT"
    assert not parse_section("1. Tổng quan > 1.1 Mục tiêu").is_legal


def test_citations_and_source_fields():
    s = parse_section(ART63_K2)
    assert s.citation() == "Điều 63, Khoản 2"
    assert s.citation(point="a") == "Điều 63, Khoản 2, Điểm a"
    assert parse_section(ART34_K5_7).citation() == "Điều 34, Khoản 5–7"
    assert source_fields(ART1)["citation"] == "Điều 1"
    assert source_fields("Sổ tay > Nghỉ phép") == {}


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Điều 63 khoản 2 quy định gì?", [(63, "2", None)]),
        ("khoản 2 điều 63 nói gì", [(63, "2", None)]),
        ("Khoản 2 của Điều 63 thì sao?", [(63, "2", None)]),
        ("điểm a khoản 1 điều 34 là gì", [(34, "1", "a")]),
        ("Điều 109 có hiệu lực khi nào", [(109, None, None)]),
        ("So sánh Điều 33 và Điều 34", [(33, None, None), (34, None, None)]),
        ("Thời hạn sử dụng đất là bao lâu?", []),
    ],
)
def test_find_article_references(question, expected):
    refs = [(r.article, r.clause, r.point) for r in find_references(question) if r.article]
    assert refs == expected


def test_find_chapter_references():
    assert [r.chapter for r in find_references("Chương VIII quy định gì?")] == [8]
    assert roman_to_int("XIII") == 13 and roman_to_int("IV") == 4 and roman_to_int("12") == 12


def test_matches_clause_and_point_coverage():
    assert matches(ART63_K2, LegalReference(63, "2"))
    assert matches(ART63_K2, LegalReference(63))  # whole article asked
    assert not matches(ART63_K2, LegalReference(63, "1"))
    assert not matches(ART63_K2, LegalReference(62, "2"))
    assert matches(ART34_K1, LegalReference(34, "1", "e"))
    assert not matches(ART34_K1, LegalReference(34, "1", "a"))
    assert matches(ART34_K5_7, LegalReference(34, "6"))
    assert matches(ART1, LegalReference(1, "2"))  # a single-chunk article covers its clauses
    assert matches(ART63_K2, LegalReference(chapter=8))
    assert not matches(ART63_K2, LegalReference(chapter=5))


def test_render_citations():
    sources = [
        {"id": 1, "citation": "Điều 63, Khoản 2"},
        {"id": 2, "citation": "Điều 63, Khoản 2"},
        {"id": 3, "citation": None},
    ]
    assert render_citations("Phải đăng ký [1][2].", sources) == "Phải đăng ký [Điều 63, Khoản 2]."
    assert render_citations("Ý a [1:a].", sources) == "Ý a [Điều 63, Khoản 2, Điểm a]."
    assert render_citations("Khác [3] và [9].", sources) == "Khác [3] và [9]."
    chip = render_citations("X [1].", sources, template=":blue-background[{}]")
    assert chip == "X :blue-background[Điều 63, Khoản 2]."


def test_specificity_prefers_labelled_clauses():
    lead_in = "Chương V THU HỒI ĐẤT > Điều 34. Thu hồi đất vì lợi ích quốc gia"
    ref = LegalReference(34, "1", "e")
    assert matches(lead_in, ref) and matches(ART34_K1, ref)
    assert specificity(ART34_K1, ref) > specificity(lead_in, ref)


def test_finer_citations_and_unit_descriptions():
    sources = [{"id": 1, "article": 70, "citation": "Điều 70"}]
    assert render_citations("A [1:1.a], B [1:3].", sources) == (
        "A [Điều 70, Khoản 1, Điểm a], B [Điều 70, Khoản 3]."
    )
    units = ["Khoản 1 (điểm a)", "Khoản 1 (điểm b–c)", "Khoản 3"]
    assert describe_units(units) == "Khoản 1 (điểm a, b, c) · Khoản 3"
    assert describe_units(["Khoản 2 (điểm a–d)"], point="d") == "Khoản 2 · Điểm d"
    assert article_label(ART63_K2).endswith("Điều 63. Đăng ký lần đầu và đăng ký biến động")
