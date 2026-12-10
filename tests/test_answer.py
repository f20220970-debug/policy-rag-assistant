from rag.answer import REFUSAL, parse


def test_valid_citation_kept():
    a = parse('{"answer": "36 months [P01-2.1]", "citations": ["P01-2.1"]}', {"P01-2.1"})
    assert not a.refused and a.citations == ["P01-2.1"]


def test_citation_to_unseen_clause_becomes_refusal():
    a = parse('{"answer": "36 months", "citations": ["P99-2.1"]}', {"P01-2.1"})
    assert a.refused and a.text == REFUSAL


def test_explicit_refusal():
    a = parse('{"answer": "NOT_IN_DOCUMENTS", "citations": []}', {"P01-2.1"})
    assert a.refused


def test_non_json_reply_is_handled():
    a = parse("NOT_IN_DOCUMENTS", set())
    assert a.refused
