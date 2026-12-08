# tests/test_chunking.py - structure-aware chunking (no app needed)
from backend.chunking import chunk_document, clean_heading, is_heading

DOSAGE = "Take 5 mg once daily. " * 30          # ~660 chars
INTERACTIONS = "Do not combine with cyclosporine. " * 30


def test_headings_are_recognised_and_cleaned():
    assert is_heading("2.2 Dosage in Renal Impairment")
    assert is_heading("---- WARNINGS AND PRECAUTIONS ----")
    assert is_heading("## Side effects")
    assert not is_heading("The dose is 5 mg once daily.")
    assert not is_heading("------")
    assert not is_heading("UPJ:LPTR:R2")                  # a label code, not a title
    assert is_heading("3 DOSAGE FORMS AND STRENGTHS")
    assert clean_heading("---- WARNINGS ----") == "WARNINGS"
    assert clean_heading("2.7 Funding  6") == "2.7 Funding"   # table-of-contents page number


def test_chunks_stay_inside_their_section_and_carry_title_and_heading():
    text = f"2.1 Dosage\n{DOSAGE}\n2.2 Drug Interactions\n{INTERACTIONS}\n"
    chunks = chunk_document([text], "crestor", chunk_size=1000, chunk_overlap=100)

    assert {c["section"] for c in chunks} == {"2.1 Dosage", "2.2 Drug Interactions"}
    assert chunks[0]["text"].startswith("[crestor | 2.1 Dosage]\n")
    assert "cyclosporine" not in chunks[0]["text"]          # never mixes two sections
    assert all(c["page_start"] is None for c in chunks)    # a single text has no pages


def test_chunks_know_their_pages():
    pages = [f"1 Intro\n{DOSAGE}", f"2 Interactions\n{INTERACTIONS}", f"3 Storage\n{DOSAGE}"]
    chunks = chunk_document(pages, "label", chunk_size=1000, chunk_overlap=100)

    by_section = {c["section"]: (c["page_start"], c["page_end"]) for c in chunks}
    assert by_section == {"1 Intro": (1, 1), "2 Interactions": (2, 2), "3 Storage": (3, 3)}


def test_overlapping_chunks_start_at_a_word():
    chunks = chunk_document(["word " * 600], "doc", chunk_size=500, chunk_overlap=100)
    assert len(chunks) > 1
    assert all(c["text"].split("\n", 1)[1].startswith("word") for c in chunks)
