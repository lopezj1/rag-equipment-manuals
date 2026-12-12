from __future__ import annotations

from companion.ingest.chunking import chunk_elements
from companion.ingest.parse import Element


def test_sections_pages_and_tables():
    elements = [
        Element("heading", "Owner's Manual", 1, 1),
        Element("text", "Read me first.", 1),
        Element("heading", "Maintenance", 2, 2),
        Element("heading", "Engine oil", 2, 3),
        Element("text", "Change every 100 hours.", 2),
        Element("text", "Capacity 3.2 quarts.", 3),  # same section, next page
        Element("table", "| Fastener | Torque |\n|---|---|\n| Lug nut | 75 ft-lb |", 3),
        Element("heading", "Storage", 4, 2),  # pops Maintenance > Engine oil
        Element("text", "Add stabilizer.", 4),
    ]
    chunks = chunk_elements(elements)
    assert [(c.page, c.section, c.kind) for c in chunks] == [
        (1, "Owner's Manual", "text"),
        (2, "Owner's Manual > Maintenance > Engine oil", "text"),
        (3, "Owner's Manual > Maintenance > Engine oil", "text"),
        (3, "Owner's Manual > Maintenance > Engine oil", "table"),
        (4, "Owner's Manual > Storage", "text"),
    ]
    assert chunks[3].text.startswith("| Fastener | Torque |")
    assert chunks[1].embedding_text.startswith("Owner's Manual > Maintenance > Engine oil\n\n")


def test_long_text_is_split_on_sentences():
    sentence = "Check the belt tension every 50 hours. "
    chunks = chunk_elements([Element("text", sentence * 40, 5)], max_chars=200)
    assert len(chunks) > 1
    assert all(len(c.text) <= 200 and c.page == 5 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)


def test_large_table_is_split_by_rows_with_header():
    header = "| Part | Torque |\n|---|---|"
    rows = "\n".join(f"| Bolt {i} | {i} ft-lb |" for i in range(60))
    chunks = chunk_elements([Element("table", f"{header}\n{rows}", 9)], max_chars=300)
    assert len(chunks) > 1
    for c in chunks:
        assert c.kind == "table" and c.page == 9
        assert c.text.startswith(header) and len(c.text) <= 300
    body = [line for c in chunks for line in c.text.splitlines()[2:]]
    assert body == rows.splitlines()


def test_chunk_hash_depends_on_page_and_text():
    a, b = chunk_elements([Element("text", "x", 1), Element("text", "x", 2)])
    assert a.hash != b.hash
