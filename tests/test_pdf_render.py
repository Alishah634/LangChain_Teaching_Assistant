"""The PDF renderer supports a Markdown subset; check the subset actually works."""

from pypdf import PdfReader

from teaching_assistant.render.pdf import inline, write_pdf

SAMPLE = """\
## Quorums

A write counts once **W** replicas ack. Use `R + W > N`.

- Overlapping quorums give read-your-writes.
- They do not give linearizability.

### Numbers

| N | W | R |
|---|---|---|
| 3 | 2 | 2 |

```python
def overlaps(n, w, r):
    return r + w > n
```

> Quorums bound staleness only.

## Failure modes

See the [docs](https://example.com).
"""


def _outline_titles(node, out=None):
    out = [] if out is None else out
    for item in node:
        if isinstance(item, list):
            _outline_titles(item, out)
        else:
            out.append(str(item.title))
    return out


def test_inline_escapes_markup_but_keeps_code_spans():
    rendered = inline("a < b and `x > y` and **bold**")
    assert "&lt;" in rendered
    assert "<b>bold</b>" in rendered
    assert 'face="Courier"' in rendered
    # The angle bracket inside the code span must be escaped, not left as markup.
    assert "x &gt; y" in rendered


def test_write_pdf_produces_a_labelled_bookmarked_document(tmp_path):
    path = write_pdf(
        tmp_path / "m.pdf",
        title="Replication",
        markdown_text=SAMPLE,
        label="Module 3",
        subtitle="Some Book",
        meta=[("Covers", "Ch. 5"), ("Time", "90 min")],
        footer="Module 3",
    )
    reader = PdfReader(str(path))
    assert len(reader.pages) >= 2

    cover = reader.pages[0].extract_text()
    assert "MODULE 3" in cover
    assert "Replication" in cover
    assert "Ch. 5" in cover

    body = "".join(page.extract_text() for page in reader.pages[1:])
    assert "read-your-writes" in body
    assert "def overlaps" in body

    assert _outline_titles(reader.outline) == ["Quorums", "Numbers", "Failure modes"]


def test_outline_levels_are_rebased_so_an_h2_document_still_nests(tmp_path):
    path = write_pdf(
        tmp_path / "n.pdf",
        title="T",
        markdown_text="## A\n\nx\n\n### A1\n\nx\n\n## B\n\nx",
        label="Module 1",
        meta=[("k", "v")],
    )
    outline = PdfReader(str(path)).outline
    # Two top-level entries, with A1 nested under A.
    assert len([o for o in outline if not isinstance(o, list)]) == 2
