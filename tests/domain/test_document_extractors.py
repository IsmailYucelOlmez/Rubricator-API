"""Extractor tests on real documents, so parser upgrades are exercised and not mocked away."""

import zlib
from io import BytesIO
from pathlib import Path

import pytest
from ebooklib import epub
from pypdf import PdfReader, PdfWriter

from app.core.config import settings
from app.domain.document_extractors.epub_extractor import EpubExtractor
from app.domain.document_extractors.pdf_extractor import PdfExtractionError, PdfExtractor

TURKISH_TEXT = "Çalıkuşu İstanbul'da ağır ağır yürüdü"


def _stream(body: bytes, extra: bytes = b"") -> bytes:
    return b"<< /Length %d %s >>\nstream\n%s\nendstream" % (len(body), extra, body)


def _build_pdf(pages: list[str], *, compress: bool = False) -> bytes:
    """Hand-written PDF, so the fixture does not depend on the library under test.

    Text goes through a ToUnicode map, which is how real Turkish PDFs carry ğ, ş and ı.
    """
    alphabet = sorted(set("".join(pages)) | {" "})
    codes = {char: index for index, char in enumerate(alphabet, start=1)}
    mappings = "\n".join(f"<{code:04X}> <{ord(char):04X}>" for char, code in codes.items())
    cmap = (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
        f"{len(codes)} beginbfchar\n{mappings}\nendbfchar\n"
        "endcmap\nend\nend"
    ).encode()

    page_ids = [6 + 2 * index for index in range(len(pages))]
    kids = b" ".join(b"%d 0 R" % page_id for page_id in page_ids)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(pages)),
        b"<< /Type /Font /Subtype /Type0 /BaseFont /Test /Encoding /Identity-H "
        b"/DescendantFonts [4 0 R] /ToUnicode 5 0 R >>",
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Test /DW 500 >>",
        _stream(cmap),
    ]
    for page_id, text in zip(page_ids, pages):
        glyphs = "".join(f"{codes[char]:04X}" for char in text).encode()
        content = b"BT /F1 12 Tf 72 720 Td <%s> Tj ET" % glyphs if text else b""
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % (page_id + 1)
        )
        objects.append(
            _stream(zlib.compress(content), b"/Filter /FlateDecode") if compress else _stream(content)
        )

    document = b"%PDF-1.7\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(document))
        document += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref_offset = len(document)
    document += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    document += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    document += b"trailer\n<< /Size %d /Root 1 0 R >>\n" % (len(objects) + 1)
    document += b"startxref\n%d\n%%%%EOF\n" % xref_offset
    return document


def _encrypt_with_empty_user_password(data: bytes, algorithm: str) -> bytes:
    writer = PdfWriter(clone_from=PdfReader(BytesIO(data)))
    writer.encrypt(user_password="", owner_password="test-owner", algorithm=algorithm)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.mark.parametrize("compress", [False, True])
def test_pdf_extracts_turkish_text_with_page_numbers(compress: bool):
    data = _build_pdf([TURKISH_TEXT, "ikinci sayfa"], compress=compress)

    result = PdfExtractor().extract(data)

    assert [segment.content for segment in result.segments] == [TURKISH_TEXT, "ikinci sayfa"]
    assert [segment.metadata["page"] for segment in result.segments] == [1, 2]
    assert result.page_count == 2
    assert result.word_count == 7
    assert not result.truncated


def test_pdf_skips_blank_pages_but_keeps_original_page_numbers():
    result = PdfExtractor().extract(_build_pdf(["", "metin"]))

    assert [segment.metadata["page"] for segment in result.segments] == [2]


@pytest.mark.parametrize("algorithm", ["RC4-128", "AES-128", "AES-256"])
def test_pdf_opens_encrypted_file_with_empty_password(algorithm: str):
    data = _encrypt_with_empty_user_password(_build_pdf([TURKISH_TEXT]), algorithm)

    result = PdfExtractor().extract(data)

    assert result.segments[0].content == TURKISH_TEXT


def test_pdf_truncates_at_page_limit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "document_max_pages", 2)

    result = PdfExtractor().extract(_build_pdf(["bir", "iki", "son"]))

    assert [segment.content for segment in result.segments] == ["bir", "iki"]
    assert result.page_count == 3
    assert result.truncated


def test_pdf_truncates_at_character_limit(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "document_max_chars", 5)

    result = PdfExtractor().extract(_build_pdf(["abcdefgh"]))

    assert result.segments[0].content == "abcde"
    assert result.truncated


@pytest.mark.parametrize("data", [b"", b"not a pdf"])
def test_pdf_rejects_unreadable_bytes(data: bytes):
    with pytest.raises(PdfExtractionError, match="Could not read PDF file"):
        PdfExtractor().extract(data)


def test_pdf_rejects_document_without_text():
    with pytest.raises(PdfExtractionError, match="Could not extract text"):
        PdfExtractor().extract(_build_pdf([""]))


def test_epub_extracts_turkish_text_and_drops_scripts(tmp_path: Path):
    book = epub.EpubBook()
    book.set_identifier("extractor-test")
    book.set_title("Test")
    book.set_language("tr")
    chapter = epub.EpubHtml(title="Bölüm 1", file_name="chapter_01.xhtml", lang="tr")
    # Long enough that the extractor does not treat the chapter as front matter.
    paragraph = " ".join([TURKISH_TEXT] * 20)
    chapter.content = f"<html><body><p>{paragraph}</p><script>hiddenPayload()</script></body></html>"
    book.add_item(chapter)
    book.toc = [chapter]
    book.spine = [chapter]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    path = tmp_path / "book.epub"
    epub.write_epub(str(path), book)

    result = EpubExtractor().extract(path.read_bytes())

    text = " ".join(segment.content for segment in result.segments)
    assert paragraph in text
    assert "hiddenPayload" not in text
