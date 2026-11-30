import zipfile

import extract_attachments as ex

BODY = ('<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        "<w:p><w:r><w:t>Opening</w:t></w:r></w:p>"
        "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>cell text</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
        "</w:body></w:document>")


def test_docx_text_includes_table_cells_in_document_order(tmp_path):
    """A Word file's text includes its table cells, in document order."""
    path = tmp_path / "a.docx"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", BODY)
    assert ex.squash(ex.docx_text(path)) == "Opening cell text"


def test_word_file_is_preferred_over_pdf_then_images():
    """For one attachment a Word file is read before a PDF, and a PDF before an image."""
    paths = ["x_attachment_1.jpg", "x_attachment_1.pdf", "x_attachment_1.docx"]
    assert ex.pick(paths) == ["x_attachment_1.docx", "x_attachment_1.pdf", "x_attachment_1.jpg"]
