"""Convert documents (PDF, Markdown) to Markdown format."""
from pathlib import Path

import markitdown


class PDFConverter:
    """Convert PDF to Markdown using markitdown."""

    def convert(self, filepath: str) -> str:
        """Convert PDF to Markdown and store conversion for inspection."""
        converter = markitdown.MarkItDown()
        markdown_text = converter.convert(filepath).text_content

        # Store converted Markdown for inspection
        output_dir = Path("./docs/converted")
        output_dir.mkdir(parents=True, exist_ok=True)

        input_path = Path(filepath)
        output_path = output_dir / f"{input_path.stem}.md"
        output_path.write_text(markdown_text)

        return markdown_text


class MDConverter:
    """Read Markdown files directly."""

    def convert(self, filepath: str) -> str:
        """Read Markdown file and return content."""
        return Path(filepath).read_text()
