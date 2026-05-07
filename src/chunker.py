"""Heading-aware Markdown chunker."""
import re


class HeadingAwareChunker:
    """Chunk Markdown while preserving heading hierarchy and context."""

    def chunk(self, markdown_text: str, max_chunk_size: int = 2048) -> list[str]:
        """Chunk Markdown by headings, preserving hierarchy context."""
        lines = markdown_text.split("\n")
        chunks = []
        current_chunk_lines = []
        current_heading_context = ""
        heading_stack = []  # Stack of (level, heading_text)

        for line in lines:
            heading_match = re.match(r"^(#+)\s+(.+)$", line)

            if heading_match:
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2)

                # Pop headings from stack that are >= current level
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()

                # Add current heading to stack
                heading_stack.append((level, heading_text))

                # Rebuild heading context
                current_heading_context = "\n".join(
                    ["#" * (lvl) + " " + text for lvl, text in heading_stack]
                )

                # If chunk would be too large, save it first
                test_chunk = "\n".join(
                    [current_heading_context]
                    + current_chunk_lines
                    + [line]
                )
                if len(test_chunk) > max_chunk_size and current_chunk_lines:
                    chunks.append("\n".join([current_heading_context] + current_chunk_lines))
                    current_chunk_lines = [line]
                else:
                    current_chunk_lines.append(line)
            else:
                current_chunk_lines.append(line)

                # Check if chunk is getting too large
                test_chunk = "\n".join(
                    [current_heading_context] + current_chunk_lines
                    if current_heading_context
                    else current_chunk_lines
                )
                if len(test_chunk) > max_chunk_size and len(current_chunk_lines) > 1:
                    # Save chunk without last line
                    chunks.append(
                        "\n".join(
                            [current_heading_context] + current_chunk_lines[:-1]
                            if current_heading_context
                            else current_chunk_lines[:-1]
                        )
                    )
                    current_chunk_lines = [current_chunk_lines[-1]]

        # Add final chunk
        if current_chunk_lines:
            final_chunk = (
                "\n".join([current_heading_context] + current_chunk_lines)
                if current_heading_context
                else "\n".join(current_chunk_lines)
            )
            chunks.append(final_chunk)

        # Filter empty chunks
        return [c.strip() for c in chunks if c.strip()]
