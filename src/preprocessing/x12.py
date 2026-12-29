"""Decode X12 elements using the interchange's ISA delimiters."""


def parse_x12_segments(content: str) -> list[list[str]]:
    content = content.removeprefix("\ufeff")
    if not content.startswith("ISA") or len(content) < 106:
        raise ValueError("A fixed-width X12 ISA header is required.")
    element_separator, segment_separator = content[3], content[105]
    if element_separator == segment_separator or len(content[:105].split(element_separator)) != 17:
        raise ValueError("The X12 ISA header has invalid delimiters.")
    return split_x12_segments(content, element_separator, segment_separator)


def split_x12_segments(content: str, element_separator: str, segment_separator: str) -> list[list[str]]:
    return [
        segment.split(element_separator)
        for raw in content.split(segment_separator)
        if (segment := raw.replace("\r", "").replace("\n", "").strip())
    ]
