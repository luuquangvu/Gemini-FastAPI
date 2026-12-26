"""Map Gemini citation markers to OpenAI URL annotations in visible text."""

import re
from collections.abc import Iterable

from gemini_webapi.types import Citation
from pydantic import AnyHttpUrl, ValidationError

_MARKER = re.compile(r"\[cite:\s*([0-9]+(?:\s*,\s*[0-9]+)*)\s*\]")
type Annotation = dict[str, str | int | dict[str, str | int]]


def _is_citation_url(url: str) -> bool:
    """Accept absolute HTTP(S) URLs that can be published as web references."""
    if not re.match(r"https?://[^/\\\s]", url, re.IGNORECASE):
        return False
    if any(char.isspace() or not char.isprintable() for char in url):
        return False
    try:
        AnyHttpUrl(url)
    except ValidationError:
        return False
    return True


class CitationIndex:
    """Collect sources independently of the chunks containing their references."""

    def __init__(self, sources: Iterable[Citation] = ()) -> None:
        """Index the available sources by marker number."""
        self._sources: dict[str, tuple[str, str]] = {}
        self.update(sources)

    @property
    def has_sources(self) -> bool:
        """Whether Gemini supplied any usable web source, even without a marker."""
        return bool(self._sources)

    def update(self, sources: Iterable[Citation]) -> None:
        """Keep usable web sources, even if later chunks omit them."""
        for source in sources:
            url = source.url
            if not url or not _is_citation_url(url):
                continue
            self._sources[str(source.id)] = (url, (source.title or "").strip() or url)

    def annotations(self, text: str, *, chat: bool = False) -> list[Annotation]:
        """Resolve each source in a group to the same half-open marker span."""
        if not self._sources:
            return []
        result: list[Annotation] = []
        for match in _MARKER.finditer(text):
            for number in dict.fromkeys(n.strip() for n in match[1].split(",")):
                source = self._sources.get(number)
                if source is None:
                    continue
                url, title = source
                fields: dict[str, str | int] = {
                    "url": url,
                    "title": title,
                    "start_index": match.start(),
                    "end_index": match.end(),
                }
                if chat:
                    result.append({"type": "url_citation", "url_citation": fields})
                else:
                    result.append({"type": "url_citation", **fields})
        return result
