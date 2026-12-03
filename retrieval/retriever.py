from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import requests


@dataclass
class Document:
    id: str
    text: str
    title: str = ""
    url: str = ""


class WikipediaRetriever:
    """Retrieve ranked English Wikipedia introductions through the official API."""

    api_url = "https://en.wikipedia.org/w/api.php"

    def __init__(self, timeout: float = 30.0):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": "ArbGraph-research-artifact/1.0"}
        )

    def _request(self, params: Dict[str, Any]) -> Dict[str, Any]:
        response = self.session.get(
            self.api_url,
            params=params,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def retrieve(self, query: str, max_docs: int = 5) -> List[Document]:
        if max_docs < 1:
            return []

        search = self._request(
            {
                "action": "query",
                "format": "json",
                "formatversion": 2,
                "list": "search",
                "srsearch": query,
                "srlimit": max_docs,
            }
        ).get("query", {}).get("search", [])

        return [
            self._fetch_intro(item)
            for item in search[:max_docs]
        ]

    def _fetch_intro(self, search_item: Dict[str, Any]) -> Document:
        page_id = int(search_item["pageid"])

        data = self._request(
            {
                "action": "query",
                "format": "json",
                "formatversion": 2,
                "pageids": page_id,
                "prop": "extracts|info",
                "explaintext": True,
                "exintro": True,
                "exsectionformat": "plain",
                "inprop": "url",
                "redirects": True,
            }
        )

        pages = data.get("query", {}).get("pages", [])
        page = pages[0] if pages else {}

        title = str(
            page.get("title")
            or search_item.get("title")
            or ""
        )

        return Document(
            id=f"wiki_{page.get('pageid', page_id)}",
            title=title,
            text=str(page.get("extract") or ""),
            url=str(
                page.get("fullurl")
                or f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
            ),
        )