from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from html import unescape
from typing import Iterable
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS

from app.config import Settings
from app.schemas import ResearchOptions, ResearchResponse, ResearchResult


class ResearchService:
    """Multi-source web research used to ground local Ollama conversations."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.headers = {
            "User-Agent": "AI-Studio-Suite-Pro/4.0 (+local research assistant)",
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
        }

    async def search(self, query: str, options: ResearchOptions) -> ResearchResponse:
        if not self.settings.research_enabled or not options.enabled:
            return ResearchResponse(query=query, results=[], providers_used=[], errors=[])

        providers = list(dict.fromkeys(options.providers))
        max_results = min(options.max_results, self.settings.research_max_results)
        tasks: list[tuple[str, asyncio.Task[list[ResearchResult]]]] = []

        for provider in providers:
            if provider == "web":
                tasks.append((provider, asyncio.create_task(self._search_web(query, max_results))))
            elif provider == "google":
                tasks.append((provider, asyncio.create_task(self._search_google(query, max_results))))
            elif provider == "github":
                tasks.append((provider, asyncio.create_task(self._search_github(query, max_results))))
            elif provider == "stackoverflow":
                tasks.append((provider, asyncio.create_task(self._search_stackoverflow(query, max_results))))
            elif provider == "blogs":
                tasks.append((provider, asyncio.create_task(self._search_blogs(query, max_results))))

        provider_buckets: list[tuple[str, list[ResearchResult]]] = []
        used: list[str] = []
        errors: list[str] = []

        for provider, task in tasks:
            try:
                provider_results = self._dedupe(await task)
                if provider_results:
                    used.append(provider)
                    provider_buckets.append((provider, provider_results))
            except Exception as error:
                errors.append(f"{provider}: {error}")

        # Round-robin results so one broad web provider cannot crowd out
        # GitHub / Stack Overflow / blogs. This gives the synthesis model a
        # deliberately mixed evidence set when multiple sources are enabled.
        results: list[ResearchResult] = []
        seen_urls: set[str] = set()
        index = 0
        while len(results) < max_results:
            added = False
            for _, bucket in provider_buckets:
                if index >= len(bucket):
                    continue
                item = bucket[index]
                key = item.url.rstrip("/").lower()
                if key and key not in seen_urls:
                    seen_urls.add(key)
                    results.append(item)
                    added = True
                    if len(results) >= max_results:
                        break
            if not added and all(index >= len(bucket) - 1 for _, bucket in provider_buckets):
                break
            index += 1

        if options.fetch_pages and self.settings.research_fetch_pages and results:
            await self._hydrate_pages(results)

        return ResearchResponse(
            query=query,
            results=results,
            providers_used=used,
            errors=errors,
        )

    async def _search_web(self, query: str, limit: int) -> list[ResearchResult]:
        def run() -> list[ResearchResult]:
            items = DDGS(timeout=int(self.settings.research_timeout_seconds)).text(
                query,
                max_results=max(3, limit),
            )
            return [
                ResearchResult(
                    source="web",
                    title=str(item.get("title") or "Untitled result"),
                    url=str(item.get("href") or item.get("url") or ""),
                    snippet=str(item.get("body") or item.get("snippet") or ""),
                )
                for item in items
                if item.get("href") or item.get("url")
            ]

        return await asyncio.to_thread(run)

    async def _search_blogs(self, query: str, limit: int) -> list[ResearchResult]:
        # The query intentionally biases toward explanatory articles/blogs while
        # still letting the metasearch engine choose relevant publishers.
        return [
            item.model_copy(update={"source": "blogs"})
            for item in await self._search_web(f'{query} (blog OR article OR tutorial)', limit)
        ]

    async def _search_google(self, query: str, limit: int) -> list[ResearchResult]:
        if not self.settings.google_search_available:
            raise RuntimeError(
                "Google Programmable Search is not configured. Set GOOGLE_SEARCH_API_KEY and GOOGLE_SEARCH_CX, "
                "or use the Web provider."
            )

        params = {
            "key": self.settings.google_search_api_key,
            "cx": self.settings.google_search_cx,
            "q": query,
            "num": min(limit, 10),
        }
        async with httpx.AsyncClient(timeout=self.settings.research_timeout_seconds) as client:
            response = await client.get("https://customsearch.googleapis.com/customsearch/v1", params=params)
            response.raise_for_status()
            payload = response.json()

        return [
            ResearchResult(
                source="google",
                title=item.get("title", "Untitled result"),
                url=item.get("link", ""),
                snippet=item.get("snippet", ""),
            )
            for item in payload.get("items", [])
            if item.get("link")
        ]

    async def _search_github(self, query: str, limit: int) -> list[ResearchResult]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "AI-Studio-Suite-Pro",
        }
        if self.settings.github_token:
            headers["Authorization"] = f"Bearer {self.settings.github_token}"

        per_type = max(2, min(5, (limit + 1) // 2))
        async with httpx.AsyncClient(timeout=self.settings.research_timeout_seconds, headers=headers) as client:
            repo_response, issue_response = await asyncio.gather(
                client.get("https://api.github.com/search/repositories", params={"q": query, "sort": "stars", "order": "desc", "per_page": per_type}),
                client.get("https://api.github.com/search/issues", params={"q": query, "sort": "reactions", "order": "desc", "per_page": per_type}),
            )
            repo_response.raise_for_status()
            issue_response.raise_for_status()
            repositories = repo_response.json().get("items", [])
            issues = issue_response.json().get("items", [])

        results: list[ResearchResult] = []
        for item in repositories:
            results.append(
                ResearchResult(
                    source="github",
                    title=f"Repository: {item.get('full_name', item.get('name', ''))}",
                    url=item.get("html_url", ""),
                    snippet=item.get("description") or "GitHub repository",
                    metadata={
                        "kind": "repository",
                        "stars": item.get("stargazers_count", 0),
                        "language": item.get("language"),
                    },
                )
            )
        for item in issues:
            results.append(
                ResearchResult(
                    source="github",
                    title=f"GitHub issue/PR: {item.get('title', '')}",
                    url=item.get("html_url", ""),
                    snippet=self._strip_html(item.get("body") or "")[:1200],
                    metadata={
                        "kind": "issue",
                        "state": item.get("state"),
                        "comments": item.get("comments", 0),
                    },
                )
            )
        return results[:limit]

    async def _search_stackoverflow(self, query: str, limit: int) -> list[ResearchResult]:
        params: dict[str, str | int] = {
            "site": "stackoverflow",
            "q": query,
            "sort": "relevance",
            "order": "desc",
            "pagesize": min(limit, 20),
            "filter": "withbody",
        }
        if self.settings.stackexchange_key:
            params["key"] = self.settings.stackexchange_key

        async with httpx.AsyncClient(timeout=self.settings.research_timeout_seconds) as client:
            response = await client.get("https://api.stackexchange.com/2.3/search/advanced", params=params)
            response.raise_for_status()
            payload = response.json()

        return [
            ResearchResult(
                source="stackoverflow",
                title=unescape(item.get("title", "Stack Overflow question")),
                url=item.get("link", ""),
                snippet=self._strip_html(item.get("body") or "")[:1400],
                score=float(item.get("score", 0)),
                metadata={
                    "answers": item.get("answer_count", 0),
                    "accepted": bool(item.get("accepted_answer_id")),
                    "tags": ", ".join(item.get("tags", [])[:8]),
                },
            )
            for item in payload.get("items", [])
            if item.get("link")
        ]

    async def _hydrate_pages(self, results: list[ResearchResult]) -> None:
        semaphore = asyncio.Semaphore(5)

        async def hydrate(result: ResearchResult) -> None:
            if result.source in {"stackoverflow", "github"} and len(result.snippet) > 500:
                return
            async with semaphore:
                text = await self._fetch_page_text(result.url)
                if text:
                    result.content = text[: self.settings.research_max_page_chars]

        await asyncio.gather(*(hydrate(item) for item in results), return_exceptions=True)

    async def _fetch_page_text(self, url: str) -> str:
        if not self._safe_public_url(url):
            return ""
        try:
            async with httpx.AsyncClient(
                timeout=self.settings.research_timeout_seconds,
                follow_redirects=True,
                headers=self.headers,
            ) as client:
                response = await client.get(url)
                response.raise_for_status()
                content_type = response.headers.get("content-type", "")
                if not any(kind in content_type for kind in ("text/html", "text/plain", "application/xhtml+xml")):
                    return ""
                if len(response.content) > 2_000_000:
                    return ""
                if not self._safe_public_url(str(response.url)):
                    return ""
                soup = BeautifulSoup(response.text, "html.parser")
                for node in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
                    node.decompose()
                text = " ".join(soup.stripped_strings)
                return re.sub(r"\s+", " ", text).strip()
        except Exception:
            return ""

    @staticmethod
    def _strip_html(value: str) -> str:
        if not value:
            return ""
        soup = BeautifulSoup(value, "html.parser")
        return re.sub(r"\s+", " ", " ".join(soup.stripped_strings)).strip()

    @staticmethod
    def _dedupe(results: Iterable[ResearchResult]) -> list[ResearchResult]:
        seen: set[str] = set()
        output: list[ResearchResult] = []
        for item in results:
            key = item.url.rstrip("/").lower()
            if not key or key in seen:
                continue
            seen.add(key)
            output.append(item)
        return output

    @staticmethod
    def _safe_public_url(url: str) -> bool:
        try:
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                return False
            hostname = parsed.hostname.lower()
            if hostname in {"localhost", "127.0.0.1", "::1"} or hostname.endswith(".local"):
                return False
            try:
                address = ipaddress.ip_address(hostname)
                return not (address.is_private or address.is_loopback or address.is_link_local)
            except ValueError:
                # Resolve only to reject obvious private-address DNS targets.
                try:
                    for info in socket.getaddrinfo(hostname, None):
                        candidate = ipaddress.ip_address(info[4][0])
                        if candidate.is_private or candidate.is_loopback or candidate.is_link_local:
                            return False
                except OSError:
                    return False
            return True
        except Exception:
            return False

    @staticmethod
    def format_context(response: ResearchResponse) -> str:
        if not response.results:
            return ""

        blocks = []
        for index, item in enumerate(response.results, start=1):
            body = item.content or item.snippet
            body = body[:6000]
            blocks.append(
                f"[{index}] {item.title}\n"
                f"Source: {item.source}\n"
                f"URL: {item.url}\n"
                f"Content: {body}"
            )

        return (
            "WEB RESEARCH CONTEXT\n"
            "Use the sources below when they are relevant. Do not invent facts that are not supported. "
            "When you use a source, cite it inline as [1], [2], etc. If sources disagree, say so.\n\n"
            + "\n\n".join(blocks)
        )
