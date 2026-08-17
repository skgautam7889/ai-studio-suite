# Research Grounding

When research is enabled, the backend searches selected providers before calling Ollama.

Supported providers:

- Web (DDGS)
- GitHub API
- Stack Exchange API / Stack Overflow
- Blog/tutorial-biased web search
- Optional Google Programmable Search

Results are deduplicated and mixed round-robin so broad web results do not crowd out GitHub or Stack Overflow. When configured to fetch pages, public HTTP/HTTPS pages are read with SSRF protections and content-size limits.

The resulting context is passed to Ollama with instructions to cite `[1]`, `[2]`, etc. The UI displays clickable source cards.
