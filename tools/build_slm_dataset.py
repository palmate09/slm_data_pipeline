#!/usr/bin/env python3
"""Build a strict, prose-only SLM dataset from the curated ML corpus.

The main curation pipeline (Stages A-F) is deliberately broad: it keeps GitHub
READMEs, API pages, papers and tutorials so a later stage can decide what a
small model should actually learn.  This tool is that later stage.

It reads the Stage-E snapshot (preferred, because it still has typed blocks),
removes non-prose material, applies strict quality and language gates,
deduplicates, and writes 512-token chunks with document-level splits.

Usage:
    .venv/bin/python tools/build_slm_dataset.py \
        --profile configs/data/curated/machine_learning/slm_profile.yaml

Run with ``--limit 50`` for a quick smoke test, or ``--input`` to point at a
different JSONL file/directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import yaml

from slm_pipeline.dataset import DocumentDataset
from slm_pipeline.models import Block, Document
from slm_pipeline.stage_c.artifacts import (
    is_boilerplate_line,
    is_reference_line,
    scan_artifacts,
)
from slm_pipeline.stage_c.cleaning import text_to_cleaning_blocks
from slm_pipeline.stage_c.language import detect_language
from slm_pipeline.stage_c.normalize import normalize_heading, normalize_prose
from slm_pipeline.stage_c.references import strip_inline_citations
from slm_pipeline.stage_e.dedup import (
    ExactDuplicates,
    FuzzyDeduplicator,
    deduplicate_paragraphs,
)
from slm_pipeline.stage_f.chunking import TokenCounter, chunk_documents
from slm_pipeline.stage_f.ordering import rank_documents
from slm_pipeline.stage_f.output import (
    write_chunk_files,
    write_dataset,
    write_manifest,
)

# --------------------------------------------------------------------------- patterns

MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
WIKI_LINK_RE = re.compile(r"\[\[([^\]|]*)(?:\|([^\]]*))?\]\]")
WIKI_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HTML_TAG_RE = re.compile(
    r"</?[A-Za-z][A-Za-z0-9-]*"
    r"(?:\s+[A-Za-z-]+(?:=[^<>]*)?|\s+[\"'][^<>]*[\"'])*\s*/?>"
)
HTML_ENTITY_RE = re.compile(r"&(?:[a-zA-Z]+|#\d+);")
URL_RE = re.compile(r"(?i)(?:https?://|www\.)[^\s<>\"']+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
LINK_LINE_RE = re.compile(
    r"^\s*(?:[-*+]\s*)?(?:\[[^\]]*\]\([^)]*\)|https?://\S+|www\.\S+)\s*$"
)
BADGE_LINE_RE = re.compile(r"^\s*\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)\s*$")
MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s*")
TRAILING_HASH_RE = re.compile(r"\s+#+\s*$")
KNOWN_HTML_TAG_RE = re.compile(
    r"(?i)</?(?:div|span|br|p|a|img|table|thead|tbody|tr|td|th|code|pre|"
    r"em|strong|ul|ol|li|h[1-6]|blockquote|figure|figcaption|hr)\b[^>]*>"
)
EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")
REFERRAL_RE = re.compile(
    r"(?i)\b(?:for more information|read more|click here|follow us|"
    r"subscribe (?:to|now)|our newsletter|sign up|join (?:our|the) "
    r"(?:slack|community)|open positions|careers page|we(?:'| a)re hiring)\b"
)
GITHUB_TITLE_RE = re.compile(r"(?i)^\s*GitHub\s*[—–-]\s*")
LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+(.*)$")
ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", re.IGNORECASE)
ARXIV_TITLE_RE = re.compile(r"^\s*Title\s*:\s*(.+?)\s*$", re.IGNORECASE)
XML_PI_RE = re.compile(r"<\?.*?\?>", re.DOTALL)
XML_DECL_RE = re.compile(r"<!DOCTYPE[^>]*>", re.IGNORECASE)
BIB_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
BIB_VENUE_RE = re.compile(
    r"(?i)\b(?:proceedings|conference|workshop|journal|transactions|letters|"
    r"magazine|symposium|arxiv preprint|corr|technical report|thesis|"
    r"dissertation|press|publisher|springer|acm|ieee|aaai|icml|iclr|"
    r"neurips|nips|acl|emnlp|naacl|sigir|kdd|cvpr|iccv|eccv|jmlr|pmlr|"
    r"coling|conll|vldb|sigmod|icde|wsdm|cikm|recsys|ijcai|aistats|"
    r"interspeech|icassp|society|association|mdpi|elsevier|mit press|"
    r"asru|eurospeech|fairs|tmlr|tacl|eacl|proc|cognitive science|flairs|"
    r"cambridge university press|oxford university press)\b"
)
BIB_PAGES_RE = re.compile(
    r"(?i)(?:\bpp?\.?\s*\d+|\bpages?\s+\d+|\bvol(?:ume)?\.?\s*\d+|"
    r"\bissue\s*\d+|"
    r"\b(?!19\d{2}\s*[-–]\s*19\d{2}\b)(?!20\d{2}\s*[-–]\s*20\d{2}\b)"
    r"[1-9]\d{0,3}\s*[-–]\s*[1-9]\d{0,3}\b)"
)
BIB_QUOTED_RE = re.compile(r"[“\"][^”\"]{4,}[”\"]")
BIB_AUTHOR_RE = re.compile(
    r"^(?:[A-Z][a-z][\w'’.\-\u00B4\u02C7\u00A8\u0060\u02C6\u02DC\u00B8]*|[A-Z]\.?)"
    r"(?:[\s,]+(?:and\s+)?(?:[A-Z][a-z][\w'’.\-\u00B4\u02C7\u00A8\u0060\u02C6\u02DC\u00B8]*|[A-Z]\.?|"
    r"van|von|de|der|den|da|di|del|la|le)){1,20}"
    r"(?:\s*,?\s*et\s+al\.?)?"
    r"(?=\s*[.,:])"
)
BIB_META_START_RE = re.compile(
    r"(?i)^(?:copyright|©|all rights reserved|permission to make digital|"
    r"proceedings of|journal of|transactions on|in proceedings|"
    r"annual conference|international conference|"
    r"\d+(?:st|nd|rd|th)\s+(?:annual\s+)?(?:international\s+)?conference|"
    r"arxiv preprint|corr abs|technical report|master's thesis|ph\.?d\.? thesis|"
    r"acm reference format|ccs concepts|author keywords|keywords\s*:|editors?\s*:)"
)
BIB_FRAGMENT_RE = re.compile(
    r"(?i)^(?:_?[A-Z][^.]{0,90}_?[.,]\s*)?"
    r"(?:acm|ieee|springer|mit press|morgan kaufmann|cambridge university press|"
    r"jmlr|pmlr|aaai press|curran associates)\b"
)
BIB_METADATA_RE = re.compile(
    r"(?:^|\s)%(?:0|A|B|C|D|F|I|J|K|L|M|N|P|S|T|U|V|X)\s"
)
ACL_METADATA_RE = re.compile(r"(?m)^\s*%[0-9A-Z]\s+\S")
BIB_STOPWORD_STARTS = {
    "a", "abstract", "all", "also", "an", "and", "although", "as", "at",
    "because", "both", "but", "by", "conclusion", "each", "eq", "finally",
    "figure", "first", "for", "furthermore", "given", "hence", "however",
    "if", "in", "introduction", "it", "many", "materials", "methods", "more",
    "moreover", "most", "note", "our", "results", "section", "second",
    "since", "some", "such", "table", "the", "then", "therefore", "these",
    "third", "this", "those", "thus", "to", "we", "while", "with",
}
BIB_NARRATIVE_RE = re.compile(
    r"(?i)\b(?:refer|argue|show|propose|describe|introduce|present|found|"
    r"note|observe|suggest|report|discuss|explain|define|claim|state|"
    r"used|use|using|employ|develop|evaluate|compare|measure|achieve)\b"
)
DANGLING_MATH_RE = re.compile(
    r"(?i)\b(?:of|by|to|with|from|in|for|as|similar to|equal to|given by|"
    r"defined by|introduced by|referred to|based on|according to|such as)\.$"
)
FILENAME_TITLE_RE = re.compile(
    r"(?i)^[\w.-]+\.(?:pdf|html?|php|aspx?)$"
)
PDF_LEADING_NOISE = {"review articles", "review article", "records"}
TRAILING_META_HEADINGS = {
    "author contributions", "author contribution", "authors and affiliations",
    "affiliations", "affiliation", "additional information", "publisher's note",
    "publishers note", "competing interests", "conflict of interest",
    "conflicts of interest", "funding", "data availability", "code availability",
    "supplementary material", "supplementary materials", "supplementary information",
    # Publisher/legal tails that survive HTML-to-text extraction.
    "rights and permissions", "rights and permission", "cite this article",
    "open access", "author information", "ethics declarations",
    "ethics approval", "consent to participate", "consent for publication",
    "availability of data and materials", "about this article",
}
CITATION_RE = re.compile(
    r"\[\s*\d+(?:\s*[,;–-]\s*\d+)*\s*\]"
    r"|\[\s*(?:citation needed|clarification needed|who\?|when\?|why\?)\s*\]",
    re.IGNORECASE,
)
LATEX_RE = re.compile(r"\\[A-Za-z]+(?:\{[^{}]*\})?|\\[()[\]{}]|\$[^$]{0,200}\$")
MATH_SYMBOLS_RE = re.compile(r"[∂∇∑∫√≈≤≥≠⊗∈∉∞∑∏]")
# Only syntax that is unambiguously code. Bare words like "from", "class" or
# "return" are ordinary English and must not drop prose sentences.
CODE_TOKEN_RE = re.compile(
    r"=>|==|!=|::|\b\w+\([^)]*\)|(?<!\w)--?\w+|(?<!\w)\w+=\S+"
)
CODE_START_RE = re.compile(
    r"^(?:import|from|def|class|return|lambda|function|const|let|var|"
    r"package|public|static|void|printf)\b|^using\s+namespace\b"
)
FILENAME_RE = re.compile(
    r"\b[\w.-]+\.(?:py|js|ts|tsx|jsx|md|json|yaml|yml|csv|txt|pdf|html|ipynb|sh|toml|cfg|ini)\b",
    re.IGNORECASE,
)
EMPHASIS_PATTERNS = (
    re.compile(r"\*\*(.+?)\*\*"),
    re.compile(r"__(.+?)__"),
    re.compile(r"(?<![\w*])\*(?!\s)([^*\n]{1,160}?)(?<!\s)\*(?![\w*])"),
    re.compile(r"(?<![\w_])_(?!_)([^_\n]{1,160}?)(?<!_)_(?![\w_])"),
)
BOILERPLATE_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"cookie (?:policy|settings|preferences)",
        r"subscribe (?:to|now)",
        r"our newsletter",
        r"sign in to (?:your|the) account",
        r"log in to (?:your|the) account",
        r"create (?:an )?account",
        r"to obtain the best experience",
        r"up to date browser",
        r"compatibility mode",
        r"displaying the site without styles? and javascript",
        r"show authors",
        r"all rights reserved",
        r"privacy policy",
        r"permission to make digital or hard copies",
        r"copyright(?: is)? held",
        r"proceedings of the \d+(?:st|nd|rd|th)? international conference",
        r"fundamental technologies in modern speech recognition",
        r"istockphoto",
        r"terms of service",
        r"follow us",
        r"share this",
        r"skip to (?:main|content)",
        r"back to top",
        r"table of contents",
        r"edit this page",
        r"report (?:an )?(?:issue|error)",
        r"was this (?:page|article) helpful",
        r"© \d{4}",
        r"copyright",
        r"pip install",
        r"git clone",
        r"conda install",
        r"npm install",
        r"docker (?:run|pull|build)",
        r"make install",
        r"apt-get install",
        r"acm reference format",
        r"ccs concepts",
        r"permission to make digital",
        r"author keywords",
        r"additional key words",
        r"general terms",
    )
]
MARKETING_RE = re.compile(
    r"(?i)\b(?:sign up|get started|book a demo|request a demo|free trial|"
    r"see pricing|view pricing|pricing (?:page|plans?)|contact sales|trusted by|"
    r"enterprise-ready|state-of-the-art platform|"
    r"unlock the power|transform your|empower your|revolutionize)\b"
)
FIGURE_REF_RE = re.compile(
    r"(?i)^(?:figure|fig\.?|table|equation|eq\.?)\s*\d+\b"
    r"|\b(?:shown|see|refer to)\s+(?:in\s+)?(?:the\s+)?(?:figure|table|equation)\b"
)
LOW_VALUE_TITLE_RE = re.compile(
    r"(?i)^(?:"
    r"github|gitlab|bitbucket|documentation|docs|api|api reference|reference|"
    r"tutorials?|examples?|guides?|courses?|lectures?|schedule|syllabus|"
    r"search|search results|login|sign in|register|"
    r"page not found|404|error|access denied|forbidden|"
    r"index of|contents|table of contents|sitemap|"
    r"privacy|terms|cookies?|about(?: us)?|contact(?: us)?|"
    r"news|blog|events?|people|team|"
    r"awesome[- ]|curated list|resources|links?|"
    r"releases?|changelog|release notes|"
    r"publications?|papers|"
    r".{0,40}\b(?:home ?page|homepage|posts?|blog|archive|curriculum)\s*$|"
    r".{0,3}home\s*$"
    r")$"
)
SITE_TITLE_RE = re.compile(
    r"(?i)(?:engineering|blog|docs?|documentation|home|website|official site)$"
    r"|^[a-z0-9.-]+\.(?:com|org|io|net|ai|dev|edu)$"
)
INDEX_TITLE_RE = re.compile(
    r"(?i)\b(?:registry|catalog|index|list of|awesome|resources|links|directory|"
    r"collection of|benchmark suite|leaderboard|papers|publications|datasets)\b"
)
REFERENCE_HEADINGS = {
    "references", "see also", "external links", "further reading", "sources",
    "notes", "bibliography", "citations", "footnotes", "works cited",
    "acknowledgments", "acknowledgements", "author", "authors",
    "about the author", "about the authors", "about us", "license", "licence",
    "citation", "contributing", "contributors", "changelog", "release notes",
    "releases", "related articles", "related posts", "tags", "share",
    "comments", "table of contents", "contents", "index",
    "acm reference format", "ccs concepts", "keywords", "author keywords",
    "general terms", "categories and subject descriptors",
}
GENERIC_TITLES = {
    "github", "gitlab", "bitbucket", "documentation", "docs", "api",
    "api reference", "reference", "blog", "home", "medium", "databricks",
    "openml", "valohai", "nnef", "ai summer", "jay alammar", "google code archive",
}
# --------------------------------------------------------------------------- helpers


def load_profile(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def profile_hash(profile: dict) -> str:
    payload = json.dumps(profile, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def read_jsonl(
    path: Path,
    limit: int | None = None,
    *,
    only_kept: bool = False,
) -> list[Document]:
    docs: list[Document] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            doc = Document.from_dict(json.loads(line))
            # Stage-E snapshots contain every extracted document, including
            # ones the main pipeline already gated out.  Those records keep
            # their original text and blocks, so they must not silently re-enter
            # a downstream export.
            if only_kept and not doc.kept:
                continue
            docs.append(doc)
            if limit and len(docs) >= limit:
                break
    return docs


def discover_input(profile: dict, explicit: str | None) -> tuple[Path, str]:
    if explicit:
        path = Path(explicit)
        return path, "explicit"
    staging_file = profile.get("input", {}).get("staging_file")
    if staging_file:
        path = Path(staging_file)
        if path.exists():
            return path, "staging"
    curated_dir = Path(profile.get("input", {}).get("curated_dir", "data/curated/machine_learning"))
    shards = sorted(curated_dir.glob("documents_*.jsonl"))
    if not shards:
        raise FileNotFoundError(
            "No Stage-E snapshot or final document shards found. "
            "Run the main pipeline first or pass --input."
        )
    if len(shards) == 1:
        return shards[0], "final_documents"
    return curated_dir, "final_documents"


def read_input(
    path: Path,
    limit: int | None = None,
    *,
    only_kept: bool = False,
) -> list[Document]:
    if path.is_dir():
        docs: list[Document] = []
        for shard in sorted(path.glob("documents_*.jsonl")):
            docs.extend(read_jsonl(
                shard,
                limit=None if not limit else limit - len(docs),
                only_kept=only_kept,
            ))
            if limit and len(docs) >= limit:
                break
        return docs
    return read_jsonl(path, limit=limit, only_kept=only_kept)


def strip_markup(text: str) -> str:
    value = normalize_prose(text or "", repair_spacing=True, fix_unicode_text=True)
    value = XML_PI_RE.sub(" ", value)
    value = XML_DECL_RE.sub(" ", value)
    value = HTML_COMMENT_RE.sub(" ", value)
    value = MD_IMAGE_RE.sub(" ", value)
    value = MD_LINK_RE.sub(r"\1", value)
    value = WIKI_LINK_RE.sub(lambda m: (m.group(2) or m.group(1) or ""), value)
    value = WIKI_TEMPLATE_RE.sub(" ", value)
    value = HTML_TAG_RE.sub(" ", value)
    value = KNOWN_HTML_TAG_RE.sub(" ", value)
    for entity, char in (
        ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
        ("&quot;", '"'), ("&apos;", "'"), ("&nbsp;", " "),
    ):
        value = value.replace(entity, char)
    value = HTML_ENTITY_RE.sub(" ", value)
    value = URL_RE.sub(" ", value)
    value = EMAIL_RE.sub(" ", value)
    for pattern in EMPHASIS_PATTERNS:
        value = pattern.sub(r"\1", value)
    value = value.replace("`", "").replace("**", "").replace("__", "")
    value = CITATION_RE.sub(" ", value)
    value = value.replace("•", " ").replace("·", " ").replace("¶", " ")
    value = EMOJI_RE.sub(" ", value)
    # Markdown headings appear in a few HTML/PDF extractions as normal text.
    value = MARKDOWN_HEADING_RE.sub("", value)
    value = TRAILING_HASH_RE.sub("", value)
    value = re.sub(r"\(\s*(?:e\.g\.|i\.e\.|see|cf\.)?\s*[,;:]?\s*\)", " ", value,
                   flags=re.IGNORECASE)
    value = re.sub(r"\[\s*\]", " ", value)
    value = re.sub(r"\s+([,.;:!?])", r"\1", value)
    value = re.sub(r",{2,}", ",", value)
    value = re.sub(r"(?<!\.)\.{2,}(?!\.)", "...", value)
    value = re.sub(r"([!?])\1{1,}", r"\1", value)
    value = re.sub(r"[ \t]+", " ", value).strip()
    return value


def build_arxiv_title_index(path: Path) -> dict[str, str]:
    """Collect canonical arXiv titles from every staged record.

    The Stage-E snapshot keeps both ``/abs/`` and ``/pdf/`` records.  The
    abstract page usually carries a clean ``Title:`` line even when the PDF
    extraction starts with ``ABSTRACT`` and the title is lost.  Reading that
    metadata is safe because it is used for titles only, never to re-admit a
    rejected document.
    """
    index: dict[str, str] = {}
    files = sorted(path.glob("documents_*.jsonl")) if path.is_dir() else [path]
    for file_path in files:
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                record_url = record.get("url") or ""
                match = ARXIV_ID_RE.search(record_url)
                if not match:
                    continue
                # PDF bodies routinely contain example lines that look like
                # ``Title: ...`` (for instance, few-shot prompts in the GPT-3
                # paper).  Only abstract pages are authoritative for titles;
                # restricting the index prevents that body text from poisoning
                # the canonical title of a different document.
                if "/abs/" not in urlparse(record_url).path:
                    continue
                title = ""
                for block in record.get("blocks") or []:
                    text = strip_markup(block.get("text") or "")
                    title_match = ARXIV_TITLE_RE.match(text)
                    if title_match:
                        title = title_match.group(1).strip(" .")
                        break
                if not title:
                    title = strip_markup(record.get("title") or "")
                    title = re.sub(r"^\[[^\]]+\]\s*", "", title).strip(" .")
                    if title.lower().startswith("arxiv "):
                        title = ""
                if title:
                    index.setdefault(match.group(1), title)
    return index


def is_section_title(value: str) -> bool:
    """True when a recovered title looks like a paper section, not a title."""
    low = (value or "").lower().strip(" .:")
    if not low:
        return True
    if low in {
        "abstract", "introduction", "background", "related work", "methods",
        "method", "methodology", "results", "result", "discussion",
        "conclusion", "conclusions", "references", "bibliography", "appendix",
        "keywords", "the proposed model", "the basic idea",
    }:
        return True
    if re.match(
        r"^(?:abstract|introduction|related work|references|bibliography|"
        r"appendix|keywords|the proposed model|the basic idea|"
        r"model and architect|model and objective|systems? and methodolog|"
        r"experiments?|evaluation|results?|discussion|conclusions?)\b",
        low,
    ):
        return True
    words = (value or "").split()
    if len(words) >= 2:
        upper = sum(1 for word in words if word.isupper() and len(word) > 1)
        if upper / len(words) >= 0.75:
            return True
    return False


def looks_like_title(text: str) -> bool:
    """Conservative check for a title-like line recovered from PDF blocks."""
    value = (text or "").strip(" .")
    words = value.split()
    if not 3 <= len(words) <= 30:
        return False
    if not re.search(r"[A-Za-z]{3}", value):
        return False
    if re.search(r"[@©]|https?://|www\.", value, re.IGNORECASE):
        return False
    if re.search(
        r"(?i)\b(?:university|department|institute|email|abstract|keywords)\b",
        value,
    ):
        return False
    if value.count(",") >= 4:
        return False
    upper = sum(1 for word in words if word[:1].isupper())
    if upper / len(words) < 0.50:
        return False
    if value.endswith((".", "?", "!")) and len(words) > 25:
        return False
    return True


def title_from_leading_blocks(blocks: list[Block]) -> str:
    """Recover a PDF title from the line(s) before the abstract."""
    for block in blocks[:12]:
        if block.type not in {"heading", "paragraph"}:
            continue
        text = strip_markup(block.text or "").strip(" .")
        low = text.lower()
        if low in {"abstract", "introduction"} or low.startswith("abstract"):
            break
        if looks_like_title(text):
            return text
    return ""


def title_from_first_heading(blocks: list[Block]) -> str:
    """Use the first heading that is not a section label.

    Some PDFs lose the title but retain a running title as the first heading
    after ``Abstract`` (for example, Blei's topic-model survey).
    """
    for block in blocks[:20]:
        if block.type != "heading" or not block.text:
            continue
        candidate = strip_markup(block.text)
        candidate = re.sub(r"^[\d.\s]+(?=[A-Za-z])", "", candidate).strip(" .")
        words = candidate.split()
        if not 2 <= len(words) <= 14:
            continue
        if candidate.lower().rstrip(":") in REFERENCE_HEADINGS:
            continue
        if is_section_title(candidate):
            continue
        if not candidate[:1].isupper():
            continue
        return candidate
    return ""


def descriptive_slug_title(url: str) -> str:
    """Return a readable title from a descriptive URL slug, else ``""``."""
    value = title_from_url(url)
    words = value.split()
    if len(words) < 4:
        return ""
    alphabetic = sum(1 for word in words if re.search(r"[A-Za-z]{2,}", word))
    if alphabetic / len(words) < 0.75:
        return ""
    if re.search(r"\d{3,}", value):
        return ""
    return value


def remove_code_and_math(text: str) -> str:
    value = text
    value = LATEX_RE.sub(" ", value)
    value = re.sub(r"[\^_]\{[^{}]*\}", " ", value)
    value = re.sub(r"\b([A-Za-z])[\^_]([A-Za-z0-9])\b", r"\1\2", value)
    value = re.sub(r"\b[\w.-]+\([^)]*\)", " ", value)
    value = re.sub(r"(?<!\w)--?\w+", " ", value)
    value = re.sub(r"(?<!\w)\w+=\S+", " ", value)
    value = re.sub(r"(?i)(?<![A-Za-z])(?:https?|ftp)\s*:\s*/\s*/\s*\S*", " ", value)
    value = re.sub(r"(?i)\bwww\.\s*\S*", " ", value)
    value = re.sub(r"(?i)\b(?:doi|arxiv|isbn)\s*[:.]?\s*[\w./-]+", " ", value)
    value = FILENAME_RE.sub(" ", value)
    value = value.replace("\\", " ").replace("{", " ").replace("}", " ")
    value = value.replace("|", " ").replace("~", " ").replace("`", " ")
    value = re.sub(r"\(\s*\)|\[\s*\]", " ", value)
    value = re.sub(r",(?:\s*,)+", ",", value)
    value = re.sub(r",{2,}", ",", value)
    value = re.sub(r"\s+([,.;:!?])", r"\1", value)
    value = re.sub(r"[ \t]+", " ", value).strip()
    return value


def clean_sentence(text: str) -> str:
    value = strip_markup(text)
    value = remove_code_and_math(value)
    # PDF footnote markers glue onto the first word ("4We discuss ...").
    # Only fix them at a sentence start so names like "3Blue1Brown" survive.
    value = re.sub(r"^(\d{1,2})(?=[A-Z][a-z]+)", r"\1 ", value)
    value = re.sub(r"^(\d{1,2})(?=A\s+[a-z])", r"\1 ", value)
    # Inline citation stripping can leave a bare year or "et al." as the
    # grammatical subject ("(2012) proposed ...").  Those are broken sentences.
    if re.match(r"^(?:\(\s*(?:19|20)\d{2}\s*\)|et\s+al\.?\b|\))", value):
        return ""
    value = re.sub(r"\s+", " ", value).strip(" -:;,")
    if not value:
        return ""
    words = value.split()
    if len(words) < 6 or len(words) > 90:
        return ""
    if not re.search(r"[A-Za-z]{3}", value):
        return ""
    alpha = sum(1 for word in words if re.search(r"[A-Za-z]", word)) / len(words)
    if alpha < 0.80:
        return ""
    symbols = len(re.findall(r"[\\$^_{}|~<>]", value)) + len(MATH_SYMBOLS_RE.findall(value))
    if symbols / max(1, len(value)) > 0.02:
        return ""
    if CODE_START_RE.search(value) or CODE_TOKEN_RE.search(value) or MATH_SYMBOLS_RE.search(value):
        return ""
    if not re.search(r"[.!?](?:[\"')\]]+)?$", value):
        return ""
    if FIGURE_REF_RE.search(value):
        return ""
    if any(pattern.search(value) for pattern in BOILERPLATE_PATTERNS):
        return ""
    if MARKETING_RE.search(value) or REFERRAL_RE.search(value):
        return ""
    if re.search(r"(?i)\b(?:doi|arxiv|isbn)\s*[:.]?\s*\d", value):
        return ""
    if re.search(r"(?i)\b(?:redacted|click here|this link)\b", value):
        return ""
    # Spaced-out URLs survive some PDF extractors as "com / sota / ...".
    if re.match(r"(?i)^(?:\d{1,2}\s+)?(?:com|org|net|io|ai)\s*/", value):
        return ""
    # Anything still carrying link tag, markup or unbalanced delimiters was
    # only partially cleaned and will read as broken prose to a small model.
    if re.search(r"(?i)https?://|www\.|</?[a-z][^>]*>", value):
        return ""
    if re.search(r"[\[\]{}]", value):
        return ""
    if value.count("(") != value.count(")") or value.count('"') % 2:
        return ""
    # Removing a formula often leaves a sentence dangling on a preposition
    # ("... is given by.").  Such fragments teach the model broken syntax.
    if DANGLING_MATH_RE.search(value):
        return ""
    if value[:1].islower():
        value = value[0].upper() + value[1:]
    return value


def clean_paragraph(text: str) -> str:
    value = strip_markup(text)
    if not value:
        return ""
    # Figure montages extract as runs of labels ("input output" repeated).
    if value.lower().count("input output") >= 2:
        return ""
    # Caption blocks are figure metadata, even when later sentences read like
    # prose ("Note that our method ...").
    if re.match(r"(?i)^\s*(?:figure|fig\.?|table|equation|eq\.?)\s*\d+\b", value):
        return ""
    # Running headers can glue a page number and author list to body text.
    value = re.sub(
        r"^\d{1,3}\s+(?:(?:and\s+)?[A-Z][\w'’.-]+\s+[A-Z][\w'’.-]+\s*"
        r"(?:,\s*|\s+)?){3,}(?=[a-z])",
        "",
        value,
    )
    value = re.sub(r"\s+", " ", value).strip()
    parts = re.split(
        r"(?<=[.!?])(?:[\"')\]]+)?\s+(?=[\"'(\[]?[A-Z0-9])",
        value,
    )
    sentences = [clean_sentence(part) for part in parts if part.strip()]
    sentences = [sentence for sentence in sentences if sentence]
    deduped: list[str] = []
    seen: set[str] = set()
    for sentence in sentences:
        key = sentence.casefold()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(sentence)
    result = " ".join(deduped).strip()
    if len(result.split()) < 12:
        return ""
    return result


def clean_list(text: str) -> str:
    items: list[str] = []
    for raw in (text or "").splitlines():
        item = raw.strip()
        match = LIST_ITEM_RE.match(item)
        if match:
            item = match.group(1).strip()
        item = clean_sentence(item)
        if not item or len(item.split()) < 8:
            continue
        items.append("- " + item)
    return "\n".join(items)


def is_github_url(url: str, title: str = "", site_name: str | None = None) -> bool:
    host = urlparse(url or "").netloc.lower().replace("www.", "")
    if host == "github.com" or host.endswith(".github.com"):
        return True
    if (site_name or "").strip().lower() == "github":
        return True
    return bool(GITHUB_TITLE_RE.match(title or ""))


def title_from_url(url: str) -> str:
    path = urlparse(url).path.strip("/")
    if not path:
        return ""
    slug = path.split("/")[-1]
    slug = re.sub(r"(?i)\.html?$", "", slug)
    slug = re.sub(r"[-_](?:[0-9a-f]{8,})$", "", slug, flags=re.IGNORECASE)
    value = re.sub(r"[-_]+", " ", slug).strip()
    if not value:
        return ""
    return value[0].upper() + value[1:]


def clean_title(
    title: str,
    url: str,
    blocks: list[Block],
    arxiv_titles: dict[str, str] | None = None,
) -> str:
    value = strip_markup(title or "")
    value = re.sub(r"\s*[·|–—-]\s*GitHub\s*$", "", value, flags=re.IGNORECASE).strip()
    value = GITHUB_TITLE_RE.sub("", value).strip()
    value = re.sub(r"(?i)\.html?$", "", value).strip()
    value = re.sub(
        r"\s*(?:[\\|·–—-]\s*)?(?:Anthropic|Hugging Face|GitHub|Medium|"
        r"Towards Data Science)\s*$",
        "",
        value,
        flags=re.IGNORECASE,
    ).strip()
    value = re.sub(r"(?i)^(?:About|Etsy Engineering)\s+[^|]{1,40}\s*\|\s*", "", value).strip()
    value = re.sub(r"(?i)^Etsy Engineering\s*\|\s*", "", value).strip()

    # Prefer the canonical title from the matching arXiv abstract record.
    arxiv_match = ARXIV_ID_RE.search(url or "")
    canonical = (
        (arxiv_titles or {}).get(arxiv_match.group(1)) if arxiv_match else ""
    )
    if canonical:
        value = canonical
    else:
        # GitHub pages have noisy SEO titles (repo description + site suffix).
        # The canonical owner/repo pair is stable, short and unambiguous.
        if is_github_url(url, title):
            parts = [part for part in urlparse(url).path.split("/") if part]
            if len(parts) >= 2:
                value = f"{parts[0]}/{parts[1]}"

        # PDF filenames and bare arXiv ids are not titles.
        if re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?\.pdf", value, re.IGNORECASE):
            value = ""
        arxiv_placeholder = bool(
            "arxiv.org" in url
            and (not value or re.fullmatch(r"arXiv\s+\d{4}\.\d{4,5}", value, re.IGNORECASE))
        )
        if arxiv_placeholder:
            recovered = title_from_leading_blocks(blocks)
            if recovered:
                value = recovered

        generic = (
            value.lower() in GENERIC_TITLES
            or not value
            or bool(SITE_TITLE_RE.search(value))
            or is_section_title(value)
        )
        original_value = value
        if generic:
            recovered = (
                title_from_leading_blocks(blocks)
                or title_from_first_heading(blocks)
            )
            if recovered:
                value = recovered
            else:
                value = ""

        if (not value or is_section_title(value)) and descriptive_slug_title(url):
            value = descriptive_slug_title(url)

        # A section heading is still better provenance than a bare filename.
        if not value and original_value and not FILENAME_TITLE_RE.match(original_value):
            if (
                original_value.lower() not in GENERIC_TITLES
                and not SITE_TITLE_RE.search(original_value)
            ):
                value = original_value

    if not value:
        value = title_from_url(url)
    if not value:
        value = urlparse(url).netloc
    value = re.sub(r"(?i)\.html?$", "", value).strip()
    value = re.sub(r"^(?:\d+(?:\.\d+)*\.?|[A-Z]\.)\s+", "", value).strip()
    value = value.replace("_", " ")
    value = re.sub(r"\s+", " ", value).strip(" .:-#")
    return value[:240]


def is_metadata_heading(text: str) -> bool:
    value = text.strip().lower().rstrip(":")
    value = re.sub(r"^(?:\d+(?:\.\d+)*\.?|[a-z]\.)\s+", "", value)
    if value in REFERENCE_HEADINGS or value in TRAILING_META_HEADINGS:
        return True
    return bool(re.match(r"^(?:references|bibliography|works cited)\b", value))


def is_noise_heading(text: str) -> bool:
    """Detect pseudocode, table-cell and formula fragments misread as headings."""
    value = (text or "").strip()
    low = value.lower().strip(" .:")
    if low in {
        "end", "end for", "end if", "end while", "else", "return",
        "break", "continue", "input", "output",
    }:
        return True
    if re.match(r"^(?:algorithm|procedure|function|table|figure|fig\.?)\s*\d+\b", low):
        return True
    if re.match(r"^(?:for|while|if)\b.+\b(?:do|then)$", low):
        return True
    words = value.split()
    if not 2 <= len(words) <= 30:
        return False
    singles = sum(1 for word in words if len(re.sub(r"\W", "", word)) <= 1)
    if singles / len(words) >= 0.35:
        return True
    # All-lowercase multi-word headings are usually table cells or sentence
    # fragments ("gave away the answer"), not section labels.
    if len(words) >= 3 and all(word[:1].islower() for word in words):
        return True
    return False


def is_reference_block(text: str) -> bool:
    """Detect a reference heading embedded in a paragraph or list block."""
    first_line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    first_line = LIST_ITEM_RE.sub(r"\1", first_line)
    first_line = re.sub(r"^(?:\d+(?:\.\d+)*\.?|[a-z]\.)\s+", "", first_line.strip())
    return bool(re.match(r"(?i)^(?:references|bibliography|works cited)\b", first_line))


def is_acl_metadata(text: str) -> bool:
    """Detect ACL Anthology's metadata dumps (BibTeX or XML-flattened)."""
    value = text or ""
    if len(BIB_METADATA_RE.findall(value)) >= 3:
        return True
    return bool(
        len(re.findall(r"(?i)\bauthor\b", value)) >= 2
        and BIB_VENUE_RE.search(value)
        and BIB_YEAR_RE.search(value)
    )


def is_reference_entry(text: str) -> bool:
    """True for a single bibliography entry, not prose that cites papers.

    Reference blocks are common in PDFs even when the ``References`` heading
    was lost or was emitted after the bibliography by a two-column extractor.
    The checks therefore combine an author-like prefix with bibliographic cues
    (year, venue, pages, quoted title), and reject obvious narrative markers.
    Lists of references are handled by :func:`is_reference_list`.
    """
    raw = (text or "").strip()
    if re.match(r"^(?:#{1,6}\s|\*\*[^*]+\*\*|__[^_]+__)", raw):
        return False
    value = strip_markup(raw).strip()
    if not value:
        return False
    value = LIST_ITEM_RE.sub(r"\1", value)
    value = re.sub(r"^(?:\d+(?:\.\d+)*\.?|[a-z]\.)\s+", "", value.strip())
    words = value.split()
    if not 4 <= len(words) <= 140:
        return False

    if is_acl_metadata(value):
        return True
    if BIB_META_START_RE.match(value):
        return True
    if BIB_FRAGMENT_RE.match(value) and (
        BIB_PAGES_RE.search(value) or BIB_YEAR_RE.search(value)
    ):
        return True

    # Narrative markers are strong evidence against a reference entry.  Match
    # the English pronoun "I" case-sensitively: Unicode word boundaries can
    # otherwise hit the dotless "ı" in transliterated names like "Jiˇr´ı".
    lead = " ".join(words[:20])
    if re.search(r"(?i)\b(?:we|our|us)\b", lead) or re.search(r"\bI\b", lead):
        return False

    has_year = bool(BIB_YEAR_RE.search(value))
    has_venue = bool(BIB_VENUE_RE.search(value))
    has_pages = bool(BIB_PAGES_RE.search(value))
    has_quoted = bool(BIB_QUOTED_RE.search(value))
    author_match = BIB_AUTHOR_RE.match(value)
    author_prefix = bool(author_match)
    first_word = re.match(r"[A-Za-z]+", value)
    if first_word and first_word.group(0).lower() in BIB_STOPWORD_STARTS:
        author_prefix = False
    if author_prefix and author_match:
        rest = value[author_match.end():].lstrip(" .,:;")
        # ``Smith and Jones (2019) show ...`` is prose about a paper, while
        # ``Smith, John, and Jones, Jane. Title ...`` is a bibliography entry.
        if re.match(r"^(?:and\b|\(?(?:19|20)\d{2}\)?\s+[a-z])", rest):
            return False

    if author_prefix and has_year and (has_venue or has_pages or has_quoted):
        return True
    if (
        author_prefix
        and has_venue
        and not BIB_NARRATIVE_RE.search(lead)
        and not re.search(r"(?i)\b(?:the|this|these|we|our)\b", lead)
    ):
        # Some bibliographies omit the year but keep the venue.
        return True
    if author_prefix and re.search(r",\s*(?:19|20)\d{2}\s*\.?\s*$", value):
        return True
    if has_quoted and has_year and (has_venue or has_pages):
        # Prose can quote a title; require a leading author or year marker.
        if re.match(r"^(?:[A-Z][^.]{0,120}[.,]\s*)?\(?(?:19|20)\d{2}\)?", value):
            return True
    if (
        has_venue
        and has_year
        and has_pages
        and not BIB_NARRATIVE_RE.search(lead)
        and not re.search(
            r"(?i)\b(?:the|this|these|we|our|data|paper|study|work|system|method)\b",
            lead,
        )
    ):
        return True
    if re.search(r"(?<!:)//\s*[A-Z]", value) and has_year:
        return True
    if re.search(
        r"\bIn\s+(?:Proceedings|Advances\s+in|International\s+Conference|"
        r"Annual\s+Conference|The\s+\d+(?:st|nd|rd|th)?\s+"
        r"(?:Annual|International|ACM|IEEE))",
        value,
    ) and has_year:
        return True
    return False


def is_reference_list(text: str) -> bool:
    """True when most non-empty lines in a list block are bibliography entries."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return False
    hits = sum(1 for line in lines if is_reference_entry(line))
    if len(lines) == 1:
        return hits == 1
    return hits >= 2 and hits / len(lines) >= 0.60


def is_reference_paragraph(text: str) -> bool:
    """True for a paragraph that is one or more bibliography entries."""
    value = (text or "").strip()
    if not value:
        return False
    if is_reference_entry(value):
        return True
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    hits = sum(1 for line in lines if is_reference_entry(line))
    return hits >= 2 and hits / len(lines) >= 0.60


def looks_like_author_list(text: str) -> bool:
    value = (text or "").strip()
    words = value.split()
    if len(words) < 8:
        return False
    if value.count(",") >= 4:
        return True
    digits = sum(1 for char in value if char.isdigit())
    return digits >= 3 and len(words) >= 12


def is_pdf_source(doc: Document) -> bool:
    extractor = str((doc.extraction or {}).get("extractor") or "").lower()
    path = urlparse(doc.url or "").path.lower()
    return extractor == "pdf" or path.endswith(".pdf")


def looks_like_person_name(text: str) -> bool:
    """True for a short sequence like ``Ruby C. Weng`` or ``Oded Maimon``."""
    value = strip_markup(text or "").strip(" .")
    words = value.split()
    if not 2 <= len(words) <= 5:
        return False
    if re.search(r"[@©]|\d|:", value):
        return False
    if value.lower() in REFERENCE_HEADINGS:
        return False
    particles = {"van", "von", "de", "der", "den", "da", "di", "del", "la", "le"}
    for word in words:
        if word.lower() in particles:
            continue
        # PDF extraction often leaves a spacing accent (``Hern´andez``)
        # instead of a precomposed character (``Hernández``).
        check = word.replace("´", "").replace("¨", "").replace("`", "")
        if re.fullmatch(r"[A-Z]\.?", check):
            continue
        if re.fullmatch(r"[A-Z][a-z][\w'’.-]*", check):
            continue
        return False
    return True


def title_key(value: str) -> str:
    value = strip_markup(value or "").casefold()
    value = re.sub(r"^\[[^\]]+\]\s*", "", value)
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def looks_like_author_front_matter(text: str) -> bool:
    """Detect a leading PDF author/affiliation block.

    PDF extraction often puts the title, author list and affiliations into a
    single paragraph, or drops the title and leaves the author list at the top
    of the body.  Those lines are metadata, not training prose.
    """
    value = strip_markup(text or "").strip()
    words = value.split()
    if not 1 <= len(words) <= 60:
        return False
    if re.search(r"(?i)\b(?:abstract|introduction|keywords|summary)\b", value):
        return False
    if re.match(r"(?i)^(?:editors?|guest editors?)\s*:", value):
        return True
    if re.search(
        r"(?i)\b(?:university|department|institute|school of|college|"
        r"laborator(?:y|ies)|inc\.|ltd\.|@)\b",
        value,
    ):
        return True
    if re.search(
        r"(?i)\b(?:data science|engineering|product|research|machine learning)\s+"
        r"(?:lead|manager|director|scientist|engineer|advocate)\b"
        r"|\bat\s+[A-Z][\w.-]+",
        value,
    ):
        return True
    if len(words) >= 5:
        capitalized = sum(1 for word in words if word[:1].isupper())
        lowercase = sum(1 for word in words if word[:1].islower())
        if capitalized / len(words) >= 0.75 and lowercase <= 1:
            return True
    return False


def looks_like_author_heading(text: str, title_hint: str = "") -> bool:
    """Be conservative for headings, which may be the only copy of a title."""
    value = strip_markup(text or "").strip()
    if title_hint and title_key(value) == title_key(title_hint):
        return False
    if looks_like_author_front_matter(value):
        return True
    if ":" in value:
        return False
    low = value.lower()
    if re.search(r"\b(?:a|an|the|of|for|with|to|in|on|and|or)\b", low):
        return False
    if looks_like_person_name(value):
        return True
    return False


def is_affiliation_block(text: str) -> bool:
    """Detect a pure affiliation/correspondence block anywhere in a document.

    PDFs often place affiliations in a footnote after the abstract.  A block is
    treated as metadata only when it names several institutions and does not
    read like a sentence about the research.
    """
    value = strip_markup(text or "").strip()
    words = value.split()
    if not 3 <= len(words) <= 100:
        return False
    if re.search(
        r"(?i)\b(?:we|our|this|these|paper|study|model|method|results|"
        r"approach|participated|inspired|imagine|developed by|collaboration)\b",
        value,
    ):
        return False
    if re.match(
        r"(?i)^[*∗†\d\s]*(?:equal contribution|address for correspondence|"
        r"corresponding author|now at)\b",
        value,
    ):
        return True
    markers = re.findall(
        r"(?i)\b(?:universit(?:y|ies)|institute|department|"
        r"laborator(?:y|ies)|school of|college|inc\.?|ltd\.?)\b",
        value,
    )
    return len(markers) >= 2


def purify_document(
    doc: Document,
    *,
    title_hint: str = "",
) -> tuple[list[Block], dict]:
    raw_blocks = doc.blocks or text_to_cleaning_blocks(doc.text or "")
    kept: list[Block] = []
    in_metadata_section = False
    paragraph_words = list_words = heading_words = code_words = 0

    for block in raw_blocks:
        block_type = block.type
        text = block.text or ""
        if block_type in {"navigation", "footnote", "caption", "formula", "table"}:
            continue
        if block_type == "code":
            code_words += len(text.split())
            continue
        if block_type == "heading":
            heading = strip_markup(normalize_heading(
                text, repair_spacing=True, fix_unicode_text=True
            ))
            heading = strip_inline_citations(heading)
            heading = remove_code_and_math(heading)
            heading = MARKDOWN_HEADING_RE.sub("", heading)
            heading = TRAILING_HASH_RE.sub("", heading)
            heading = re.sub(r"\s+", " ", heading).strip(" .:-#")
            if heading.lower() in {"more", "menu", "search", "share", "home"}:
                continue
            if not heading or not re.search(r"[A-Za-z]", heading):
                # Bare page numbers and section numerals carry no prose.
                continue
            if is_noise_heading(heading):
                continue
            if not heading or is_metadata_heading(heading):
                in_metadata_section = True
                continue
            in_metadata_section = False
            if len(heading.split()) <= 14:
                heading_words += len(heading.split())
                kept.append(Block(type="heading", text=heading, level=block.level or 2))
            continue
        if in_metadata_section:
            continue
        if block_type == "list":
            if is_reference_block(text):
                in_metadata_section = True
                continue
            if is_reference_list(text):
                continue
            value = clean_list(text)
            if value:
                list_words += len(value.split())
                kept.append(Block(type="list", text=value))
        else:
            if is_reference_block(text):
                in_metadata_section = True
                continue
            if is_reference_paragraph(text) or is_acl_metadata(text):
                continue
            if is_affiliation_block(text):
                continue
            value = clean_paragraph(text)
            if value:
                # Page numbers and footnote markers occasionally survive as
                # their own paragraph; they carry no prose.
                if not re.search(r"[A-Za-z]", value):
                    continue
                paragraph_words += len(value.split())
                kept.append(Block(type="paragraph", text=value))

    # Remove duplicate blocks, then trailing orphan headings.
    deduped: list[Block] = []
    seen: set[tuple[str, str]] = set()
    for block in kept:
        key = (block.type, re.sub(r"\s+", " ", block.text).strip().casefold())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(block)
    while deduped and deduped[-1].type == "heading":
        deduped.pop()

    # A bare "Acknowledgment" heading whose text was lost (or that only led
    # into appendix proofs) is structural residue, not content.
    cleaned: list[Block] = []
    for index, block in enumerate(deduped):
        if (
            block.type == "heading"
            and re.match(r"(?i)^acknowledg(?:e?ments?)$", block.text.strip(" .:"))
        ):
            next_block = deduped[index + 1] if index + 1 < len(deduped) else None
            if next_block is None or next_block.type == "heading":
                continue
        cleaned.append(block)
    deduped = cleaned

    # PDF front matter sometimes survives extraction as a heading such as
    # "records" or "review articles", followed by a raw author list.
    removed_pdf_header = False
    while (
        deduped
        and deduped[0].type in {"heading", "paragraph"}
        and deduped[0].text.strip().lower().rstrip(" .:") in PDF_LEADING_NOISE
    ):
        deduped.pop(0)
        removed_pdf_header = True
    if (
        removed_pdf_header
        and deduped
        and deduped[0].type == "paragraph"
        and looks_like_author_list(deduped[0].text)
    ):
        deduped.pop(0)

    # Front matter can also appear without the ``records`` marker.  Remove
    # author/affiliation paragraphs before the abstract so the first chunk does
    # not open with a list of names, a byline or a laboratory address.
    while deduped:
        first = deduped[0]
        if first.type == "heading":
            author_block = looks_like_author_heading(first.text, title_hint)
        elif first.type == "paragraph":
            author_block = looks_like_author_front_matter(first.text)
        else:
            break
        if not author_block:
            break
        deduped.pop(0)

    # A title heading is often followed by the author/affiliation block.
    # Keep the title, but drop any metadata paragraphs before the abstract.
    if deduped and deduped[0].type == "heading":
        index = 1
        while index < len(deduped) and index <= 6:
            block = deduped[index]
            if block.type == "heading" and re.match(
                r"(?i)^(?:abstract|introduction|keywords)\b",
                block.text.strip(),
            ):
                break
            if block.type in {"heading", "paragraph"} and looks_like_author_front_matter(
                block.text
            ):
                deduped.pop(index)
                continue
            break

    return deduped, {
        "paragraph_words": sum(
            len(block.text.split()) for block in deduped if block.type == "paragraph"
        ),
        "list_words": sum(
            len(block.text.split()) for block in deduped if block.type == "list"
        ),
        "heading_words": sum(
            len(block.text.split()) for block in deduped if block.type == "heading"
        ),
        "code_words": code_words,
    }


def content_type(doc: Document) -> str:
    host = urlparse(doc.url or "").netloc.lower().replace("www.", "")
    site_name = str((doc.extraction or {}).get("site_name") or "")
    if is_github_url(doc.url or "", doc.title or "", site_name):
        return "github_readme"
    if (
        "arxiv.org" in host
        or host.endswith(".pdf")
        or "proceedings" in host
        or "papers.nips" in host
    ):
        return "paper"
    if "wikipedia.org" in host:
        return "encyclopedia"
    if any(
        marker in host
        for marker in (
            "linkedin.com", "googleblog.com", "ai.facebook.com", "research.google",
            "engineering.", "medium.com", "towardsdatascience.com", "amazon.science",
            "dropbox.tech", "netflixtechblog.com", "spotify.com", "nvidia.com",
            "anthropic.com", "openai.com", "fastml.com",
        )
    ):
        return "engineering_blog"
    if any(
        marker in host
        for marker in (
            "scikit-learn.org", "huggingface.co", "readthedocs.io", "tensorflow.org",
            "pytorch.org", "keras.io", "jax.readthedocs.io", "mlflow.org", "docs.",
        )
    ):
        return "documentation"
    if any(
        marker in host
        for marker in (
            "geeksforgeeks.org", "w3schools.com", "fast.ai", "dataschool.io",
            "cs231n.stanford.edu", "cs224d.stanford.edu", "ocw.mit.edu",
        )
    ):
        return "tutorial"
    return "other"


def quality_score(info: dict, original_score: float | None) -> float:
    score = (
        0.30 * min(1.0, info["prose_words"] / 1500.0)
        + 0.20 * min(1.0, info["long_paragraphs"] / 10.0)
        + 0.15 * min(1.0, info["sentences"] / 60.0)
        + 0.15 * info["alpha_ratio"]
        + 0.10 * (1.0 - min(1.0, info["code_ratio"] / 0.40))
        + 0.10 * (1.0 - min(1.0, info["artifacts_per_1k"] / 2.0))
    )
    if original_score is not None:
        score = 0.85 * score + 0.15 * float(original_score)
    return round(max(0.0, min(1.0, score)), 4)


def evaluate(
    doc: Document,
    blocks: list[Block],
    stats: dict,
    profile: dict,
    arxiv_titles: dict[str, str] | None = None,
    *,
    title_hint: str = "",
) -> tuple[list[str], dict]:
    filters = profile.get("filters", {})
    raw_words = len((doc.text or "").split())
    prose_words = stats["paragraph_words"] + stats["list_words"]
    paragraph_text = "\n\n".join(
        block.text for block in blocks if block.type in {"paragraph", "quote"}
    )
    words = paragraph_text.split()
    alpha_ratio = sum(1 for word in words if re.search(r"[A-Za-z]", word)) / max(1, len(words))
    replacement_chars = paragraph_text.count("\ufffd")
    long_paragraphs = sum(
        1 for block in blocks if block.type == "paragraph" and len(block.text.split()) >= 40
    )
    sentence_text = "\n".join(
        block.text for block in blocks if block.type in {"paragraph", "list"}
    )
    sentences = len(re.findall(r"[.!?](?:\s|$)", sentence_text))
    artifacts = scan_artifacts("\n\n".join(block.text for block in blocks if block.type != "heading"))
    artifact_count = sum(artifacts.values())
    artifacts_per_1k = artifact_count / max(1.0, prose_words / 1000.0)
    code_ratio = stats["code_words"] / max(1, raw_words)
    list_ratio = stats["list_words"] / max(1, prose_words)
    heading_ratio = stats["heading_words"] / max(1, raw_words)
    title = title_hint or clean_title(doc.title, doc.url, blocks, arxiv_titles)
    for marker, override in (filters.get("title_overrides", {}) or {}).items():
        if marker in (doc.url or ""):
            title = str(override)
            break
    language, language_confidence = detect_language(paragraph_text)
    ctype = content_type(doc)

    reasons: list[str] = []
    if ctype in set(filters.get("drop_content_types", []) or []):
        reasons.append(f"content type ({ctype})")
    host = urlparse(doc.url or "").netloc.lower().replace("www.", "")
    for domain in filters.get("drop_domains", []) or []:
        if host == domain or host.endswith("." + domain):
            reasons.append(f"low-value domain ({domain})")
            break
    for pattern in filters.get("drop_url_patterns", []) or []:
        if re.search(pattern, doc.url or "", re.IGNORECASE):
            reasons.append(f"low-value url ({pattern})")
            break
    if raw_words < int(filters.get("min_raw_words", 400)):
        reasons.append("too short")
    if prose_words < int(filters.get("min_prose_words", 400)):
        reasons.append("too little prose")
    if stats["paragraph_words"] < int(filters.get("min_paragraph_words", 300)):
        reasons.append("too little paragraph prose")
    if long_paragraphs < int(filters.get("min_long_paragraphs", 2)):
        reasons.append("not narrative")
    if sentences < int(filters.get("min_sentences", 18)):
        reasons.append("too few sentences")
    if alpha_ratio < float(filters.get("min_alpha_ratio", 0.80)):
        reasons.append("low alphabetic ratio")
    if replacement_chars > int(filters.get("max_replacement_chars", 0)):
        reasons.append("replacement characters")
    if raw_words > int(filters.get("max_raw_words", 30000)):
        reasons.append("too long")
    if code_ratio > float(filters.get("max_code_ratio", 0.40)):
        reasons.append("code-heavy")
    if list_ratio > float(filters.get("max_list_ratio", 0.50)):
        reasons.append("list-heavy")
    if heading_ratio > float(filters.get("max_heading_ratio", 0.25)):
        reasons.append("heading-heavy")
    if artifact_count > int(filters.get("max_artifacts", 2)):
        reasons.append(f"artifacts({artifact_count})")
    if artifacts_per_1k > float(filters.get("max_artifacts_per_1k_words", 2.0)):
        reasons.append("artifact-dense")
    if not title:
        reasons.append("no title")
    elif filters.get("drop_low_value_titles", True) and LOW_VALUE_TITLE_RE.match(title):
        reasons.append("low-value title")
    elif title.lower().replace("www.", "") == host:
        reasons.append("site title")
    if filters.get("drop_index_pages", True) and INDEX_TITLE_RE.search(title):
        if list_ratio > 0.35 or len(blocks) > 120:
            reasons.append("index/catalog page")
    if language and language_confidence >= float(
        filters.get("min_language_confidence", 0.80)
    ):
        if language != filters.get("language", "en"):
            reasons.append(f"language ({language})")

    info = {
        "title": title,
        "content_type": ctype,
        "raw_words": raw_words,
        "prose_words": prose_words,
        "paragraph_words": stats["paragraph_words"],
        "list_words": stats["list_words"],
        "heading_words": stats["heading_words"],
        "long_paragraphs": long_paragraphs,
        "sentences": sentences,
        "alpha_ratio": round(alpha_ratio, 4),
        "replacement_chars": replacement_chars,
        "code_ratio": round(code_ratio, 4),
        "list_ratio": round(list_ratio, 4),
        "heading_ratio": round(heading_ratio, 4),
        "artifacts": artifact_count,
        "artifacts_per_1k": round(artifacts_per_1k, 4),
        "language": language,
        "language_confidence": language_confidence,
    }
    info["quality_score"] = quality_score(info, doc.quality_score)
    return reasons, info


def identity_key(doc: Document) -> str:
    """Canonical identity for URL variants of the same document."""
    url = doc.url or ""
    match = ARXIV_ID_RE.search(url)
    if match:
        return f"arxiv:{match.group(1)}"
    parsed = urlparse(url)
    host = parsed.netloc.lower().replace("www.", "")
    path = re.sub(r"(?i)\.pdf$", "", parsed.path.rstrip("/").lower())
    return f"{host}{path}" if path else ""


def deduplicate_identity(docs: list[Document]) -> int:
    """Keep the longest extraction when two URLs identify one document."""
    best: dict[str, Document] = {}
    dropped = 0
    for doc in docs:
        key = identity_key(doc)
        if not key:
            continue
        current = best.get(key)
        if current is None:
            best[key] = doc
            continue
        if len((doc.text or "").split()) > len((current.text or "").split()):
            doc, current = current, doc
        current.kept = False
        current.drop_reason = "duplicate identity"
        best[key] = doc
        dropped += 1
    return dropped


def token_stats(chunks) -> dict:
    counts = sorted(chunk.token_count for chunk in chunks)
    if not counts:
        return {}
    return {
        "min": counts[0],
        "p50": counts[len(counts) // 2],
        "p95": counts[min(len(counts) - 1, int(len(counts) * 0.95))],
        "max": counts[-1],
        "avg": round(sum(counts) / len(counts), 2),
        "total": sum(counts),
    }


def clean_chunk_text(text: str) -> str:
    """Remove rendering markup while preserving the readable heading lines."""
    value = text or ""
    value = HTML_COMMENT_RE.sub(" ", value)
    value = KNOWN_HTML_TAG_RE.sub(" ", value)
    value = URL_RE.sub(" ", value)
    value = EMAIL_RE.sub(" ", value)
    value = value.replace("**", "").replace("__", "")
    value = value.replace("`", "").replace("¶", " ")
    value = EMOJI_RE.sub(" ", value)
    value = re.sub(r"(?m)^\s*#{1,6}\s*", "", value)
    value = TRAILING_HASH_RE.sub("", value)
    value = re.sub(r"(?m)^\s*>\s?", "", value)
    value = re.sub(r"\(\s*\)|\[\s*\]", " ", value)
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\s+([,.;:!?])", r"\1", value)
    value = re.sub(r",{2,}", ",", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    value = "\n".join(line.strip() for line in value.splitlines()).strip()
    return value


def filter_chunks(chunks, *, min_tokens: int, tokenizer: str) -> tuple[list, dict]:
    kept = []
    dropped: Counter[str] = Counter()
    seen: set[str] = set()
    counter = TokenCounter(tokenizer)
    for chunk in chunks:
        text = clean_chunk_text(chunk.text)
        if text != chunk.text:
            chunk.text = text
            chunk.token_count = counter.count(text)
            chunk.content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        words = text.split()
        if chunk.token_count < min_tokens:
            dropped["below minimum tokens"] += 1
            continue
        if len(words) < 30:
            dropped["too few words"] += 1
            continue
        alpha = sum(1 for word in words if re.search(r"[A-Za-z]", word)) / len(words)
        if alpha < 0.80:
            dropped["low alphabetic ratio"] += 1
            continue
        if sum(scan_artifacts(text).values()) > 1:
            dropped["artifacts"] += 1
            continue
        if chunk.content_hash in seen:
            dropped["exact duplicate"] += 1
            continue
        if all(
            not line.strip() or len(line.split()) <= 12
            for line in text.splitlines()
        ):
            dropped["heading-only"] += 1
            continue
        seen.add(chunk.content_hash)
        kept.append(chunk)
    return kept, dict(dropped)


def write_dataset_card(
    path: Path,
    *,
    profile: dict,
    stats: dict,
    output_files: list[str],
    chunk_files: list[str],
) -> None:
    splits = stats.get("splits", {})
    lines = [
        "# Machine Learning SLM Dataset",
        "",
        "Strict, prose-only machine-learning text for small-language-model "
        "training. It is derived from the project's curated ML corpus and is "
        "not a fresh crawl.",
        "",
        "## What is in it",
        "",
        f"- **{stats['output_documents']:,} documents** "
        f"({stats['output_words']:,} words, ~{stats['output_tokens']:,} tokens)",
        f"- **{stats['output_chunks']:,} chunks** at up to "
        f"{profile['chunking']['max_tokens']} tokens "
        f"(overlap {profile['chunking']['overlap_tokens']})",
        f"- **Splits**: " + ", ".join(
            f"{name} {count:,} chunks / {splits.get(name, {}).get('tokens', 0):,} tokens"
            for name, count in sorted(stats.get("split_chunks", {}).items())
        ),
        f"- **Languages**: {stats.get('languages', {})}",
        "",
        "## What was removed",
        "",
        "Code blocks, tables, formulas, captions, references, navigation, "
        "marketing/install copy, link farms, catalogue/index pages, "
        "non-English text, short fragments and near-duplicate documents.",
        "",
        "## Files",
        "",
        "```",
        *[f"{Path(file).name}" for file in output_files],
        "chunks/",
        *[f"  {Path(file).name}" for file in chunk_files],
        "manifest.json",
        "dataset_card.md",
        "review/",
        "```",
        "",
        "## Schema",
        "",
        "Each document line contains `id`, `text`, `url`, `source`, `title`, "
        "`fetched_at`, `language`, `quality_score`, `difficulty`, "
        "`curriculum_rank`, `curriculum_level`, `metadata`, and "
        "`schema_version`. Chunks additionally contain `doc_id`, "
        "`heading_path`, `chunk_index`, `token_count`, `split`, and "
        "`content_hash`.",
        "",
        "## Usage",
        "",
        "```python",
        "import json",
        "from pathlib import Path",
        "",
        "records = []",
        "for shard in sorted(Path('data/curated/machine_learning_slm/chunks').glob('chunks_train_*.jsonl')):",
        "    with shard.open() as f:",
        "        records.extend(json.loads(line) for line in f)",
        "texts = [record['text'] for record in records]",
        "```",
        "",
        "## Reproduce",
        "",
        "```bash",
        ".venv/bin/python tools/build_slm_dataset.py \\",
        "  --profile configs/data/curated/machine_learning/slm_profile.yaml",
        "```",
        "",
        "## Caveats",
        "",
        "- Source pages keep their original licenses; check each `url` before "
        "redistribution.",
        "- The export is intentionally aggressive. If you need code or formula "
        "coverage, build a second profile from the same Stage-E snapshot.",
        "- `quality_score` is a deterministic heuristic, not a learned classifier.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        default="configs/data/curated/machine_learning/slm_profile.yaml",
        help="SLM export profile (YAML)",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Optional JSONL file or directory of documents_*.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override the profile output directory",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N input documents (smoke test)",
    )
    args = parser.parse_args()

    profile_path = Path(args.profile)
    profile = load_profile(profile_path)
    output_dir = Path(args.output_dir or profile["output_dir"])
    input_path, input_kind = discover_input(profile, args.input)
    arxiv_titles = (
        build_arxiv_title_index(input_path) if input_kind == "staging" else {}
    )
    # A Stage-E snapshot is a full audit trail, not a filtered corpus.  Its
    # ``kept`` flag reflects the main pipeline's gates and must be respected.
    docs = read_input(
        input_path,
        limit=args.limit,
        only_kept=input_kind == "staging",
    )
    if not docs:
        print("No input documents found.", file=sys.stderr)
        return 1

    input_docs = len(docs)
    input_words = sum(len((doc.text or "").split()) for doc in docs)
    input_artifacts = Counter()
    for doc in docs:
        input_artifacts.update(scan_artifacts(doc.text or ""))

    print(f"Loaded {input_docs:,} documents from {input_path} ({input_kind})")

    rows: list[dict] = []
    for doc in docs:
        raw_blocks = doc.blocks or text_to_cleaning_blocks(doc.text or "")
        title_hint = clean_title(doc.title, doc.url, raw_blocks, arxiv_titles)
        for marker, override in (profile.get("filters", {}).get("title_overrides", {}) or {}).items():
            if marker in (doc.url or ""):
                title_hint = str(override)
                break
        blocks, block_stats = purify_document(doc, title_hint=title_hint)
        reasons, info = evaluate(
            doc,
            blocks,
            block_stats,
            profile,
            arxiv_titles,
            title_hint=title_hint,
        )
        doc.blocks = blocks
        doc.text = "\n\n".join(block.text for block in blocks).strip()
        doc.title = info["title"]
        doc.quality_score = info["quality_score"]
        doc.stage = "slm_clean"
        doc.kept = not reasons
        doc.drop_reason = ", ".join(reasons) if reasons else None
        doc.metadata["slm_clean"] = {
            **info,
            "reasons": reasons,
            "profile": profile.get("name", "slm"),
        }
        rows.append({"doc": doc, "info": info, "reasons": reasons})

    # Keep only documents that survived the content gates for deduplication.
    candidates = [row["doc"] for row in rows if row["doc"].kept]
    dedup_stats = {"exact": 0, "fuzzy": 0, "paragraphs": 0, "identity": 0}
    if candidates:
        dedup_stats["identity"] = deduplicate_identity(candidates)
        candidates = [doc for doc in candidates if doc.kept]
        if profile.get("dedup", {}).get("exact", True):
            result = ExactDuplicates(text_field="text", id_field="id")(candidates)
            dedup_stats["exact"] = result.exact_duplicates
        if profile.get("dedup", {}).get("fuzzy", True):
            result = FuzzyDeduplicator(
                threshold=float(profile["dedup"].get("fuzzy_threshold", 0.82)),
                num_perm=int(profile["dedup"].get("fuzzy_num_perm", 128)),
            )(candidates)
            dedup_stats["fuzzy"] = result.fuzzy_duplicates
        if profile.get("dedup", {}).get("paragraph", True):
            result = deduplicate_paragraphs(
                candidates,
                min_words=int(profile["dedup"].get("paragraph_min_words", 12)),
            )
            dedup_stats["paragraphs"] = result.paragraph_duplicates

    # Recalculate text after paragraph removal and content gates.
    for row in rows:
        doc = row["doc"]
        if doc.kept and doc.blocks:
            doc.text = "\n\n".join(block.text for block in doc.blocks).strip()

    final_docs = [row["doc"] for row in rows if row["doc"].kept]
    if not final_docs:
        print("No documents survived the SLM filters.", file=sys.stderr)
        return 1

    final_docs = rank_documents(final_docs)
    final_dataset = DocumentDataset(final_docs)
    chunks = chunk_documents(
        final_dataset,
        max_tokens=int(profile["chunking"]["max_tokens"]),
        overlap_tokens=int(profile["chunking"]["overlap_tokens"]),
        min_tokens=int(profile["chunking"]["min_tokens"]),
        tokenizer=profile["chunking"]["tokenizer"],
        splits=profile.get("splits", {"train": 0.90, "val": 0.05, "test": 0.05}),
        schema_version=str(profile.get("output", {}).get("schema_version", "2.0")),
    )
    chunks, chunk_drop_reasons = filter_chunks(
        chunks,
        min_tokens=int(profile["chunking"].get("drop_below_tokens", 80)),
        tokenizer=profile["chunking"]["tokenizer"],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_files = write_dataset(
        final_dataset,
        output_dir=output_dir,
        output_format=profile.get("output", {}).get("format", "jsonl"),
        shard_size_records=int(profile.get("output", {}).get("shard_size_records", 10000)),
        prefix="documents",
        schema_version=str(profile.get("output", {}).get("schema_version", "2.0")),
    )
    chunk_files = write_chunk_files(
        chunks,
        output_dir=output_dir / "chunks",
        output_format=profile.get("output", {}).get("format", "jsonl"),
        shard_size_records=int(profile.get("output", {}).get("shard_size_records", 10000)),
    )

    # Review artifacts: only metadata for rejected documents, so the audit is
    # cheap to inspect without copying rejected text around.
    review_dir = output_dir / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    rejected = []
    for row in rows:
        doc = row["doc"]
        if doc.kept:
            continue
        rejected.append({
            "id": doc.id,
            "title": row["info"]["title"],
            "url": doc.url,
            "reasons": row["reasons"] or [doc.drop_reason or "deduplicated"],
            "content_type": row["info"]["content_type"],
            "raw_words": row["info"]["raw_words"],
            "prose_words": row["info"]["prose_words"],
            "code_ratio": row["info"]["code_ratio"],
            "quality_score": row["info"]["quality_score"],
        })
    with (review_dir / "rejected.jsonl").open("w", encoding="utf-8") as f:
        for record in rejected:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    output_words = sum(len(doc.text.split()) for doc in final_docs)
    output_artifacts = Counter()
    for chunk in chunks:
        output_artifacts.update(scan_artifacts(chunk.text))
    split_chunks = Counter(chunk.split for chunk in chunks)
    split_tokens = Counter()
    for chunk in chunks:
        split_tokens[chunk.split] += chunk.token_count
    split_stats = {
        split: {"chunks": split_chunks[split], "tokens": split_tokens[split]}
        for split in sorted(split_chunks)
    }
    drop_reasons = Counter()
    for record in rejected:
        for reason in record["reasons"]:
            drop_reasons[reason.split("(")[0].strip()] += 1

    stats = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "profile": profile.get("name", "slm"),
        "input_kind": input_kind,
        "input_path": str(input_path),
        "input_documents": input_docs,
        "input_words": input_words,
        "input_artifacts": dict(input_artifacts),
        "output_documents": len(final_docs),
        "output_words": output_words,
        "output_tokens": sum(chunk.token_count for chunk in chunks),
        "output_chunks": len(chunks),
        "retention_documents": round(len(final_docs) / max(1, input_docs), 4),
        "retention_words": round(output_words / max(1, input_words), 4),
        "dedup": dedup_stats,
        "chunk_drop_reasons": chunk_drop_reasons,
        "chunk_tokens": token_stats(chunks),
        "splits": split_stats,
        "split_chunks": dict(split_chunks),
        "content_types": dict(Counter(
            row["info"]["content_type"] for row in rows if row["doc"].kept
        )),
        "domains": dict(Counter(
            urlparse(row["doc"].url).netloc.replace("www.", "")
            for row in rows if row["doc"].kept
        ).most_common(30)),
        "drop_reasons": dict(drop_reasons.most_common()),
        "languages": dict(Counter(
            row["info"]["language"] for row in rows if row["doc"].kept
        )),
        "artifacts_after": dict(output_artifacts),
        "curriculum_levels": dict(Counter(
            doc.curriculum_level for doc in final_docs
        )),
        "avg_quality_score": round(
            sum(doc.quality_score or 0.0 for doc in final_docs) / max(1, len(final_docs)),
            4,
        ),
    }

    manifest_path = write_manifest(
        output_dir,
        output_files,
        stats=stats,
        chunk_files=chunk_files,
        schema_version=str(profile.get("output", {}).get("schema_version", "2.0")),
        config_hash=profile_hash(profile),
    )
    write_dataset_card(
        output_dir / "dataset_card.md",
        profile=profile,
        stats=stats,
        output_files=output_files,
        chunk_files=chunk_files,
    )
    (review_dir / "report.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"Wrote {len(final_docs):,} documents / {len(chunks):,} chunks "
        f"({stats['output_tokens']:,} tokens) to {output_dir}"
    )
    print(f"Manifest: {manifest_path}")
    print(f"Rejected audit: {review_dir / 'rejected.jsonl'}")
    print(
        "Top drop reasons: "
        + ", ".join(f"{reason} ({count})" for reason, count in drop_reasons.most_common(10))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
