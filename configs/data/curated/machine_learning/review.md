# Machine Learning SLM Dataset Review

**Date:** 2026-11-18
**Profile:** `configs/data/curated/machine_learning/slm_profile.yaml`
**Builder:** `tools/build_slm_dataset.py`
**Input:** `.pipeline_staging/machine_learning/stage_E_deduped.jsonl` (Stage E, `kept=True` only)
**Output:** `data/curated/machine_learning_slm/`

## Outcome

The export is a strict, prose-first machine-learning corpus built from the already
curated Stage E snapshot. It is not a fresh crawl and does not change Stages A–F.

| Metric | Value |
|---|---:|
| Input documents | 2,528 |
| Input words | 4,408,045 |
| Output documents | 368 |
| Output words | 1,021,999 |
| Output chunks | 3,009 |
| Output tokens (`cl100k_base`) | 1,336,653 |
| Document retention | 14.56% |
| Word retention | 23.18% |
| Average quality score | 0.9573 |
| Languages | 368 English |

The large drop is intentional: the input is a mixed web/PDF corpus, and this
export keeps only self-contained prose. Most removed documents were code-heavy
READMEs, API/reference pages, link farms, slide decks, course/project pages,
dataset catalogues, marketing pages, short abstracts, or PDFs that were mostly
tables, formulas, and reference lists.

## What was done

1. **Block purification.** Code, tables, formulas, captions, footnotes,
   navigation, and boilerplate blocks were removed before sentence filtering.
2. **Markup and artifact removal.** Markdown, HTML/XML, wiki markup, URLs,
   emails, LaTeX commands, inline citations, arXiv/DOI identifiers, and HTML
   entities were stripped. Lines that were only links or badges were dropped.
3. **Front/back matter removal.** PDF title pages, author lists, affiliations,
   correspondence notes, ACL metadata, `References`/`Bibliography` sections,
   publisher licence tails ("Rights and permissions", "Cite this article"),
   and bibliography blocks without a heading were removed.
4. **Sentence and paragraph filtering.** Sentences shorter than 6 words or
   longer than 90 words were dropped, as were fragments without prose, code
   syntax, formulas, marketing/referral copy, and citation fragments such as
   sentences beginning with `(2012)` or `et al.`.
5. **Document gates.** A document had to pass all of the thresholds in the
   profile: at least 400 raw words, 400 prose words, 300 paragraph words, two
   paragraphs of 40+ words, 18 sentences, and 80% alphabetic tokens; at most
   40% code, 50% list, 25% heading, 30,000 words, and 2 artifact hits per
   1,000 words.
6. **Title recovery.** Titles were recovered from headings, `<title>`, URL
   slugs, and arXiv `/abs/` pages. Explicit overrides fix known bad extractions.
7. **Deduplication.** Canonical-URL identity dedup ran first, followed by exact
   document hashes, MinHash fuzzy dedup (Jaccard 0.82), paragraph dedup, and
   chunk-hash dedup.
8. **Splitting and chunking.** Documents were split 90/5/5 at the document
   level, then chunked at 512 `cl100k_base` tokens with 64-token overlap.
   Chunks below 80 tokens were dropped.

## Removals

Reason counts are **tags**, not document counts: one rejected document can
carry several reasons. The 2,160 rejected records produced 7,152 reason tags.

| Reason | Documents tagged | Typical examples |
|---|---:|---|
| content type | 1,335 | GitHub READMEs, API dumps, package landing pages |
| too little paragraph prose | 1,232 | abstract-only pages, link lists, tables |
| too little prose | 1,190 | code/command documentation, navigation pages |
| not narrative | 1,020 | reference pages, catalogues, slide fragments |
| too few sentences | 942 | abstracts, installation guides, dataset cards |
| too short | 674 | product pages, short blog stubs |
| list-heavy | 245 | "awesome" lists, course indexes, tool directories |
| low-value domain | 163 | product, course, person, project and dataset sites |
| low-value url | 118 | auto-example pages, slide decks, SEO pages |
| code-heavy | 112 | repository READMEs and code walkthroughs |
| replacement characters | 67 | PDFs with broken encodings |
| index/catalog page | 21 | awesome lists, dataset/tool catalogues |
| low alphabetic ratio | 13 | formula- or table-dominated pages |
| low-value title | 8 | navigation/page-title fragments |
| too long | 6 | over 30,000 words |
| site title | 3 | generic site names |
| duplicate identity | 2 | same canonical document |
| language | 1 | non-English |

Notable manual removals and fixes from the audit:

- Slide decks (`graph-ssl.wdfiles.com/...tutorial_slides`,
  `blog.shakirm.com/.../Bayes_Deep.pdf`) and the self-promotional
  `principiamundi.com/posts/didact-anatomy` narrative.
- Product/docs/catalogue pages that slipped earlier gates, including
  `code.claude.com`, `langfuse.com/docs`, `docs.llamaindex.ai`,
  `learn.microsoft.com/agent-framework`, `sas.com`, `hackr.io`,
  `referit3d.github.io`, `svail.github.io`, `karpathy.ai`,
  `archive.ics.uci.edu/ml`, `openml.org`, `huggingface.co/docs/*`,
  paper landing pages under `proceedings.mlr.press/*.html`, and
  `developers.google.com/search/docs/.../ranking-systems-guide`.
- The RNN paper's surviving bibliography tail
  (`mikolov_interspeech2010`) and the Nature/Contrastive publisher tail
  ("Rights and permissions", "Cite this article").
- PDF affiliation blocks, figure captions, running headers, numeric-only
  paragraphs/headings, pseudocode headings, and footnote markers glued to the
  first word (`4We ...`).
- False-positive gates that previously deleted legitimate prose containing
  `from`, `class`, `return`, `pricing`, `newsletter`, or `sign in`.

## Final statistics

### Splits

Splits are by document; no document appears in more than one split.

| Split | Documents | Chunks | Tokens | Token share |
|---|---:|---:|---:|---:|
| train | 333 | 2,705 | 1,202,331 | 89.95% |
| val | 17 | 153 | 67,143 | 5.02% |
| test | 18 | 151 | 67,179 | 5.03% |
| **total** | **368** | **3,009** | **1,336,653** | **100%** |

### Chunk shape

| Metric | Value |
|---|---:|
| Minimum tokens | 80 |
| Median tokens | 483 |
| 95th percentile | 508 |
| Maximum tokens | 512 |
| Mean tokens | 444.22 |
| Chunks dropped (<80 tokens) | 25 |
| Heading-only chunks dropped | 1 |

### Composition

| Content type | Documents |
|---|---:|
| other | 133 |
| engineering blog | 119 |
| paper | 69 |
| encyclopedia | 28 |
| documentation | 16 |
| tutorial | 3 |

| Curriculum level | Documents |
|---|---:|
| foundational | 133 |
| intermediate | 98 |
| advanced | 59 |
| expert | 78 |

Top domains: `arxiv.org` (64), `engineering.linkedin.com` (30),
`en.wikipedia.org` (28), `ai.googleblog.com` (21), `ai.facebook.com` (18),
`scikit-learn.org` (13), `multithreaded.stitchfix.com` (10), plus engineering
blogs from Spotify, Dropbox, Amazon Science, Anthropic, Shopify, Zalando,
Cloudflare, Etsy, and others.

## Quality checks

The final audit found:

- **Zero** duplicate chunks, duplicate chunk texts, duplicate document texts,
  or duplicate case-folded titles.
- **Zero** documents with no chunks, unknown doc IDs, or mixed-split documents.
- **Zero** chunks outside the 80–512 token range.
- **Zero** token-count mismatches when re-encoding every chunk with
  `cl100k_base`.
- **Zero** URLs, emails, HTML/XML tags, markdown constructs, LaTeX commands,
  replacement characters, numeric citations, empty brackets, DOI strings,
  arXiv-preprint strings, bibliography headings, or copyright boilerplate in
  documents or chunks.
- **Zero** reference-like chunks under the bibliography heuristic.
- **Zero** dangling-preposition chunk endings.
- All document-level artifacts scanned at zero after cleaning (URLs, LaTeX,
  wiki templates/links, HTML entities, arXiv IDs, ISBNs, markdown images).

### Audit false positives

Three remaining QA flags were inspected manually and are legitimate text:

- Two `$...$` "paired math" matches are dollar amounts in prose, not formulas.
- Three "ACL metadata" matches are prose about author-topic models
  ("the author information ... the author-topic model").
- The single lowercase chunk start is the real package title
  `topicmodels: An R Package for Fitting Topic Models`.

## Caveats and known residuals

- **PDF footnotes.** Some chunks begin with a footnote number and clean prose
  (for example `14 The equation presented here ...`). These were kept rather
  than risk deleting section numbers or legitimate enumerations.
- **Section numbers.** 165 chunks start with a digit, mostly section headings
  such as `3.1 Problem Setup`; this is structural, not a table or formula.
- **Hyphen/dash residue.** A small number of PDF lines retain spaced hyphens or
  dash-normalized constructions (`pre- or post-processing`, `understanding-
  possible`). They are readable prose, not broken markup.
- **Source bias.** The corpus is English-only and skewed toward arXiv and
  corporate ML engineering blogs. It is not a balanced survey of the field.
- **Split leakage.** Splits are document-level but not stratified by domain,
  author, or date. The same organization or topic can appear in different
  splits; no document or chunk overlaps.
- **Licensing.** Licences are inherited from the source pages and are not
  normalized here. Review before redistribution or commercial training.
- **Scope.** The export is for prose pretraining. It should not be used to
  teach code generation, table reasoning, or symbolic mathematics, because
  those blocks were deliberately removed.

## Files

```
data/curated/machine_learning_slm/
  documents_00000.jsonl
  chunks/
    chunks_train_00000.jsonl
    chunks_val_00000.jsonl
    chunks_test_00000.jsonl
  manifest.json
  dataset_card.md
  review/
    report.json
    rejected.jsonl
```

`documents_00000.jsonl` contains the cleaned documents. The chunk files add
`doc_id`, `heading_path`, `chunk_index`, `token_count`, `split`, and
`content_hash`. `review/rejected.jsonl` is metadata-only (title, URL, reasons,
content type, counts, quality score), so rejected text is not duplicated.

## Reproduction

```bash
.venv/bin/python tools/build_slm_dataset.py \
  --profile configs/data/curated/machine_learning/slm_profile.yaml
```

The build regenerates `documents_00000.jsonl`, `chunks/`, `manifest.json`,
`dataset_card.md`, `review/report.json`, and `review/rejected.jsonl`. This
review is the manual audit of that build.
