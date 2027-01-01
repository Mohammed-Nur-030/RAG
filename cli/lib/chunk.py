import re

FENCE = "```"
# Only real HTML tags from generated reference pages (F8). Not "<namespace>" placeholders in prose.
HTML_TAG = re.compile(
    r'</?(?:div|span|table|thead|tbody|tr|td|th|ul|ol|li|label|p|br|code|a|b|i|em|strong)\b(?:[^>"]|"[^"]*")*>'
)


def naive_chunk(doc: dict, chunk_size: int = 180, overlap: int = 30, **_) -> list[dict]:
    """Fixed-size word windows with overlap (Boot.dev CH5 L1-L2). The baseline on purpose."""
    words = doc["content"].split()
    meta = {k: v for k, v in doc.items() if k != "content"}
    step_size = chunk_size - overlap
    chunks = []

    for chunk_idx, word_idx in enumerate(range(0, len(words), step_size)):
        chunk_words = words[word_idx : word_idx + chunk_size]
        # A tail window holding only the overlap repeats the previous chunk, so skip it.
        # Never on the first window, or docs shorter than `overlap` would produce no chunks.
        if chunk_idx > 0 and len(chunk_words) <= overlap:
            break
        chunks.append({
            **meta,
            "chunk_idx": chunk_idx,
            "id": f'{doc["source"]}#{chunk_idx}',
            "text": " ".join(chunk_words),
        })
    

    return chunks


# ---------- structured chunker (lesson 1.4, v2: fixes F8, F9, F11) ----------

def _fence_marks(line: str) -> int:
    """How many fence markers a line holds (F12). K8s docs have three odd shapes:
    "``````" (typo, one marker), "```kubectl -A```" (open AND close on one line, two),
    and "text ```" (closes at the end of a text line, one)."""
    s = line.strip()
    if set(s) == {"`"}:
        return 1 if len(s) >= 3 else 0
    return int(s.startswith(FENCE)) + int(s.endswith(FENCE))


def _flips_fence(line: str) -> bool:
    return _fence_marks(line) % 2 == 1


def _word_count(text: str) -> int:
    return len(text.split())


def _split_sections(content: str) -> list[dict]:
    """Pass 1: cut at ## headings outside fences. Each section = its heading path + its lines."""
    sections = []
    headings = []      # [(level, text)], e.g. [(2, "Rolling Back"), (3, "Checking History")]
    lines = []
    in_fence = False

    for line in content.splitlines():
        if _flips_fence(line):
            in_fence = not in_fence
        elif not in_fence and not _fence_marks(line):
            if line.startswith("##"):
                sections.append({"headings": headings, "lines": lines})
                level = len(line) - len(line.lstrip("#"))  # "### X" -> 3
                # drop the sibling (same level) and anything deeper, then add this heading
                headings = [(lvl, h) for lvl, h in headings if lvl < level]
                headings = headings + [(level, line.lstrip("#").strip())]
                lines = []
            elif "<" in line:
                line = HTML_TAG.sub(" ", line).rstrip()  # F8: HTML pages -> plain text
        lines.append(line)

    sections.append({"headings": headings, "lines": lines})
    return sections


def _merge_small(sections: list[dict], min_words: int) -> list[dict]:
    """Pass 2 (F9): a section under min_words is carried forward into the next one,
    if that next one is its child or its sibling. Heading-only sections vanish this way."""
    merged = []
    carry = None

    for sec in sections:
        if carry is not None:
            parent_h, carry_h, sec_h = carry["headings"][:-1], carry["headings"], sec["headings"]
            if sec_h[: len(carry_h)] == carry_h:            # child (or intro before 1st heading)
                sec = {"headings": sec_h, "lines": carry["lines"] + [""] + sec["lines"]}
            elif sec_h[: len(parent_h)] == parent_h:        # sibling under the same parent
                sec = {"headings": parent_h, "lines": carry["lines"] + [""] + sec["lines"]}
            elif merged and merged[-1]["headings"][: len(parent_h)] == parent_h:
                merged[-1] = {"headings": parent_h,             # last child: merge backward
                              "lines": merged[-1]["lines"] + [""] + carry["lines"]}
            else:                                           # unrelated topic: keep it alone
                merged.append(carry)
            carry = None

        if _word_count("\n".join(sec["lines"])) < min_words:
            carry = sec
        else:
            merged.append(sec)

    if carry is not None:     # small last section: merge backward if related, else keep alone
        parent_h = carry["headings"][:-1]
        if merged and merged[-1]["headings"][: len(parent_h)] == parent_h:
            merged[-1] = {"headings": parent_h, "lines": merged[-1]["lines"] + [""] + carry["lines"]}
        else:
            merged.append(carry)
    return merged


def _units(lines: list[str], chunk_size: int, overlap: int = 0) -> list[str]:
    """Pass 3a: break a section into pieces that are never cut further.
    A paragraph (blank-line separated) is one piece; a paragraph with a fence is never cut.
    A prose paragraph over chunk_size falls back to lines, then to word windows.
    Windows are chunk_size - overlap long, so _pack has room to put the overlap in front."""
    paragraphs, current, in_fence = [], [], False
    for line in lines:
        if _flips_fence(line):
            in_fence = not in_fence
        if not in_fence and not line.strip():
            if current:
                paragraphs.append(current)
            current = []
            continue
        current.append(line)
    if current:
        paragraphs.append(current)

    units = []
    for para in paragraphs:
        text = "\n".join(para)
        has_code = any(_fence_marks(line) for line in para)
        if has_code or _word_count(text) <= chunk_size:
            units.append(text)  # code too big stays whole: truncation beats a broken code block
            continue
        window = chunk_size - overlap
        for line in para:
            words = line.split()
            for i in range(0, len(words), window):
                units.append(" ".join(words[i : i + window]))
    return units


def _tail(unit: str, overlap: int) -> str:
    """The last `overlap` words of a unit, repeated at the start of the next chunk.
    Nothing from a unit with code: half a code block would open a fence it never closes (F12)."""
    if overlap <= 0 or any(_fence_marks(line) for line in unit.splitlines()):
        return ""
    return " ".join(unit.split()[-overlap:])


def _pack(units: list[str], chunk_size: int, overlap: int = 0) -> list[str]:
    """Pass 3b: put whole units into a chunk until the next one would go over chunk_size.
    With overlap, each new chunk starts with the last `overlap` words of the previous one
    (same idea as naive_chunk), but only inside one section and only when it still fits."""
    chunks, current, count = [], [], 0
    for unit in units:
        n = _word_count(unit)
        if current and count + n > chunk_size:
            chunks.append("\n\n".join(current))
            tail = _tail(current[-1], overlap)
            if tail and _word_count(tail) + n <= chunk_size:
                current, count = [tail], _word_count(tail)
            else:
                current, count = [], 0
        current.append(unit)
        count += n
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def structured_chunk(doc: dict, chunk_size: int = 180, overlap: int = 0, min_words: int = 30,
                     **_) -> list[dict]:
    """Cut at headings, never inside a fence, merge tiny sections, split big ones at paragraphs.
    `title` stays the page title; the heading path goes in a new `section` field (F11)."""
    meta = {k: v for k, v in doc.items() if k != "content"}
    sections = _merge_small(_split_sections(doc["content"]), min_words)
    chunks = []

    for sec in sections:
        section_path = " / ".join(h for _, h in sec["headings"])
        units = _units(sec["lines"], chunk_size, overlap)
        for text in _pack(units, chunk_size, overlap):
            text = text.strip()
            if not text:
                continue
            chunks.append({
                **meta,
                "section": section_path,
                "chunk_idx": len(chunks),
                "id": f'{doc["source"]}#{len(chunks)}',
                "text": text,
            })

    return chunks


CHUNKERS = {"naive": naive_chunk, "structured": structured_chunk}


def chunk_all(docs: list[dict], strategy: str, **params) -> list[dict]:
    """Run one chunker over every doc and return one flat list of chunks."""
    chunker = CHUNKERS[strategy]           # e.g. "naive" -> the naive_chunk function itself
    all_chunks = []
    for doc in docs:                       # docs is a list; each doc is ONE dict
        doc_chunks = chunker(doc, **params)  # list of chunk dicts for this one doc
        all_chunks.extend(doc_chunks)      # extend, not append: keep the list flat
    return all_chunks
