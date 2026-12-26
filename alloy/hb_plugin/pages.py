# Copyright 2026 ETH Zurich and the Alloy authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The docs-md pages of the agent-study ablation (none, docs-md, tool): each tool target's vendor documentation as
markdown skill pages, one packet per target.

    python -m alloy.hb_plugin.pages tensix TREE          # the tt-metal pages from a tt-metal v0.63.0 tree
    python -m alloy.hb_plugin.pages softhier TREE        # the RVV 1.0 spec and the softhier-sdk headers from its tree
    python -m alloy.hb_plugin.pages x86|arm|sm90|gfx942|gfx90a
    python -m alloy.hb_plugin.pages index                # every packet's index page, from the pages on disk

A PDF is downloaded, its SHA-256 recorded, and converted by pymupdf4llm. Run the PDF packets and ``index`` under
``uv run --with pymupdf4llm==2.1``. docs_manifest.json records, per packet, the rule, every source and every page. The
``docs-md-<packet>`` packets of plugin.yaml are rewritten from the pages on disk. Each packet opens with an index page
(``docs-md-<packet>-00-index``): every page's sections from the source's outline, with the line each starts on.
"""

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Any, cast

import platformdirs

from alloy.jsontype import Json

__all__ = [
    "Chapter",
    "COMPUTE_API",
    "DATAFLOW_API",
    "DOCS",
    "ISA",
    "MANIFEST",
    "PLUGIN",
    "RULE",
    "SKILLS",
    "docs_pages",
    "index_page_name",
    "located",
    "main",
    "md_outline",
    "norm",
    "packets_block",
    "page_entries",
    "section_index",
    "write_index_pages",
]

SKILLS = pathlib.Path(__file__).parent / "skills"
MANIFEST = pathlib.Path(__file__).parent / "docs_manifest.json"
PLUGIN = pathlib.Path(__file__).parent / "plugin.yaml"
CACHE = platformdirs.user_cache_path() / "alloy-docs"
#: The pandoc filter for tt-metal's docs: no navigation, no figures the agent cannot see.
FILTER = pathlib.Path(__file__).parent / "docs.lua"

#: What docs-md holds: one rule, fixed before any eval run (fairness F17), not what a pilot needed.
RULE = """\
docs-md is the vendor's own reference for the task's target, converted to markdown and nothing added:
  * tensix: tt-metal v0.63.0 (tt-llk at the commit it pins): tt_metal/include/compute_kernel_api.h and every file under
    tt_metal/include/compute_kernel_api/, verbatim; tt_metal/hw/inc/dataflow_api.h, verbatim; METALIUM_GUIDE.md, then
    every page of docs/source/tt-metalium/tt_metal/ under programming_model/, advanced_topics/, examples/ and
    apis/kernel_apis/, in path order, converted from reStructuredText by pandoc (gfm), leaving out a page that is only
    doxygen directives;
  * x86 (avx2, avx512, avx512_fp16): the Intel 64 and IA-32 Architectures Software Developer's Manual, Volume 2;
  * arm (neon, sve, sme): the Arm C Language Extensions (acle.md and neon_intrinsics/advsimd.md) at a pinned commit;
  * sm90: the PTX ISA of the CUDA version the bench image ships (13.4: PTX ISA 9.4), the CUDA C++ Programming Guide,
    and the CUDA Math API reference (the half, bf16 and FP8 types and intrinsics, the device math functions);
  * gfx942: the AMD Instinct MI300 CDNA3 ISA reference and AMD's "Matrix Core Programming on CDNA3" (the HIP
    __builtin_amdgcn_mfma_* intrinsics, at a pinned commit); gfx90a: the AMD Instinct MI200 CDNA2 ISA reference;
  * softhier: the RISC-V V extension 1.0 spec (Spatz runs RVV) and softhier-sdk's README.md and
    runtime/runtime/include/*.h, verbatim, at the commit isa/softhier_pins.toml pins.
A PDF becomes one page per entry of its outline at the shallowest level with more than one entry (one page when it
has no outline), converted by pymupdf4llm without its running page headers and footers; a markdown source one page per
heading at that level, outside code fences and front matter. The cover, contents, preface, notices and disclaimers are
left out.
"""

#: The compute API: the umbrella header and its folder.
COMPUTE_API = ("tt_metal/include/compute_kernel_api.h", "tt_metal/include/compute_kernel_api")
#: The data-movement (reader and writer) API.
DATAFLOW_API = ("tt_metal/hw/inc/dataflow_api.h",)
#: The kernel-writing pages of the tt-metalium docs.
DOCS_ROOT = "docs/source/tt-metalium/tt_metal"
DOCS = ("programming_model", "advanced_topics", "examples", "apis/kernel_apis")
GUIDE = "METALIUM_GUIDE.md"

TT_PAGES = {
    "tt-metal-compute-api": (
        (
            "The tt-metal v0.63.0 compute kernel API headers (compute_kernel_api.h and compute_kernel_api/), verbatim with "
            "their doc comments."
        ),
        "before writing a Tensix compute kernel or calling a compute API function.",
    ),
    "tt-metal-dataflow-api": (
        "The tt-metal v0.63.0 data-movement API header (dataflow_api.h), verbatim with its doc comments.",
        "before writing a Tensix reader or writer kernel.",
    ),
    "tt-metal-docs": (
        (
            "The tt-metal v0.63.0 documentation on writing kernels: METALIUM_GUIDE.md and the tt-metalium pages on the "
            "programming model, tiles, memory, compute engines, the examples and the kernel APIs."
        ),
        "before writing any Tensix kernel, to learn the programming model and the kernel APIs.",
    ),
}

ACLE = "https://raw.githubusercontent.com/ARM-software/acle/74fa229b09d1c5af533a88e387e470c26494953f"
ROCM_BLOGS = "https://raw.githubusercontent.com/ROCm/rocm-blogs/05d38f145881a4372b8122247037c265b20f3314/blogs"


@dataclass(frozen=True)
class Source:
    """A downloaded document: its short title (each page names it) and where it is fetched from."""

    title: str
    url: str


#: The downloaded sources of each packet, and the targets it is for.
ISA: dict[str, tuple[str, tuple[Source, ...]]] = {
    "x86": ("x86 AVX2, AVX-512 and AVX-512 FP16", (
        Source("Intel SDM Vol. 2", "https://cdrdv2-public.intel.com/671110/325383-sdm-vol-2abcd.pdf"),
    )),
    "arm": ("Arm NEON, SVE and SME", (
        Source("Arm ACLE", f"{ACLE}/main/acle.md"),
        Source("Arm ACLE Advanced SIMD intrinsics", f"{ACLE}/neon_intrinsics/advsimd.md"),
    )),
    "sm90": ("NVIDIA sm90 (PTX and CUDA C++)", (
        Source("PTX ISA 9.4", "https://docs.nvidia.com/cuda/pdf/ptx_isa_9.4.pdf"),
        Source("CUDA C++ Programming Guide", "https://docs.nvidia.com/cuda/pdf/CUDA_C_Programming_Guide.pdf"),
        Source("CUDA Math API", "https://docs.nvidia.com/cuda/pdf/CUDA_Math_API.pdf"),
    )),
    "gfx942": ("AMD gfx942 (CDNA3)", (
        Source("AMD CDNA3 ISA", (
            "https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/"
            "amd-instinct-mi300-cdna3-instruction-set-architecture.pdf"
        )),
        # the HIP compiler intrinsics of the MFMA instructions (__builtin_amdgcn_mfma_*), which the ISA reference
        # leaves to AMD's matrix-core notes
        Source("AMD Matrix Core Programming on CDNA3",
               f"{ROCM_BLOGS}/software-tools-optimization/matrix-cores-cdna/README.md"),
    )),
    "gfx90a": ("AMD gfx90a (CDNA2)", (Source("AMD CDNA2 ISA", (
        "https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/"
        "instinct-mi200-cdna2-instruction-set-architecture.pdf"
    )),)),
    "softhier": ("SoftHier v1", (
        Source("RISC-V V 1.0", "https://github.com/riscv/riscv-v-spec/releases/download/v1.0/riscv-v-spec-1.0.pdf"),
    )),
}  # fmt: skip
#: The softhier-sdk files a softhier page holds verbatim, relative to its tree.
SOFTHIER_SDK = ("README.md", "runtime/runtime/include")


def skill(name: str, description: str, when: str, body: str) -> str:
    """A skill page. Trailing blanks are cut from every line, as the repository's pre-commit hooks would."""
    head = ["---", f"name: {name}", f"description: {json.dumps(description)}", f"when: {json.dumps(when)}", "---", ""]
    lines = [*head, *body.rstrip("\n").splitlines()]
    return "\n".join(line.rstrip() for line in lines) + "\n"


def files(tree: pathlib.Path, roots: tuple[str, ...], suffix: str = "") -> list[pathlib.Path]:
    """Every file under ``roots`` (a file or a folder), in path order."""
    found: list[pathlib.Path] = []
    for root in roots:
        path = tree / root
        found += [path] if path.is_file() else sorted(p for p in path.rglob(f"*{suffix}") if p.is_file())
    return found


def verbatim_body(tree: pathlib.Path, title: str, sources: list[pathlib.Path]) -> str:
    out = [f"# {title}", ""]
    for path in sources:
        fence = "markdown" if path.suffix == ".md" else "cpp"
        out += [f"## {path.relative_to(tree)}", "", f"```{fence}", path.read_text().rstrip("\n"), "```", ""]
    return "\n".join(out)


def underline(line: str) -> bool:
    return bool(line) and not set(line) - set("=-*~^#")


def doxygen_only(text: str) -> bool:
    """A docs page whose content is pulled from the headers: no line but titles, their underlines and directives."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    prose = [
        line
        for line, after in zip(lines, [*lines[1:], ""], strict=True)
        if not line.startswith("..") and not underline(line) and not underline(after)
    ]
    return not prose and any(line.startswith(".. doxygen") for line in lines)


def converted(path: pathlib.Path) -> str:
    command = ["pandoc", "--from", "rst", "--to", "gfm", "--wrap", "none", "--lua-filter", str(FILTER), str(path)]
    done = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
    return done.stdout


def doc_sources(tree: pathlib.Path) -> list[pathlib.Path]:
    pages_ = files(tree, tuple(f"{DOCS_ROOT}/{d}" for d in DOCS), ".rst")
    return [tree / GUIDE, *(p for p in pages_ if not doxygen_only(p.read_text()))]


def docs_body(tree: pathlib.Path, sources: list[pathlib.Path]) -> str:
    out = ["# tt-metal v0.63.0 documentation on writing kernels", ""]
    for path in sources:
        text = path.read_text() if path.suffix == ".md" else converted(path)
        out += [f"## Source: {path.relative_to(tree)}", "", text.rstrip("\n"), ""]
    return "\n".join(out)


def tree_commit(tree: pathlib.Path) -> str:
    done = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def digests(tree: pathlib.Path, sources: list[pathlib.Path]) -> dict[str, str]:
    return {str(p.relative_to(tree)): hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sources}


def docs_pages(tree: pathlib.Path) -> tuple[dict[str, str], Json]:
    """The three tensix pages and their manifest."""
    sources = {
        "tt-metal-compute-api": files(tree, COMPUTE_API),
        "tt-metal-dataflow-api": files(tree, DATAFLOW_API),
        "tt-metal-docs": doc_sources(tree),
    }
    bodies = {
        "tt-metal-compute-api": verbatim_body(tree, "tt-metal v0.63.0 compute kernel API", sources["tt-metal-compute-api"]),
        "tt-metal-dataflow-api": verbatim_body(tree, "tt-metal v0.63.0 data-movement API", sources["tt-metal-dataflow-api"]),
        "tt-metal-docs": docs_body(tree, sources["tt-metal-docs"]),
    }  # fmt: skip
    built = {name: skill(name, *TT_PAGES[name], bodies[name]) for name in TT_PAGES}
    version = subprocess.run(["pandoc", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    manifest = {
        "tree_commit": tree_commit(tree),
        "pandoc": version,
        "pages": {
            name: {"bytes": len(built[name].encode()), "sources": digests(tree, sources[name])} for name in built
        },
    }
    return built, manifest


def fetched(source: Source) -> pathlib.Path:
    """``source`` in the download cache, fetched once."""
    path = CACHE / hashlib.sha256(source.url.encode()).hexdigest()[:16] / source.url.rsplit("/", 1)[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(source.url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"})
        with urllib.request.urlopen(request, timeout=600) as response:
            path.write_bytes(response.read())
    return path


def chapter_level(levels: list[int]) -> int | None:
    """The shallowest outline level with more than one entry, or None for a flat document."""
    return next((lv for lv in sorted(set(levels)) if levels.count(lv) > 1), None)


#: Outline chapters that hold no reference text: besides the cover (the document's own title), these.
FRONT_MATTER = frozenset({"contents", "preface", "notices", "disclaimers"})


@dataclass(frozen=True)
class Chapter:
    """One page's part of a source: its title, its first and end PDF page (markdown line), and the outline entries
    under it as ``(depth, title)``, depth 1 the level below the chapter."""

    title: str
    first: int
    end: int
    entries: tuple[tuple[int, str], ...]


def chapters(outline: list[tuple[int, str, int]], end: int, cover: str = "") -> list[Chapter]:
    """The chapters of an outline of ``(level, title, position)``: one per entry at :func:`chapter_level`, front
    matter left out. One chapter of the whole source when it has no such level."""
    level = chapter_level([entry[0] for entry in outline])
    if level is None:
        return [Chapter("", 0, end, ())]
    cuts = [i for i, entry in enumerate(outline) if entry[0] == level and entry[2] >= 0]
    found = []
    for i, stop in zip(cuts, [*cuts[1:], len(outline)], strict=True):
        under = tuple((entry[0] - level, entry[1].strip()) for entry in outline[i + 1 : stop] if entry[0] > level)
        last = outline[stop][2] if stop < len(outline) else end
        found.append(Chapter(outline[i][1].strip(), outline[i][2], last, under))
    return [c for c in found if c.title.lower() not in FRONT_MATTER and c.title != cover.strip()]


def pdf_outline(path: pathlib.Path) -> list[Chapter]:
    import pymupdf  # type: ignore[import-not-found,unused-ignore]

    with pymupdf.open(path) as doc:
        toc = [(lv, title, page - 1) for lv, title, page in doc.get_toc(simple=True)]
        return chapters(toc, doc.page_count, (doc.metadata or {}).get("title") or "")  # a PDF may carry no metadata


#: A fenced code block's opening or closing line (not an inline ```code``` span).
FENCE = re.compile(r"^\s*(```|~~~)[^`]*$")


def md_outline(lines: list[str]) -> list[Chapter]:
    """:func:`chapters` of the markdown headings outside code fences and the YAML front matter."""
    start = lines.index("---", 1) + 1 if lines and lines[0] == "---" else 0
    fenced, heads = False, []
    for i in range(start, len(lines)):
        fenced ^= bool(FENCE.match(lines[i]))
        if not fenced and (m := re.match(r"^(#+) (.+)$", lines[i])):
            heads.append((len(m.group(1)), m.group(2), i))
    return chapters(heads, len(lines))


#: A ligature the PDF's font maps to no character (U+FFFD) inside a word: every one in the packets is "fi" ("vfirst",
#: "field", "specified"). A listing's line-continuation arrow lost the same way is dropped first.
LOST_LIGATURE = re.compile(r"(?<=[A-Za-z])\ufffd|\ufffd(?=[a-z])")
CONTINUATION = re.compile(r"_?\ufffd\u2192_?")
#: Sphinx's marks where a listing or a table breaks across pages (the CUDA guides).
PAGE_BREAK = re.compile(r" ?\((continues on next page|continued from previous page)\)"
                        r"|^(#+ )?(Table \d+ \u2013 continued from previous page|continues on next page) *$", re.MULTILINE)  # fmt: skip
#: pymupdf4llm reads a PDF this many pages at a time, to bound its memory.
BATCH = 50


def show_hidden_text(page: object) -> None:
    """Redraw the invisible text of ``page`` as visible text in place of the paths drawn over it: the RVV spec draws its
    section headings as paths over invisible text, which pymupdf4llm skips."""
    import pymupdf  # type: ignore[import-not-found,unused-ignore]

    assert isinstance(page, pymupdf.Page)
    pdf: Any = page  # pymupdf is optional: CI type-checks without it
    hidden = [(t["bbox"], t["size"], "".join(chr(c[0]) for c in t["chars"])) for t in pdf.get_texttrace()
              if t["opacity"] == 0]  # fmt: skip
    for hide in hidden:
        pdf.add_redact_annot(hide[0])
    pdf.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED)
    for bbox, size, text in hidden:
        # the built-in font holds Latin-1 only: the lost ligature and the typographic apostrophe spelled out
        pdf.insert_text((bbox[0], bbox[3] - 2), LOST_LIGATURE.sub("fi", text).replace("\u2019", "'"), fontsize=size,
                        fontname="helv")  # fmt: skip


def chapter_pages(chapter: Chapter) -> range:
    return range(chapter.first, max(chapter.end, chapter.first + 1))


def masked(text: str) -> str:
    return re.sub(r"\d+", "#", " ".join(text.split()))


def boxes(chunk: dict[str, Any], classes: tuple[str, ...]) -> list[tuple[int, int, str]]:
    """``(start, end, text with digits masked)`` of each box of a pymupdf4llm page chunk of one of ``classes``."""
    return [(b["pos"][0], b["pos"][1], masked(chunk["text"][b["pos"][0] : b["pos"][1]])) for b in chunk["page_boxes"]
            if b["class"] in classes]  # fmt: skip


def without_running(chunks: list[dict[str, Any]]) -> list[str]:
    """Each chunk's markdown without the running headers and footers: the text of a header (footer) box that recurs,
    digits masked, in the header (footer) of three pages or more, and a page's last box of text (before its footers) holding a footer text. A
    header box that does not recur as a header stays: an instruction heading atop a page, though its name runs in the
    footer."""
    kinds = ("page-header", "page-footer")
    counts = {
        kind: Counter(key for chunk in chunks for key in {box[2] for box in boxes(chunk, (kind,))}) for kind in kinds
    }
    texts = []
    for chunk in chunks:
        text = chunk["text"]
        found = [(*box, kind) for kind in kinds for box in boxes(chunk, (kind,))]
        # a footer the layout model took for text stands last on its page
        last = max((b["pos"][0] for b in chunk["page_boxes"] if b["class"] not in kinds), default=-1)
        found += [(*box, "page-footer") for box in boxes(chunk, ("text",)) if box[0] == last]
        for start, end, key, kind in sorted(found, reverse=True):
            text = text[:start] + text[end:] if counts[kind][key] >= 3 else text
        texts.append(text)
    return texts


def pdf_markdown(path: pathlib.Path, outline: list[Chapter]) -> dict[int, str]:
    """Each page of the chapters of the PDF at ``path`` as markdown, without its running headers and footers."""
    import pymupdf  # type: ignore[import-not-found,unused-ignore]
    import pymupdf4llm  # type: ignore[import-not-found,unused-ignore]

    with pymupdf.open(path) as doc:
        pages = sorted({number for chapter in outline for number in chapter_pages(chapter)})
        for number in pages:
            show_hidden_text(doc[number])
        # page_chunks=True gives one dict per page
        chunks = [cast(dict[str, Any], chunk) for i in range(0, len(pages), BATCH)
                  for chunk in pymupdf4llm.to_markdown(doc, pages=pages[i : i + BATCH], page_chunks=True,
                                                       show_progress=False)]  # fmt: skip
    texts = [
        LOST_LIGATURE.sub("fi", PAGE_BREAK.sub("", CONTINUATION.sub("", t)).replace("\u2215", "/"))
        for t in without_running(chunks)
    ]
    return dict(zip(pages, texts, strict=True))


def slug(title: str) -> str:
    return "-".join(re.findall(r"[a-z0-9]+", title.lower()))[:40].strip("-") or "all"


@dataclass(frozen=True)
class Part:
    """One page of an ISA packet: its name, what it holds, the chapter, and the source file it comes from."""

    name: str
    what: str
    chapter: Chapter
    path: pathlib.Path


def isa_parts(packet: str) -> list[Part]:
    """The pages of ``packet`` (:data:`ISA`) its downloaded sources split into, in order."""
    parts: list[Part] = []
    for source in ISA[packet][1]:
        path = fetched(source)
        outline = pdf_outline(path) if path.suffix == ".pdf" else md_outline(path.read_text().splitlines())
        for chapter in outline:
            name = f"docs-md-{packet}-{len(parts) + 1:02d}-{slug(chapter.title)}"
            parts.append(
                Part(name, f"{source.title}: {chapter.title}" if chapter.title else source.title, chapter, path)
            )
    return parts


def part_body(part: Part, pdf: dict[int, str]) -> str:
    """The markdown of ``part``. ``pdf``: the pages of its PDF source (:func:`pdf_markdown`)."""
    if part.path.suffix == ".pdf":
        return "\n".join(pdf[number] for number in chapter_pages(part.chapter))
    return "\n".join(part.path.read_text().splitlines()[part.chapter.first : part.chapter.end])


def isa_pages(packet: str, tree: pathlib.Path | None) -> tuple[dict[str, str], Json]:
    """The pages of ``packet`` (:data:`ISA`) and their manifest."""
    targets, sources = ISA[packet]
    parts = isa_parts(packet)
    pdfs = {path: pdf_markdown(path, [p.chapter for p in parts if p.path == path])
            for path in {p.path for p in parts if p.path.suffix == ".pdf"}}  # fmt: skip
    built = {
        part.name: skill(part.name, f"{part.what} (vendor documentation for {targets}).",
                         f"you need {part.what} while writing a kernel for {targets}.", part_body(part, pdfs.get(part.path, {})))
        for part in parts
    }  # fmt: skip
    manifest: Json = {"sources": {s.url: hashlib.sha256(fetched(s).read_bytes()).hexdigest() for s in sources}}
    if packet == "softhier":
        if tree is None:
            raise SystemExit("softhier: pass the softhier-sdk tree")
        sdk = files(tree, SOFTHIER_SDK)
        name = f"docs-md-softhier-{len(built) + 1:02d}-softhier-sdk"
        built[name] = skill(name, "softhier-sdk's README.md and runtime headers, verbatim (vendor documentation for "
                            "SoftHier v1).", "before writing a SoftHier kernel or calling a flex_* runtime function.",
                            verbatim_body(tree, "softhier-sdk", sdk))  # fmt: skip
        manifest["tree_commit"] = tree_commit(tree)
        manifest["tree_sources"] = digests(tree, sdk)
    manifest["pages"] = {name: len(text.encode()) for name, text in built.items()}
    return built, manifest


#: The generated block of plugin.yaml, entries of its ``packets`` mapping.
BEGIN = "  # BEGIN docs-md packets: written by `python -m alloy.hb_plugin.pages`, from the pages on disk\n"
END = "  # END docs-md packets\n"
#: Every docs-md packet exposes the same build_check verifier as tool (alloy-isa).
DOCS_MD_TOOLS = "    tools: [build_check]\n"
#: An index line is cut after this many characters, the rest continued on the next line.
INDEX_WIDTH = 200
#: An outline-less PDF's own numbered section headings (the RVV spec's "## 3.4.2. Vector Register Grouping").
NUMBERED = re.compile(r"^#+ ((\d+\.)+\d*) ?(.+)$")


def index_page_name(packet: str) -> str:
    """The index page of ``packet``."""
    return f"docs-md-{packet}-00-index"


def packet_targets(packet: str) -> str:
    return "Tenstorrent Tensix (tt-metal v0.63.0)" if packet == "tensix" else ISA[packet][0]


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def heads(line: str, key: str) -> bool:
    """Whether ``line`` is a heading (or a line of its own, not a table row such as a printed contents) that names the
    outline entry normalized to ``key``."""
    text, start = norm(line), line.lstrip()
    short = len(text) <= len(key) + 12 and not start.startswith("|")
    return bool(key) and key in text and (start.startswith(("#", "**")) or short)


def located(lines: list[str], entries: tuple[tuple[int, str], ...]) -> list[tuple[int, int, str]]:
    """``(line, depth, title)`` of each outline entry found in ``lines``, in order, each after the last. 1-based."""
    found, at = [], 0
    for depth, title in entries:
        key = norm(title)
        hit = next((i for i in range(at, len(lines)) if heads(lines[i], key)), None)
        if hit is not None:
            found.append((hit + 1, depth, " ".join(title.split())))
            at = hit + 1
    return found


def numbered(lines: list[str]) -> tuple[tuple[int, str], ...]:
    """The numbered section headings of an outline-less page, two levels deep."""
    hits = [m for line in lines if (m := NUMBERED.match(line))]
    return tuple((m.group(1).count("."), f"{m.group(1)} {m.group(3).strip()}") for m in hits
                 if m.group(1).count(".") <= 2)  # fmt: skip


def page_entries(packet: str) -> list[tuple[str, tuple[tuple[int, str], ...]]]:
    """Each page of ``packet`` and its outline: the source's outline entries, an outline-less page's numbered headings,
    and a verbatim page's files (docs_manifest.json)."""
    manifest = json.loads(MANIFEST.read_text())["packets"][packet]
    if packet == "tensix":
        return [(name, tuple((1, path) for path in manifest["pages"][name]["sources"])) for name in TT_PAGES]
    pages = [(p.name, p.chapter.entries) for p in isa_parts(packet)]
    pages = [(name, entries or numbered(read_lines(name))) for name, entries in pages]
    if packet == "softhier":
        sdk = f"docs-md-softhier-{len(pages) + 1:02d}-softhier-sdk"
        pages.append((sdk, tuple((1, path) for path in manifest["tree_sources"])))
    return pages


def read_lines(name: str, skills_dir: pathlib.Path = SKILLS) -> list[str]:
    return (skills_dir / name / "SKILL.md").read_text(encoding="utf-8").splitlines()


def wrapped(head: str, items: list[str]) -> list[str]:
    """``head`` and then ``items`` joined by "; ", cut into lines of :data:`INDEX_WIDTH`."""
    out = [head + (": " if items and head else "")]
    for n, item in enumerate(items):
        piece = item + ("; " if n + 1 < len(items) else "")
        if len(out[-1]) + len(piece) > INDEX_WIDTH:
            out.append("    ")
        out[-1] += piece
    return [line.rstrip() for line in out]


def page_index(name: str, lines: list[str], entries: tuple[tuple[int, str], ...]) -> list[str]:
    """One page's index: its name and size, then one line per top entry with its sub-entries."""
    out = [f"## {name} ({len(lines)} lines)"]
    groups: list[tuple[str, list[str]]] = []
    for line, depth, title in located(lines, entries):
        if depth == 1 or not groups:
            groups.append((f"- L{line} {title}", []))
        elif depth == 2:
            groups[-1][1].append(f"L{line} {title}")
    for head, items in groups:
        out += wrapped(head, items)
    return [*out, ""]


def section_index(packet: str, skills_dir: pathlib.Path = SKILLS) -> str:
    """The index page of ``packet``: each page's name, length and sections with their line numbers."""
    targets = packet_targets(packet)
    pages = page_entries(packet)
    body = [
        "<!-- Copyright 2026 ETH Zurich and the Alloy authors. SPDX-License-Identifier: GPL-3.0-or-later -->",
        "",
        f"# {targets} documentation: index",
        "",
        f"The {len(pages)} pages below are the vendor documentation for {targets}, one chapter each. A page is the skill",
        "of its name: the benchmark stages it as `skills/<name>.md`, a docs tree holds it as `<name>/SKILL.md`; both",
        "are the same text, so `L<n>` is line n of either (`docs read <name>/SKILL.md FROM TO`, or a read from that line).",
        "Each line is a section and the sections under it.",
        "",
    ]
    for name, entries in pages:
        body += page_index(name, read_lines(name, skills_dir), entries)
    name = index_page_name(packet)
    return skill(name, f"The index of the {targets} vendor documentation: each page's sections and their line numbers.",
                 f"you look for a section of the {targets} documentation, before reading a page.", "\n".join(body))  # fmt: skip


def write_index_pages(packets: tuple[str, ...] = ("tensix", *ISA)) -> list[pathlib.Path]:
    """Write the index page of each packet."""
    written = []
    for packet in packets:
        path = SKILLS / index_page_name(packet) / "SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(section_index(packet))
        written.append(path)
    return written


def packets_block(skills_dir: pathlib.Path = SKILLS) -> str:
    pages = sorted(p.parent.name for p in skills_dir.glob("docs-md-*/SKILL.md"))
    out = [BEGIN]
    tensix_index = index_page_name("tensix")
    tensix_skills = ([tensix_index] if tensix_index in pages else []) + list(TT_PAGES)
    out += [
        '  docs-md-tensix:\n    name: "Docs (tensix)"\n',
        f"    skills: {json.dumps(tensix_skills)}\n",
        f"{DOCS_MD_TOOLS}\n",
    ]
    for packet, isa in ISA.items():
        targets = isa[0]
        mine = [p for p in pages if p.startswith(f"docs-md-{packet}-")]
        listed = "".join(f'      - "{p}"\n' for p in mine)
        out += [f'  docs-md-{packet}:\n    name: "Docs ({targets})"\n    skills:\n{listed}{DOCS_MD_TOOLS}\n']
    return "".join(out).rstrip("\n") + "\n" + END


def write_packets() -> None:
    text = PLUGIN.read_text()
    head, sep_begin, rest = text.partition(BEGIN)
    sep_end, tail = rest.partition(END)[1:]
    if not sep_begin or not sep_end:
        raise ValueError(f"{PLUGIN}: missing BEGIN/END docs-md packets markers")
    PLUGIN.write_text(head + packets_block() + tail)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m alloy.hb_plugin.pages", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    parser.add_argument("packet", choices=["index", "tensix", *ISA])
    parser.add_argument("tree", type=pathlib.Path, nargs="?", help="tensix: a tt-metal tree; softhier: softhier-sdk")
    args = parser.parse_args(argv)
    if args.packet == "index":
        for path in write_index_pages():
            print(f"{path}: {len(path.read_bytes())} bytes")
        return 0
    if args.packet == "tensix":
        if args.tree is None:
            parser.error("tensix: pass the tt-metal tree")
        built, entry = docs_pages(args.tree)
    else:
        built, entry = isa_pages(args.packet, args.tree)
        for stale in SKILLS.glob(f"docs-md-{args.packet}-*/SKILL.md"):
            stale.unlink()
            stale.parent.rmdir()
    for name, text in built.items():
        path = SKILLS / name / "SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"{path}: {len(text.encode())} bytes")
    manifest = json.loads(MANIFEST.read_text())
    manifest["rule"] = RULE
    manifest.setdefault("packets", {})[args.packet] = entry
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    write_index_pages((args.packet,))
    write_packets()
    return 0


if __name__ == "__main__":
    sys.exit(main())
