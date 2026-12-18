# epub2mobi.py

`epub2mobi.py` converts EPUB books to MOBI for older Kindle devices. It is a single Python script with no external dependencies and no internet connection required.

Download the script, run it, and bring your books to your Kindle.

## Download and use

Requires **Python 3.9+**. No Python packages or external converters to install.

Download the script.

```bash
curl -fL https://raw.githubusercontent.com/hyle/epub2mobi/main/epub2mobi.py -o epub2mobi.py
```

### Basic usage

Run the script with the path to your EPUB.

```bash
python3 epub2mobi.py my_book.epub
```

This creates `my_book.mobi` next to `my_book.epub`. To transfer it manually, connect your Kindle over USB and copy the MOBI to its `documents` folder.

### Advanced usage

**Choose an output path** with `-o` or `--output`.

```bash
python3 epub2mobi.py my_book.epub -o converted.mobi
```

**Copy the MOBI to a connected Kindle over USB** with `--deploy`.

```bash
python3 epub2mobi.py my_book.epub --deploy
```

Automatic deployment copies only when exactly one Kindle matches. On Windows, the drive must contain both `documents` and `system` directories. On macOS and Linux, a mount named exactly `Kindle` (case-insensitive) also qualifies with just `documents`. If no Kindle matches, conversion succeeds with a warning. Multiple matches produce an error before copying, and the local MOBI remains available for manual transfer. Duplicate paths and symlink aliases count as one match.

**See which resources were omitted and why** with `--report-omissions`.

```bash
python3 epub2mobi.py my_book.epub --report-omissions
```

Options can be combined. Use `--help` for the CLI reference.

## Why MOBI?

MOBI provides the essentials for reflowable books: text, chapter navigation, linked notes, basic formatting, and images. Advanced typography, embedded fonts, and fixed layouts are outside the converter's scope; the emphasis is on preserving readable content and navigation.

## What it preserves

- EPUB reading order, linked notes, and readable XHTML manifest fallbacks.
- Nested EPUB3 nav or NCX tables of contents, chapter fragments, and internal links.
- Headings, scene breaks, bold, italic, underline, superscript, and subscript.
- Basic alignment and paragraph indentation through a small CSS subset.
- Simple tables; nested tables and cells spanning rows or columns are flattened while retaining text.
- Referenced local JPEG, PNG, and GIF images, plus declared raster covers.
- Title, author credits, and language metadata.

Output uses PalmDOC compression and targets **MOBI**. Advanced CSS, fixed layout, JavaScript, embedded fonts, SVG, audio, video, and AZW3/KF8 output are unsupported. Remote resources are never downloaded.

PalmDOC compression uses a heuristic match search to favor conversion speed. Compared with exhaustive matching, it can produce larger MOBI files and different compressed bytes while preserving the generated HTML after decompression. Conversion time and file size depend on the book's content.

Missing, empty, or unsupported media are skipped and reported. Raster images with mismatched signatures are also omitted. When an image cannot be embedded, nonblank `alt` text is retained as escaped inline text with supported formatting. Missing, empty, or whitespace-only alternatives add no text; embedded images do not duplicate their alternatives, and hidden images remain hidden. Conversion shows a resource omission count; `--report-omissions` adds resource paths, source documents, and reasons, including remote manifest resources such as stylesheets and documents. CSS background assets are not inspected.

## Navigation and metadata

OPF and NCX parsing prefers standard namespaced sections and fields, accepts unnamespaced compatibility elements, and ignores foreign lookalikes.

EPUB3 navigation is preferred. A more complete NCX can replace an incomplete nav; this recovery comparison ignores grouping headings and counts duplicate sibling destinations once, using the nearest retained ancestor for children of skipped or duplicate entries. Displayed aliases and groups do not inflate recovery coverage. A spine-based TOC is generated only when no authored destinations resolve. Unresolved destinations produce warnings while valid entries and their hierarchy remain. Children of skipped entries attach to the nearest retained ancestor.

Navigation labels retain text alternatives from embedded content: nonblank `alt` takes precedence over `title`, SVG can supply its own `<title>`, and `object`, `canvas`, `audio`, and `video` can supply fallback child text when no usable alternative exists. The enclosing link or grouping span's `title` is used when no label text remains, or replaces a partial label when embedded content has no usable alternative or fallback. Explicit `<br>` breaks become spaces, preserving word boundaries in both the logical and in-book TOCs. Navigation images are not loaded just to extract labels. Unlinked grouping headings use their first retained descendant's destination; groups without a retained destination are skipped. Authored aliases retain their labels and child branches even when they share a destination.

Duplicate sibling TOC labels receive numeric suffixes in TOC order, skipping suffixes that would collide with authored sibling labels. Identical labels under different parents are kept independently. Destinations and hierarchy are unchanged.

Logical MOBI navigation is written even for a single TOC entry. Books with multiple entries also get a linked TOC at the end, with a guide link for readers that use it for navigation. If a child destination precedes its parent in the converted text, the logical TOC is flattened with one warning; destinations, entry order, and the nested in-book TOC are retained. If the logical MOBI TOC exceeds its supported record size, it is omitted with a warning and the in-book TOC remains for books with multiple entries.

An unambiguous EPUB3 `bodymatter` landmark supplies the MOBI start-reading hint (EXTH 116); an EPUB2 guide reference with `type="text"` is used if no usable landmark resolves. Document and fragment destinations follow the same paths and fallback aliases as internal navigation. Repeated references to the same retained anchor are accepted; distinct destinations within one source are ambiguous. Invalid, external, missing, or ambiguous starts produce warnings without blocking conversion. Unresolved fragments are not repaired to chapter beginnings. With no usable authored start, no hint is added; content order is unchanged. Readers may ignore the hint or use a saved reading position.

External links allow only `http`, `https`, and `mailto` after resolving the document's base URL. Other schemes, including `javascript`, `data`, and `file`, lose their `href` while retaining text, formatting, and anchor targets. URI whitespace is normalized before resolution. Links beginning with `//host/` inherit an HTTP(S) base scheme, or become HTTPS when no scheme is present.

The first nonempty Dublin Core title is used. Creator order is preserved, with names joined by `; `. Known EPUB2/EPUB3 MARC roles select authors and creators without a recognized role. Unknown roles retain their credits; if all creators have recognized non-author roles, all are retained with a warning. The recognized role list is bundled.

The first nonempty language sets the MOBI locale. Recognized regions are retained; unmapped variants fall back to the primary language with a warning. Missing or unknown languages use a neutral locale, with a warning for unknown values.

The converter uses the package’s designated identifier or the first nonempty Dublin Core identifier. If both are missing, it derives a stable identifier from the sorted ZIP member names, uncompressed sizes, and checksums. Renaming the EPUB or changing its compression preserves that identifier.

The MOBI header declares Windows-1252. Body characters outside that encoding use numeric character references; title and author metadata replace unrepresentable characters with `?` and produce a warning. Logical TOC labels are stored separately as UTF-8, declared as codepage `65001` in the navigation index. Generated HTML omits a redundant charset declaration so readers can reserialize decoded text without retaining a conflicting encoding hint.

## Supported formatting

Styles come from XHTML `<style>` blocks, local UTF-8 stylesheets (an optional BOM is accepted), and inline `style` attributes. Selectors support ASCII element names (`p`), class names (`.italic`), an element with one class (`p.italic`), IDs (`#intro`), and an element with one ID (`p#intro`). Element names are case-insensitive; class names and IDs are case-sensitive. Selector names use the supported ASCII identifier syntax; CSS escapes are unsupported. Comma-separated lists work when every selector is supported.

| Property | Supported values |
| --- | --- |
| `font-style` | `normal`, `italic`, `oblique` (rendered as italic) |
| `font-weight` | `normal`, `bold`, `100`–`900` (600 and above render as bold) |
| `text-align` | `left`, `right`, `center`, `justify` |
| `text-indent` | `0`, nonnegative lengths in `em` or `pt` |
| `display` | `none` suppresses reading content; recognized ordinary display values reset it without emulating layout |

For supported properties, `!important` declarations take precedence over normal declarations. Within the same importance level, precedence is **inline style > element#id rule > #id rule > element.class rule > class rule > element rule**, separately for each property; later declarations win ties in document order. Text properties inherit; explicit `inherit` is supported. Semantic tags supply defaults that CSS can override, including resets to normal weight or style. Headings and table headers may become ordinary paragraphs or cells to allow those resets.

An element with a `hidden` attribute (regardless of its value), supported `display:none`, or a hidden ancestor is excluded from reading content. Hidden inline images are not loaded; hidden fragments cannot supply TOC or reading-start destinations. Text outside a hidden subtree is retained. `display` does not inherit unless requested with `inherit`; `initial` and `unset` reset it. A child cannot undo an ancestor's hiddenness. Hidden navigation metadata remains available, and a declared cover is handled independently.

Recognized `align` attributes (`left`, `right`, `center`, `justify`) provide local alignment hints that authored CSS can override. Common class/ID hints and valid inline auto margins provide alignment when no computed alignment applies. Other compound selectors (such as `.a.b`, `p.a.b`, or `p#intro.note`), descendant and pseudo selectors, other properties, and at-rule blocks such as `@import` and `@media` are skipped. Style blocks and linked stylesheets accept absent or empty `media`, `all`, and plain `screen` (case-insensitive). Other media values, including `print`, media lists, and media queries, are skipped. Alternate or disabled stylesheets are skipped. Missing, remote, or non-UTF-8 stylesheets are reported.

`float` is inspected only to repair detached text drop caps. A left-floating initial can join the immediately following paragraph when its continuation starts with a lowercase or uncased letter and the structure makes the join unambiguous. Formatting, accents, and link targets are preserved; the initial becomes ordinary inline text. Explicit spaces at the join, including nonbreaking spaces, prevent joining; XML newline indentation may be removed when joining is safe. Image initials and CSS-generated letters are not reconstructed, and general float layout is unsupported.

Ordered lists with `start`, `reversed`, or `type`, or items with `value` or `type`, use explicit labels in indented blocks. This preserves numbering without depending on legacy readers' support for those attributes. Ordinary lists keep native markup. Only retained direct items count; hidden items neither advance nor reset the sequence. Decimal, letter (`a`/`A`), and Roman (`i`/`I`) labels are supported. Letters for nonpositive numbers and Roman labels outside 1–3999 fall back to decimal. Invalid numbering attributes, including integers exceeding 64 digits, are ignored with one warning per affected list. CSS counters and `list-style-type` remain unsupported.

Inline raster images and covers must be declared local JPEG, PNG, or GIF resources with signatures matching their declared media types. This is a header check, not full image validation; pixels are not decoded. EPUB3 `cover-image` takes precedence over EPUB2 cover metadata. Image data are copied without resizing or thumbnail generation; no cover page is inserted.

## Input and output handling

Relative links and media honor the first XHTML `base` with an `href`, including URL-encoded paths. Parent references within the EPUB are allowed; traversal above the archive root is rejected, including encoded and backslash forms. Invalid required package or spine paths stop conversion; invalid optional links and resources are skipped and reported. Repeated spine documents retain independent formatting and self-links; links from other documents to a shared path target its first occurrence. Repeated source IDs keep all text and target the first retained occurrence, emitting each generated anchor once.

Relative references under opaque or unsupported base schemes are skipped instead of being interpreted as archive-local paths. Absolute `http`, `https`, and `mailto` links remain available. Flattened sections, definition lists, and complex tables use supported block elements to retain visible boundaries. Alignment and indentation also apply to direct body text and inline-only body content.

Duplicate manifest IDs and declarations resolving to the same local resource path are rejected; queries and fragments do not distinguish local resources. Shared fallback targets and repeated spine references are supported. ZIP member names are checked without repairing paths: controls, absolute paths, backslashes, empty or dot segments, exact duplicates, and file/directory conflicts are rejected. Names differing only by case or Unicode canonical normalization produce one warning per archive; exact names remain distinct for lookup.

Fragment links, navigation entries, and reading starts target the first visible matching `id`. A legacy `<a name="…">` supplies the destination only when a matching ID is absent.

Fallback relationships are checked only when needed to select spine content. Broken unused chains do not block conversion, and readable local XHTML is accepted even if its unused fallback is broken. Missing targets or cycles stop conversion when encountered while selecting a chapter.

XHTML is parsed as XML, preserving namespaces, CDATA, and empty elements. Standard XHTML entities in documents declaring an external DTD are resolved locally in text and attributes. Malformed XML, unknown entities, custom entity declarations, and processing-limit violations are rejected. No external DTD is fetched.

Conversion and USB deployment write to a temporary file beside the destination, then replace it atomically after flushing and closing. Failed writes preserve existing output; temporary files are cleaned up. Existing permissions and symlink targets are preserved; new files use private temporary-file permissions. The output path cannot resolve to the input EPUB.

Expected input, conversion, archive, and file errors return a nonzero CLI status with a concise message. Unexpected programming errors retain their traceback. If deployment fails, the completed local MOBI remains available; if no Kindle is detected, conversion succeeds with a warning. Library callers can catch `ConversionError` (a `ValueError` subclass); filesystem and ZIP validation errors retain their standard types.

If no reading text or supported inline images survive conversion, a warning is emitted without blocking output. Image alternatives count as reading text; generated anchors, list numbers, TOC labels, and cover records alone do not.

## Resource limits

Size and processing limits keep malformed or unusually large books from consuming excessive resources. Exceeding a processing budget stops conversion, including during optional TOC processing. These limits do not impose a wall-clock timeout.

<details>
<summary>Default limits and accounting</summary>

| Resource | Limit |
| --- | --- |
| Archive file | 512 MiB |
| ZIP central directory | 16 MiB |
| ZIP entries | 10,000, including unused and duplicate entries |
| ZIP member path depth / total components | 256 / 100,000, counting implicit directories and repeated prefixes per member |
| Total declared uncompressed ZIP data | 1 GiB |
| Unique physical members read | 256 MiB combined |
| Archive read work | 512 MiB of declared compressed + uncompressed bytes, plus one output-probe byte per DEFLATE read |
| XML / spine XHTML document | 8 MiB / 16 MiB |
| XML structure per document | 100,000 elements, 200,000 attributes, depth 256 (root depth zero) |
| XML attribute names and values | 65,536 characters each; namespace declarations count as attributes |
| Manifest / spine / each navigation document | 10,000 entries each, counting raw declarations before validation or filtering |
| Resolved manifest paths | 16 Mi characters of canonical local paths, including repeated OPF directory prefixes |
| Spine processing | 64 MiB of source data and 1,000,000 elements, counting every occurrence |
| Spine fallback processing | 1,000,000 traversed entries and 64 Mi characters of canonical alias paths, counting every occurrence, including cached resolutions |
| Image or cover | 64 MiB each |
| Style block or stylesheet | 1 MiB, 10,000 top-level rules, 50,000 selectors |
| Combined style blocks and linked stylesheets per document | 4 MiB of source data, 50,000 supported selector entries |
| CSS processing across the book | 256 MiB of source data, 5,000,000 supported selector entries |
| Linked stylesheet cache | 50,000 supported selector entries |
| Generated HTML | 64 MiB in MOBI encoding, including character references, link positions, and the footer TOC |

Only stored and DEFLATE ZIP entries are accepted. Archive size, central-directory bytes, and actual entry count are checked before `ZipFile` loads directory metadata; entry counting does not trust the totals declared in ZIP end records. Compression methods and total declared content are checked before member reads. ZIP64 end records, archive comments, and ZIP prefixes remain supported.

Unique-member accounting survives cache eviction. Read work charges failed reads and rereads; cache hits are free. Spine and CSS processing count repeated references even when cached. Each resource use still enforces its size limit.

DEFLATE output is bounded at the decoder before the ZIP reader can truncate it to a forged declaration. Understated sizes are rejected; overstated sizes remain accepted when the actual stream and CRC are valid. Python ZIP readers without the required per-stream decoder hook fail safely. Archive path limits are checked before building directory indexes, including their Unicode-normalized lookup nodes.

XML structure is checked before tree construction, including locally resolved XHTML attributes. The combined length of namespace-expanded element and attribute names is bounded by the document's XML byte limit. HTML is checked during emission and before compression.

Resolved manifest paths are checked before adding each path to the lookup map, bounding expansion of shared directory prefixes independently of source XML size. External and invalid optional references add no paths to this map.

The byte cache holds at most 8 MiB and 128 entries. A separate parsed XML/XHTML cache holds at most 8 MiB of source data, 65,536 elements, and 128 entries. Larger documents within the conversion limits are processed without caching. Cached spine trees are copied before editing.

Repeated spine references share immutable fallback resolutions while retaining independent document trees. Fallback steps and alias characters are checked before retaining expanded paths or loading the next spine document; overlapping chains share the same book-wide processing limits. Fallback aliases share each document's fragment map, avoiding a separate set of fragment entries for every alias.

NCX fallback labels are indexed by path, preserving the first matching label in authored NCX order. Internal-link alias membership uses a set, avoiding repeated linear searches through fallback chains.

</details>

## License

MIT License.
