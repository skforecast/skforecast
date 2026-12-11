"""
MkDocs hook that keeps the HTML of each page under what search engines read.

Googlebot only fetches the first 2 MB of an HTML file when it crawls for Google
Search (https://developers.google.com/search/docs/crawling-indexing/googlebot):
what comes after is not indexed. mkdocs-jupyter writes the figures of a
notebook inside the page, as `<img src="data:image/png;base64,...">`, so a
guide with a dozen figures weighs more than that and loses the text of its last
sections. An image written inside the page cannot appear in image search
either, and it is downloaded again with every visit.

This hook does two things on every build:

- `on_post_page` writes each of those images to a file in
  `assets/notebook-images/` of the built site and points the `<img>` to it. The
  file is named after the page and the hash of its content
  (`backtesting-1f0c9a52e3b7.png`), so its URL only changes when the figure
  does. The tag also gets `loading="lazy"` and, for PNG files, the `width` and
  `height` of the image, so the page does not move while the figures load. The
  notebooks are not modified. It warns if a page keeps an image inside its
  HTML, which means that the hook no longer recognizes how they are written.
- `on_post_build` warns about the pages that are still over `WARN_BYTES`, with
  their size. What makes such a page heavy is no longer its images: look for
  the outputs of a notebook written as inline scripts (Plotly figures) or as
  large HTML tables, or for an API page with many objects. The pages of
  `NOT_REPORTED` are left out: each one says why its weight is accepted.

Registered in `mkdocs.yml` as:

    hooks:
      - tools/docs/hooks/page_weight.py
"""

import base64
import binascii
import hashlib
import logging
import posixpath
import re
import struct
from pathlib import Path

logger = logging.getLogger("mkdocs.hooks.page_weight")

# Folder of the built site where the images are written.
IMAGE_DIR = "assets/notebook-images"

# Size of an HTML file that Googlebot fetches, and the size from which a page
# is reported: 90% of the limit, to see it coming before it is crossed.
LIMIT_BYTES = 2 * 1024 * 1024
WARN_BYTES = int(0.9 * LIMIT_BYTES)

# Pages over `WARN_BYTES` that are not reported, by their path in the built
# site, with the reason. They are still published and indexed up to the limit.
NOT_REPORTED = {
    # Its weight is the data of six interactive Plotly figures. The page is
    # used mainly by the maintainers, so indexing all its text matters little.
    "faq/skforecast-benchmark.html",
}

EXTENSIONS = {"png": "png", "jpeg": "jpg", "gif": "gif"}

INLINE_IMAGE = re.compile(
    r'<img\b(?P<before>[^>]*?)\ssrc="data:image/(?P<type>png|jpeg|gif);base64,'
    r'(?P<data>[^"]+)"(?P<after>[^>]*)>'
)
# Any image still written inside the page after the replacement: another
# format, other quotes or a new order of the attributes.
LEFT_INLINE = re.compile(r"""<img\b[^>]*\ssrc=["']?data:image/""")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_size(content):
    """Width and height of a PNG file, or None if its header is not valid."""
    if content[:8] != PNG_SIGNATURE or content[12:16] != b"IHDR":
        return None

    return struct.unpack(">II", content[16:24])


def on_post_page(output, *, page, config):
    image_dir = Path(config["site_dir"]) / IMAGE_DIR
    page_dir = posixpath.dirname(page.file.dest_uri)
    stem = Path(page.file.dest_uri).stem

    def to_file(match):
        try:
            content = base64.b64decode(match["data"], validate=False)
        except (binascii.Error, ValueError):
            return match[0]

        digest = hashlib.sha256(content).hexdigest()[:12]
        name = f"{stem}-{digest}.{EXTENSIONS[match['type']]}"
        image_dir.mkdir(parents=True, exist_ok=True)
        (image_dir / name).write_bytes(content)

        url = posixpath.relpath(posixpath.join(IMAGE_DIR, name), page_dir or ".")
        attributes = match["before"] + match["after"]
        extra = ""
        size = _png_size(content) if match["type"] == "png" else None
        if size and "width=" not in attributes and "height=" not in attributes:
            extra += f' width="{size[0]}" height="{size[1]}"'
        if "loading=" not in attributes:
            extra += ' loading="lazy"'

        return f'<img{match["before"]} src="{url}"{extra}{match["after"]}>'

    output = INLINE_IMAGE.sub(to_file, output)
    left = len(LEFT_INLINE.findall(output))
    if left:
        logger.warning(
            "page_weight: '%s' still has %d image(s) written inside its HTML, in a "
            "form that this hook does not recognize (mkdocs-jupyter may have "
            "changed its output). See tools/docs/hooks/page_weight.py",
            page.file.src_uri,
            left,
        )

    return output


def on_post_build(config):
    site_dir = Path(config["site_dir"])
    for path in sorted(site_dir.rglob("*.html")):
        name = path.relative_to(site_dir).as_posix()
        size = path.stat().st_size
        if size > WARN_BYTES and name not in NOT_REPORTED:
            logger.warning(
                "page_weight: '%s' weighs %.2f MB. Googlebot only reads the first "
                "%.0f MB of a page, so the text after that point is not indexed. "
                "See tools/docs/hooks/page_weight.py",
                name,
                size / 1024**2,
                LIMIT_BYTES / 1024**2,
            )
