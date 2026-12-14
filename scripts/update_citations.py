"""Sync README BibTeX blocks from CITATION.cff.

Install the only dependency with: python -m pip install PyYAML==6.0.2
Run this script from any directory; add --check to detect stale citations.
"""

import argparse
from pathlib import Path
import re
import sys
import unicodedata

try:
    import yaml
except ImportError:
    raise SystemExit("Install PyYAML first: python -m pip install PyYAML==6.0.2")


ROOT = Path(__file__).resolve().parents[1]
READMES = ("README.md", "README_zh-CN.md")
BEGIN = "<!-- BEGIN AUTO-GENERATED CITATION -->"
END = "<!-- END AUTO-GENERATED CITATION -->"


def bibtex_text(value):
    """Escape plain CFF text for a braced BibTeX field."""
    replacements = {
        "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}",
        "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    }
    return " ".join(str(value).split()).translate(str.maketrans(replacements))


def render_bibtex(document):
    """Use preferred-citation only, including optional published-paper metadata."""
    if not isinstance(document, dict):
        raise ValueError("CITATION.cff must contain a mapping")
    citation = document.get("preferred-citation")
    if not isinstance(citation, dict) or citation.get("type") != "article":
        raise ValueError("preferred-citation must describe an article")
    for field in ("title", "journal", "year", "authors"):
        if not citation.get(field):
            raise ValueError("preferred-citation is missing: " + field)
    if not isinstance(citation["authors"], list):
        raise ValueError("preferred-citation.authors must be a list")

    authors = []
    for author in citation["authors"]:
        if not isinstance(author, dict):
            raise ValueError("Each author must be a mapping")
        if author.get("family-names"):
            name = bibtex_text(author["family-names"])
            if author.get("given-names"):
                name += ", " + bibtex_text(author["given-names"])
        elif author.get("name"):
            name = "{" + bibtex_text(author["name"]) + "}"
        else:
            raise ValueError("Each author needs family-names or name")
        authors.append(name)

    year = str(citation["year"])
    if not re.fullmatch(r"\d{4}", year):
        raise ValueError("preferred-citation.year must be a four-digit year")
    first = citation["authors"][0]
    surname = first.get("family-names") or first["name"]
    surname = unicodedata.normalize("NFKD", surname).encode("ascii", "ignore").decode()
    surname = re.sub(r"[^a-z0-9]", "", surname.lower()) or "modcl"
    key = surname + year + "modcl"

    fields = [
        ("title", bibtex_text(citation["title"])),
        ("author", " and ".join(authors)),
        ("journal", bibtex_text(citation["journal"])),
        ("year", year),
    ]
    for cff_field, bibtex_field in (
        ("month", "month"), ("volume", "volume"), ("issue", "number"),
    ):
        if citation.get(cff_field) is not None:
            fields.append((bibtex_field, bibtex_text(citation[cff_field])))
    if citation.get("start") is not None:
        pages = str(citation["start"])
        if citation.get("end") is not None:
            pages += "--" + str(citation["end"])
        fields.append(("pages", bibtex_text(pages)))
    for field in ("doi", "url"):
        if citation.get(field):
            fields.append((field, str(citation[field])))

    body = ",\n".join("  " + name + "={" + value + "}" for name, value in fields)
    return "@article{" + key + ",\n" + body + "\n}"


def replace_citation(text, bibtex):
    """Replace only the marked block, preserving all surrounding content."""
    if text.count(BEGIN) != 1 or text.count(END) != 1:
        raise ValueError("README must have exactly one pair of citation markers")
    start = text.index(BEGIN)
    end = text.index(END)
    if end < start:
        raise ValueError("README citation markers are out of order")
    newline = "\r\n" if "\r\n" in text else "\n"
    block = "\n".join((
        BEGIN,
        "<!-- Generated from CITATION.cff; do not edit this block manually. -->",
        "```bibtex", bibtex, "```", END,
    )).replace("\n", newline)
    return text[:start] + block + text[end + len(END):]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if README citations need updating")
    args = parser.parse_args(argv)

    try:
        document = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
        bibtex = render_bibtex(document)
        updates = []
        for name in READMES:
            path = ROOT / name
            original = path.read_bytes().decode("utf-8")
            updated = replace_citation(original, bibtex)
            if updated != original:
                updates.append((path, updated))
    except (OSError, ValueError, yaml.YAMLError) as error:
        print("Citation update failed: " + str(error), file=sys.stderr)
        return 2

    if args.check:
        if updates:
            print("Outdated citations: " + ", ".join(path.name for path, _ in updates))
            return 1
        print("README citations are up to date.")
        return 0

    for path, updated in updates:
        path.write_bytes(updated.encode("utf-8"))
        print("Updated " + path.name)
    if not updates:
        print("README citations are already up to date.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
