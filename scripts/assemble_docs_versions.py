"""
Put the built docs of every version side by side for GitHub Pages, in the layout of mike
Each version goes in a folder of its own next to a versions.json, which the version selector of
the theme reads (extra.version in mkdocs.yml). The root redirects to the default version, and
the root 404 page sends links from before the versioned docs to the same page of that version.
Used by .github/workflows/docs.yml, and to preview the selector locally:
    python scripts/assemble_docs_versions.py public stable=site-main dev=site-dev
    python -m http.server -d public
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

TITLES = {"stable": "stable", "dev": "dev"}
DEFAULT = "stable"

INDEX = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Redirecting to the {default} docs</title>
<link rel="canonical" href="{default}/">
<meta http-equiv="refresh" content="0; url={default}/">
<script>location.replace("{default}/" + location.search + location.hash)</script>
</head>
<body><a href="{default}/">Go to the {default} docs</a></body>
</html>
"""

# GitHub Pages serves this page for every missing path. Links from before the versioned docs
# (no version folder) go to the same page of the default version, the old API pages
# (api/torch_omni_tool.blocks/) to their new path (api/blocks/)
NOT_FOUND = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Page not found</title>
<style>
  body {{ font-family: system-ui, sans-serif; display: grid; place-items: center;
         min-height: 100vh; margin: 0; background: #fff8f6; color: #231a17; }}
  main {{ text-align: center; padding: 2rem; border-radius: 1.6rem; background: #fceae4; }}
  a {{ color: #a33f12; font-weight: 600; }}
  @media (prefers-color-scheme: dark) {{
    body {{ background: #1a110f; color: #f1dfd9; }}
    main {{ background: #271d1b; }}
    a {{ color: #ffb59b; }}
  }}
</style>
<script>
  (function () {{
    var versions = {versions};
    var parts = location.pathname.split("/");
    var root = "/" + (parts[1] ? parts[1] + "/" : "");
    if (versions.indexOf(parts[2]) !== -1) {{
      document.addEventListener("DOMContentLoaded", function () {{
        document.getElementById("home").href = root + parts[2] + "/";
      }});
      return;
    }}
    var rest = parts.slice(2).join("/").replace(
      /^api\\/torch_omni_tool(\\.[\\w.]+)?\\/?/,
      function (_, sub) {{ return "api/" + (sub ? sub.slice(1).split(".").join("/") + "/" : ""); }}
    );
    location.replace(root + "{default}/" + rest + location.search + location.hash);
  }})();
</script>
</head>
<body>
<main>
<h1>Page not found</h1>
<p>This page does not exist in this version of the docs.</p>
<p><a id="home" href="/">Go to the docs home</a></p>
</main>
</body>
</html>
"""


def assemble(out: Path, sites: dict[str, Path]) -> None:
    """
    Copy every built version into its folder and write the files the version selector needs
    Args:
        out (Path): Folder that gets published, emptied first
        sites (dict[str, Path]): Built site folder of every version, keyed by version name
    """
    if DEFAULT not in sites:
        raise ValueError(f"the default version {DEFAULT!r} is missing")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    names = [name for name in TITLES if name in sites] + sorted(set(sites) - set(TITLES))
    for name in names:
        shutil.copytree(sites[name], out / name)
    versions = [{"version": n, "title": TITLES.get(n, n), "aliases": []} for n in names]
    (out / "versions.json").write_text(json.dumps(versions, indent=2) + "\n", encoding="utf-8")
    (out / "index.html").write_text(INDEX.format(default=DEFAULT), encoding="utf-8")
    page = NOT_FOUND.format(default=DEFAULT, versions=json.dumps(names))
    (out / "404.html").write_text(page, encoding="utf-8")
    (out / ".nojekyll").touch()


def main() -> int:
    """
    Parse the command line and assemble the versions
    Returns:
        int: Exit code
    """
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("out", type=Path, help="folder to publish")
    parser.add_argument("sites", nargs="+", help="name=path of every built version")
    args = parser.parse_args()
    sites = {}
    for item in args.sites:
        name, _, path = item.partition("=")
        if not path or not Path(path).is_dir():
            parser.error(f"expected name=path to a built site, got {item!r}")
        sites[name] = Path(path)
    assemble(args.out, sites)
    print(f"assembled {', '.join(sites)} into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
