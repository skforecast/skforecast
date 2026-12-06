# Files at the root of skforecast.org

Netlify serves https://skforecast.org from the root of the `gh-pages` branch.
`mike` only rewrites the version folders (`0.27.0/`, `latest/`...) and
`versions.json`, so files at the root of that branch are kept between
deployments, but nothing copies them there: copy them by hand after editing
them, like `tools/docs/robots.txt`.

`funding.json`, at the root of this repository, is the
[funding.json](https://fundingjson.org) manifest of the project, listed in the
FLOSS/fund directory from https://skforecast.org/funding.json. The published
copy must stay identical to it. Its skforecast.org URLs are verified because
they share the host of the manifest. The repository URL has no `wellKnown` on
purpose: the directory reads files on github.com through `blob/...?raw=true`,
which often answers 429 or 503, and a failed `wellKnown` makes the whole crawl
fail.

To publish it, clone only the root of `gh-pages` (the branch holds every
version of the docs, more than 2 GB) next to this repository, so that the local
`gh-pages` branch used by `mike` is not touched. From the repository root:

```bash
git clone --depth 1 --branch gh-pages --filter=blob:none --sparse https://github.com/skforecast/skforecast.git ../skforecast-gh-pages
cp funding.json ../skforecast-gh-pages/
cd ../skforecast-gh-pages
git add funding.json
git commit -m "Publish funding.json at the site root"
git push origin gh-pages
```

Then check that it returns the JSON, not an HTML page, and delete
`../skforecast-gh-pages`:

```bash
curl -sSI https://skforecast.org/funding.json
```

Before the next `mike deploy`, run `git fetch origin`: `mike` moves the local
`gh-pages` branch forward to `origin/gh-pages`, but it does not fetch, so
without it the push of the deployment is rejected.

## Canonical URL of the old versions

Since 0.21.0 every page declares its canonical URL in `/latest/`
(`canonical_version: latest` in `mkdocs.yml`). Versions 0.12.0 to 0.20.1 were
built without it and declared their own URL, or one on
`joaquinamatrodrigo.github.io`, so search engines sent most visits to old
versions. `tools/docs/canonical_old_versions.py` rewrote, in place, only the
`href` of `<link rel="canonical">` of the published HTML files: each page
points to its equivalent in `/latest/` (same path in lowercase, or the new path
of a renamed page), and a page without an equivalent there points to its own
URL in lowercase. In 0.21.0 to 0.27.0 it only wrote in lowercase the canonical
URLs that kept the uppercase letters of the file name (they redirect with a
301), and gave its own URL to the pages that no longer exist in `/latest/`. The
docstring of the script explains the rules. Published on 2026-12-06 in three
commits of `gh-pages`: `d1036ba` (0.12.0 to 0.20.1, 1,000 files), `895c686`
(0.21.0 to 0.27.0, 65 files) and `c67d2df` (`robots.txt`).

Run it again, dry run first, in two cases:

- After deploying a new version: a page removed or renamed in its docs leaves
  the canonical URL of the old versions pointing to a 404 (the dry run lists
  those pages as `to-own`).
- After redeploying an old version with `mike`, which replaces its whole
  folder: a version built before 0.21.0 gets its own canonical URLs back.

The script needs the HTML files of `latest/` and of the versions to process,
and the `docs/` folder of the branch that is (or will be) `latest`. A partial
clone with a sparse checkout of the HTML files is enough (about 1 GB):

```bash
git clone -c core.autocrlf=false --branch gh-pages --single-branch --depth 50 --filter=blob:none --no-checkout https://github.com/skforecast/skforecast.git ../skforecast-gh-pages
cd ../skforecast-gh-pages
git sparse-checkout init --no-cone
for v in latest 0.12.0 0.12.1; do echo "/$v/**/*.html"; echo "/$v/*.html"; done | git sparse-checkout set --no-cone --stdin
git checkout gh-pages
```

Then, from the repository root (without `--versions`, every version of
`versions.json`):

```bash
python tools/docs/canonical_old_versions.py ../skforecast-gh-pages --versions 0.12.0 0.12.1
python tools/docs/canonical_old_versions.py ../skforecast-gh-pages --versions 0.12.0 0.12.1 --check-targets --apply
python tools/docs/canonical_old_versions.py ../skforecast-gh-pages --versions 0.12.0 0.12.1 --verify-diff
```

`--verify-diff` checks that the clone differs from `HEAD` only in the canonical
`href` of HTML files of those versions, and a second dry run must find 0 files
to change. Commit and push to `gh-pages` (never
with force) and, after Netlify deploys, check the live pages with
`--check-published 3`. To undo it, `git revert` the commit and push.
