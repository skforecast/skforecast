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

## Redirects

`_redirects`, in this folder, holds the redirect rules that Netlify reads at
the root of `gh-pages`. `tools/docs/netlify_redirects.py` generates it: do not
edit it by hand. No rule is forced with `!`, so a rule never applies to a URL
whose file exists, and the rules only change URLs that would answer 404:

- `/llms.txt` and `/llms-full.txt` serve the files of `/latest/`. It is a
  rewrite, nothing is copied to the root, so they follow every deployment.
- A renamed page requested in `/latest/` with its old name goes to the new
  one. The names are those of `RENAMED` in `canonical_old_versions.py`, so the
  redirect and the canonical URL of the old versions always agree.
- Every URL of a version removed from the site (those before 0.12.0) goes to
  the same path in `/latest/`. A renamed page reaches its new name with a
  second redirect. A page without an equivalent ends in the 404 page, on
  purpose: sending it to the home page would hide that it no longer exists.

The docs published without a version until 2026-01 (`/api/`, `/guides/`,
`/examples/` and `/releases/` at the root) have no rule. Published on
2026-12-06 in the commit `3f40637` of `gh-pages`.

The script builds the rules from its constants and uses a clone of the root of
`gh-pages` (the one of the first section) only to validate them: every target
exists in `latest/` and has a source in `docs/`, and no rule matches a
published file. Without options it is a dry run that prints the rules and
compares them with the versioned file. From the repository root:

```bash
python tools/docs/netlify_redirects.py ../skforecast-gh-pages
python tools/docs/netlify_redirects.py ../skforecast-gh-pages --write
```

Run the dry run after every `mike deploy`: it fails if the new docs removed or
renamed a target (update `RENAMED`). Regenerate and publish the file only when
the rules change: a new entry in `RENAMED`, or a version removed from the
site, which goes to `RETIRED_VERSIONS` in the script. If this is forgotten,
nothing that works breaks: the URL answers 404.

To publish it, commit the file in this repository first, so that the published
copy and the versioned one are the same, and then copy it to the clone:

```bash
cp tools/docs/site_root/_redirects ../skforecast-gh-pages/
cd ../skforecast-gh-pages
git add _redirects
git commit -m "Update the redirect rules"
git push origin gh-pages
```

After Netlify deploys the commit, check a sample of live URLs (removed
versions, renamed pages, the llms files, pages that must not change and the
404 page), with the status code and the target of every redirect:

```bash
python tools/docs/netlify_redirects.py --check-published
```

To undo it, `git revert` the commit and push.

## Broken links

`tools/docs/check_published_links.py` requests every link of the pages of a
published version, and looks for the anchor of those that point to
skforecast.org. Run it after every `mike deploy`, once Netlify has published
the version, from the repository root (it needs no clone, and without a
version it checks `latest`):

```bash
python tools/docs/check_published_links.py 0.28.0
```

It takes about a minute, and lists each link with the pages that contain it:

- Broken: fix the link in `docs/` (or in the docstring, for an API page) and
  deploy the version again. The exit code is 1.
- Not verified: the site blocks automated requests or does not answer at the
  moment, or this machine lost the connection. Open the link in a browser if
  in doubt; the exit code does not change.

The exit code is also 1 when a page of the version itself could not be read
(listed with `in sitemap.xml`): its links were not checked, so run the script
again.

Its tests use a local server instead of the network:

```bash
python -m pytest tools/docs/test_check_published_links.py -q -p no:cacheprovider
```
