> **Before opening this pull request:** every pull request must be linked to an
> issue that a maintainer has assigned to you. Pull requests without one will be closed.

Closes #

## Description

<!-- What does this PR change and why? -->

## Checklist

- [ ] This PR is linked to an issue that a maintainer assigned to me.
- [ ] I understand every change in this PR and can explain it during review.
- [ ] The PR targets the current release branch (for example `0.26.x`), not `main`.
- [ ] I have read and agree to the [Contributor License Agreement](https://github.com/skforecast/skforecast/blob/main/CONTRIBUTOR_LICENSE_AGREEMENT.md).
- [ ] Tests are added or updated, and the tests of the affected modules pass locally.
- [ ] Public functions and classes have NumPy-style docstrings.
- [ ] User-facing changes are described in [`docs/releases/releases.md`](https://github.com/skforecast/skforecast/blob/main/docs/releases/releases.md).
- [ ] If the public API changed, the AI context sources are updated (`tools/ai/llms-base.txt`, `skills/`) and `python tools/ai/generate_ai_context_files.py --check` passes.
- [ ] If the documentation changed, it builds locally with `mkdocs serve`.
