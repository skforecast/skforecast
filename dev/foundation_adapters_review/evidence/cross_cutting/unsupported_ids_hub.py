"""
Which Hugging Face repositories under a registered prefix does
`_resolve_adapter` reject? Lists the public repositories of the Hub whose id
starts with a prefix of `_ADAPTER_REGISTRY` (search by the text after the
author, because listing by author misses some `google` repositories) and
prints, for each, the adapter or the error (plan 02, 3.2). Needs network.

Run from the repository root:

    python dev/foundation_adapters_review/evidence/cross_cutting/unsupported_ids_hub.py
"""

import json
import urllib.parse
import urllib.request

from skforecast.foundation._adapters import _ADAPTER_REGISTRY, _resolve_adapter

API = "https://huggingface.co/api/models"


def list_repos(prefix):
    author, name = prefix.split("/", 1)
    query = urllib.parse.urlencode({"author": author, "search": name, "limit": 1000})
    with urllib.request.urlopen(f"{API}?{query}", timeout=60) as response:
        repos = [m["id"] for m in json.load(response)]
    return sorted(r for r in repos if r.lower().startswith(prefix.lower()))


seen = set()
n_rejected = 0
for prefix in _ADAPTER_REGISTRY:
    for repo_id in list_repos(prefix):
        if repo_id in seen:
            continue
        seen.add(repo_id)
        try:
            result = _resolve_adapter(repo_id).__name__
        except ValueError as exc:
            n_rejected += 1
            result = f"ValueError: {str(exc)[:110]}"
        print(f"{repo_id}: {result}")
print(f"repos={len(seen)} rejected={n_rejected} resolved={len(seen) - n_rejected}")
