"""Rank current-task API documentation without executing any app actions."""

import math
import re
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from typing import Any


PER_QUERY_LIMIT = 3
RESULT_LIMIT = 8
NAME_WEIGHT = 5
MAX_IDF = 2.0
WORD_PATTERN = re.compile(r"[a-z]+|[0-9]+")
WORD_FORMS = {
    "paid": "pay",
    "sent": "send",
    # Snowball otherwise gives "unarchive" and "unarchived" different stems.
    "unarchived": "unarchive",
    "unarchiving": "unarchive",
}


class TextNormalizer:
    """Use the same whole-word matching rules for API fields and search terms."""

    def __init__(self) -> None:
        from snowballstemmer import stemmer

        self._stem = lru_cache(maxsize=4096)(stemmer("english").stemWord)

    def normalize(self, text: str) -> frozenset[str]:
        words = WORD_PATTERN.findall(text.lower())
        return frozenset(self._stem(WORD_FORMS.get(word, word)) for word in words)


def _build_idf(df: Counter[str], total_tools: int) -> dict[str, float]:
    """Bound the inverse document frequency so rare terms cannot dominate the field weights."""
    return {
        term: min(MAX_IDF, 1.0 + math.log((total_tools + 1) / (count + 1)))
        for term, count in df.items()
    }


class ToolSearchIndex:
    """Index field weights and term frequencies for each app and the whole task."""

    def __init__(self, api_docs: dict, normalizer: TextNormalizer) -> None:
        self.api_docs = api_docs
        self._normalizer = normalizer
        self._by_app = {
            app: {
                f"{app}.{api}": self._weights(api, doc)
                for api, doc in tools.items()
            }
            for app, tools in api_docs.items()
        }

        self._idf_by_app: dict[str, dict[str, float]] = {}
        global_df: Counter[str] = Counter()
        global_count = 0
        for app, tools in self._by_app.items():
            app_df: Counter[str] = Counter()
            for weights in tools.values():
                # Count each term once per tool, regardless of its field weight.
                app_df.update(weights.keys())
            self._idf_by_app[app] = _build_idf(app_df, len(tools))
            global_df.update(app_df)
            global_count += len(tools)
        self._global_idf = _build_idf(global_df, global_count)

    def _weights(self, api: str, doc: dict) -> dict[str, int]:
        parameters = doc.get("parameters", [])
        descriptions = " ".join(
            p.get("description", "") for p in parameters if p["name"] != "access_token"
        )
        names = " ".join(p["name"] for p in parameters)
        weights = {}
        # Process fields in ascending priority so repeated terms count only once.
        for text, weight in (
            (descriptions, 1),
            (doc["description"], 2),
            (names, 3),
            (api, NAME_WEIGHT),
        ):
            for term in self._normalizer.normalize(text):
                weights[term] = weight
        return weights

    def _rank(self, keywords: list[str], app_name: str | None = None) -> tuple[list[str], str | None]:
        app = app_name.strip().lower() if app_name is not None else None
        if app is not None and app not in self._by_app:
            return [], "unknown_app"

        if len(keywords) == 1:
            key = keywords[0].strip().lower()
            if re.fullmatch(r"[a-z0-9_]+\.[a-z0-9_]+", key):
                target_app, _, _ = key.partition(".")
                if app is not None and app != target_app:
                    return [], "app_mismatch"
                if key not in self._by_app.get(target_app, {}):
                    return [], "no_match"
                return [key], None
            if app is not None and f"{app}.{key}" in self._by_app[app]:
                return [f"{app}.{key}"], None

        text = " ".join(keywords)
        terms = self._normalizer.normalize(text)
        if not terms:
            return [], "no_terms"

        if app is None:
            catalogs = self._by_app.values()
            idf = self._global_idf
        else:
            catalogs = [self._by_app[app]]
            idf = self._idf_by_app[app]
        query_terms = [(term, idf[term]) for term in terms if term in idf]
        if not query_terms:
            return [], "no_match"

        # Stemming and sets lose word order and plurality, e.g. show_order vs show_orders.
        api_name = "_".join(WORD_PATTERN.findall(text.lower()))
        ranked = []
        for catalog in catalogs:
            for name, weights in catalog.items():
                matches = [(weights[term], factor) for term, factor in query_terms if term in weights]
                if not matches:
                    continue
                score = math.fsum(weight * factor for weight, factor in matches)
                name_hits = sum(weight == NAME_WEIGHT for weight, _ in matches)
                exact = name.endswith(f".{api_name}")
                extra_negation = weights.get("not") == NAME_WEIGHT and "not" not in terms
                # Round only the sort key so floating-point noise cannot break an otherwise equal score.
                ranked.append((-round(score, 12), -name_hits, not exact, extra_negation, name))
        ranked.sort()
        names = [name for *_, name in ranked[:PER_QUERY_LIMIT]]
        return names, None if names else "no_match"

    def search(self, queries: list[dict]) -> tuple[list[str], list[dict]]:
        """Merge by rank across queries so every first choice fits in the result."""
        rankings = []
        misses = []
        for index, query in enumerate(queries):
            names, reason = self._rank(**query)
            if reason:
                misses.append({"query_index": index, "reason": reason})
            else:
                rankings.append(names)

        selected = []
        for rank in range(PER_QUERY_LIMIT):
            for names in rankings:
                if rank < len(names) and names[rank] not in selected:
                    selected.append(names[rank])
                    if len(selected) == RESULT_LIMIT:
                        return selected, misses
        return selected, misses


def compact_tool(name: str, doc: dict) -> dict[str, Any]:
    """Include argument types and constraints without copying the response schema."""
    result = {"name": name, "description": doc["description"], "required": {}, "optional": {}}
    for param in doc.get("parameters", []):
        key = param["name"]
        group = "required" if param["required"] else "optional"
        result[group][key] = param.get("type", "unknown")
        if param.get("default") is not None:
            result.setdefault("defaults", {})[key] = deepcopy(param["default"])
        if param.get("constraints"):
            result.setdefault("constraints", {})[key] = deepcopy(param["constraints"])
    return result
