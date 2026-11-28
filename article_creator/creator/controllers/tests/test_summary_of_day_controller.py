import datetime
import os
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "main.settings")

# Local dev dependencies (clusterer / llm_router_lib) may not be installed in
# the test environment. If they are missing, make them importable from the
# sibling development checkouts (../clusterer, ../llm-router).
def _ensure_importable(module_name: str, candidate_root: str) -> None:
    try:
        __import__(module_name)
    except ModuleNotFoundError:
        if os.path.isdir(candidate_root):
            sys.path.insert(0, candidate_root)


_DEV_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 5)
)
_ensure_importable("clusterer", os.path.join(_DEV_ROOT, "clusterer"))
_ensure_importable("llm_router_lib", os.path.join(_DEV_ROOT, "llm-router"))

import django  # noqa: E402

django.setup()

from creator.models import (  # noqa: E402
    Clustering,
    Cluster,
    SampleClusterData,
    SimilarClusters,
    SingleDaySummary,
)
from creator.controllers.news import SummaryOfDayNewsController  # noqa: E402

DAY = datetime.date(2026, 11, 27)
PREVIOUS_DAY = DAY - datetime.timedelta(days=1)


class FakeQuerySet:
    """Minimal fake queryset: lets tests count queries without a database."""

    def __init__(self, rows, log, label):
        self.rows = list(rows)
        self.log = log
        self.label = label

    def select_related(self, *fields):
        self.log.append(f"{self.label}.select_related({','.join(fields)})")
        return self

    def prefetch_related(self, *fields):
        self.log.append(f"{self.label}.prefetch_related({','.join(fields)})")
        return self

    def order_by(self, *keys):
        self.log.append(f"{self.label}.order_by({','.join(keys)})")
        for key in reversed(keys):
            self.rows.sort(
                key=lambda row: getattr(row, key.lstrip("-")),
                reverse=key.startswith("-"),
            )
        return self

    def values_list(self, *fields, **kwargs):
        self.log.append(f"{self.label}.values_list({','.join(fields)})")
        return [tuple(getattr(row, field) for field in fields) for row in self.rows]

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)

    def __bool__(self):
        return bool(self.rows)


def build_fixture(n_clusters: int = 5, n_similar_days: int = 3):
    """Builds unsaved model instances - serializers work on them without a DB."""
    clustering = Clustering(
        pk=1,
        genai_labels_model="labels-model",
        genai_labels_prompt="PROMPT-ETYKIETY " + "x" * 500,
        genai_article_model="articles-model",
        genai_article_prompt="PROMPT-ARTYKULY " + "y" * 500,
        clustering_options={"n_clusters": n_clusters},
        clustering_method="umap+hdbSCAN",
        reducer_method="umap",
        reducer_optimizer="adam",
        reducer_similarity="cosine",
    )
    clustering_previous = Clustering(
        pk=2,
        genai_labels_model="labels-model",
        genai_article_model="articles-model",
        clustering_options={},
        clustering_method="umap+hdbSCAN",
        reducer_method="umap",
        reducer_optimizer="adam",
        reducer_similarity="cosine",
    )
    sample = SampleClusterData(
        pk=1,
        size=120,
        news_urls=[f"https://site{i}.pl/{i}" for i in range(120)],
        news_metadata=[{"title": "S" * 80} for _ in range(120)],
    )
    summaries = [
        SingleDaySummary(pk=1, day_to_summary=DAY, clustering=clustering),
        SingleDaySummary(pk=2, day_to_summary=PREVIOUS_DAY, clustering=clustering_previous),
    ]

    clusters = [
        Cluster(
            pk=index + 1,
            label=index,
            size=10 + index,
            label_str=f"Temat {index}",
            description=f"opis {index}",
            is_outlier=False,
            article_text=f"Treść tematu {index}. " + "a" * 200,
            stats={
                "num_of_texts": 10 + index,
                "pli_value": round(0.1 + index / 100, 3),
                "polarity_3c": {"positive": 3, "negative": 2, "ambivalent": 5},
                "language": {"pl": 8},
                "source": {f"https://site{j}.pl/x": 1 for j in range(30)},
            },
            news_urls=[f"https://site{j}.pl/a/{index}-{j}" for j in range(60)],
            news_metadata=[{"title": "M" * 120} for _ in range(60)],
            sample_indices=list(range(40)),
            sample=sample,
            clustering=clustering,
            has_prev_similarity=True,
        )
        for index in range(n_clusters)
    ]
    # Outlier cluster - must not end up in the response
    clusters.append(
        Cluster(
            pk=900,
            label=900,
            size=1,
            label_str="Outlier",
            is_outlier=True,
            article_text="szum",
            stats={},
            news_urls=[],
            sample=sample,
            clustering=clustering,
        )
    )

    similar = []
    for index, cluster in enumerate(clusters[:-1]):
        for day_offset in range(n_similar_days):
            similar.append(
                SimilarClusters(
                    pk=len(similar) + 1,
                    source=cluster,
                    target=Cluster(
                        pk=1000 + len(similar) + 1,
                        label=day_offset,
                        size=5,
                        label_str=f"Podobny {index}-{day_offset}",
                        is_outlier=False,
                        article_text=f"Podobna treść {index}-{day_offset}. " + "b" * 100,
                        stats={"num_of_texts": 4, "polarity_3c": {"positive": 1, "negative": 1, "ambivalent": 2}},
                        news_urls=[f"https://site{j}.pl/b/{index}-{day_offset}" for j in range(5)],
                        news_metadata=[{"title": "M" * 120} for _ in range(5)],
                        sample=sample,
                        clustering=clustering_previous,
                    ),
                    similarity_value=round(0.7 + day_offset / 100, 4),
                    similarity_metric="cosine",
                    clustering=clustering,
                )
            )
    return summaries, clusters, similar


class SummaryOfDayControllerTestCase(unittest.TestCase):
    """`get_summary_of_day` must read a day with a fixed number of queries and stop
    shipping fields no consumer uses (sample, news_metadata, prompts)."""

    def setUp(self):
        self.log = []
        self.summaries, self.clusters, self.similar = build_fixture()
        patches = [
            patch.object(SingleDaySummary.objects, "filter", side_effect=self._filter_summaries),
            patch.object(Cluster.objects, "filter", side_effect=self._filter_clusters),
            patch.object(SimilarClusters.objects, "filter", side_effect=self._filter_similar),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    # ---------------- fake managers ----------------

    def _filter_summaries(self, *args, **kwargs):
        self.log.append("SingleDaySummary.filter")
        if "day_to_summary" in kwargs:
            rows = [s for s in self.summaries if s.day_to_summary == kwargs["day_to_summary"]]
        elif "clustering_id__in" in kwargs:
            rows = [s for s in self.summaries if s.clustering_id in kwargs["clustering_id__in"]]
        else:
            rows = list(self.summaries)
        return FakeQuerySet(rows, self.log, "SingleDaySummary")

    def _filter_clusters(self, *args, **kwargs):
        self.log.append("Cluster.filter")
        rows = self.clusters
        if "clustering" in kwargs:
            wanted = getattr(kwargs["clustering"], "pk", kwargs["clustering"])
            rows = [c for c in rows if c.clustering_id == wanted]
        if "is_outlier" in kwargs:
            rows = [c for c in rows if c.is_outlier == kwargs["is_outlier"]]
        return FakeQuerySet(rows, self.log, "Cluster")

    def _filter_similar(self, *args, **kwargs):
        self.log.append("SimilarClusters.filter")
        rows = self.similar
        if "source_id__in" in kwargs:
            rows = [sc for sc in rows if sc.source_id in kwargs["source_id__in"]]
        return FakeQuerySet(rows, self.log, "SimilarClusters")

    # ---------------- tests ----------------

    def test_returns_all_non_outlier_clusters_of_the_day(self):
        summaries = SummaryOfDayNewsController().get_summary_of_day(date=DAY, with_similarity=True)

        self.assertEqual(len(summaries), 1)
        clusters = summaries[0]["clusters"]
        self.assertEqual(len(clusters), 5)
        self.assertNotIn("Outlier", [c["label_str"] for c in clusters])
        self.assertEqual(summaries[0]["info"]["day_to_summary"], str(DAY))

    def test_day_without_summary_returns_empty_list(self):
        self.assertEqual(
            SummaryOfDayNewsController().get_summary_of_day(date=datetime.date(2020, 1, 1)),
            [],
        )

    def test_cluster_payload_contains_only_fields_used_by_consumers(self):
        summary = SummaryOfDayNewsController().get_summary_of_day(date=DAY, with_similarity=True)[0]
        cluster = summary["clusters"][0]

        self.assertEqual(
            sorted(cluster.keys()),
            sorted(
                [
                    "pk",
                    "label",
                    "label_str",
                    "description",
                    "size",
                    "article_text",
                    "stats",
                    "news_urls",
                    "clustering",
                    "similarity",
                ]
            ),
        )
        # former fields: unused by the front-end, yet they cost an extra query/space
        self.assertNotIn("news_metadata", cluster)
        self.assertNotIn("sample", cluster)
        self.assertNotIn("sample_indices", cluster)
        self.assertNotIn("is_active", cluster)
        self.assertNotIn("has_next_similarity", cluster)

    def test_clustering_metadata_has_no_prompts_but_keeps_models(self):
        summary = SummaryOfDayNewsController().get_summary_of_day(date=DAY, with_similarity=True)[0]
        clustering = summary["clusters"][0]["clustering"]

        self.assertNotIn("genai_labels_prompt", clustering)
        self.assertNotIn("genai_article_prompt", clustering)
        self.assertNotIn("clustering_options", clustering)
        for field in (
            "clustering_method",
            "reducer_method",
            "reducer_optimizer",
            "genai_labels_model",
            "genai_article_model",
        ):
            self.assertIn(field, clustering)

    def test_similarity_is_grouped_by_day_and_sorted_by_value(self):
        summary = SummaryOfDayNewsController().get_summary_of_day(date=DAY, with_similarity=True)[0]
        similarity = summary["clusters"][0]["similarity"]

        self.assertEqual(list(similarity.keys()), [str(PREVIOUS_DAY)])
        values = [entry["similarity_value"] for entry in similarity[str(PREVIOUS_DAY)]]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_similarity_target_has_no_source_no_sample_but_has_stats(self):
        summary = SummaryOfDayNewsController().get_summary_of_day(date=DAY, with_similarity=True)[0]
        entry = summary["clusters"][0]["similarity"][str(PREVIOUS_DAY)][0]

        # `source` is the topic we are serializing anyway - a useless copy
        self.assertNotIn("source", entry)
        self.assertEqual(sorted(entry.keys()), sorted(["pk", "target", "similarity_value", "similarity_metric"]))
        self.assertEqual(
            sorted(entry["target"].keys()),
            sorted(["pk", "label_str", "article_text", "size", "stats", "news_urls"]),
        )
        self.assertIn("num_of_texts", entry["target"]["stats"])

    def test_heavy_fields_are_not_repeated_in_the_response(self):
        import json

        summaries = SummaryOfDayNewsController().get_summary_of_day(date=DAY, with_similarity=True)
        raw = json.dumps(summaries, ensure_ascii=False, default=str)

        # Prompts stay in `info` only (once per edition); they used to be repeated
        # for every topic of the day.
        self.assertEqual(raw.count("PROMPT-ETYKIETY"), len(summaries))
        self.assertEqual(raw.count("PROMPT-ARTYKULY"), len(summaries))
        self.assertNotIn("news_metadata", raw)
        self.assertNotIn("sample_indices", raw)

    def test_cluster_without_similarity_gets_empty_dict(self):
        self.similar = []
        summaries = SummaryOfDayNewsController().get_summary_of_day(date=DAY, with_similarity=True)

        for cluster in summaries[0]["clusters"]:
            self.assertEqual(cluster["similarity"], {})

    def test_no_similarity_queries_when_similarity_not_requested(self):
        summaries = SummaryOfDayNewsController().get_summary_of_day(date=DAY, with_similarity=False)

        self.assertNotIn("SimilarClusters.filter", self.log)
        for cluster in summaries[0]["clusters"]:
            self.assertEqual(cluster["similarity"], {})

    def test_query_count_is_constant_when_day_grows(self):
        controller = SummaryOfDayNewsController()

        small_summaries, small_clusters, small_similar = build_fixture(n_clusters=5, n_similar_days=3)
        self.summaries, self.clusters, self.similar = small_summaries, small_clusters, small_similar
        self.log.clear()
        controller.get_summary_of_day(date=DAY, with_similarity=True)
        small_log = list(self.log)

        big_summaries, big_clusters, big_similar = build_fixture(n_clusters=40, n_similar_days=12)
        self.summaries, self.clusters, self.similar = big_summaries, big_clusters, big_similar
        self.log.clear()
        controller.get_summary_of_day(date=DAY, with_similarity=True)
        big_log = list(self.log)

        # A fixed number of queries (4): the edition, its topics, the similarities
        # and the clustering -> day mapping. Independent of topic/day counts.
        small_queries = [entry for entry in small_log if entry.endswith((".filter", ".values_list"))]
        big_queries = [entry for entry in big_log if entry.endswith((".filter", ".values_list"))]

        self.assertEqual(len(small_queries), 4, small_queries)
        self.assertEqual(len(big_queries), len(small_queries), big_queries)

    def test_related_reads_use_select_related(self):
        SummaryOfDayNewsController().get_summary_of_day(date=DAY, with_similarity=True)

        self.assertIn("SingleDaySummary.select_related(clustering)", self.log)
        self.assertIn("Cluster.select_related(clustering)", self.log)
        self.assertIn("SimilarClusters.select_related(target)", self.log)


if __name__ == "__main__":
    unittest.main()
