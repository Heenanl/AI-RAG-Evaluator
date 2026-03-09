import logging
import re

from .base_metric import BaseMetric

logger = logging.getLogger("evaltools")

logger = logging.getLogger("evaltools")


class AnswerLengthMetric(BaseMetric):
    METRIC_NAME = "answer_length"

    @classmethod
    def evaluator_fn(cls, **kwargs):
        def answer_length(*, response, **kwargs):
            if response is None:
                logger.warning("Received response of None, can't compute answer_length metric. Setting to -1.")
                return {cls.METRIC_NAME: -1}
            return {cls.METRIC_NAME: len(response)}

        return answer_length

    @classmethod
    def get_aggregate_stats(cls, df):
        # remove -1 values from the mean calculation
        df = df[df[cls.METRIC_NAME] != -1]
        return {
            "mean": round(df[cls.METRIC_NAME].mean(), 2),
            "max": int(df[cls.METRIC_NAME].max()),
            "min": int(df[cls.METRIC_NAME].min()),
        }


class HasCitationMetric(BaseMetric):
    METRIC_NAME = "has_citation"

    @classmethod
    def evaluator_fn(cls, **kwargs):
        def has_citation(*, response, **kwargs):
            if response is None:
                logger.warning("Received response of None, can't compute has_citation metric. Setting to -1.")
                return {cls.METRIC_NAME: -1}
            return {cls.METRIC_NAME: bool(re.search(r"\[[^\]]+\]", response))}

        return has_citation

    @classmethod
    def get_aggregate_stats(cls, df):
        df = df[df[cls.METRIC_NAME] != -1]
        return {
            "total": int(df[cls.METRIC_NAME].sum()),
            "rate": round(df[cls.METRIC_NAME].mean(), 2),
        }


class CitationMatchMetric(BaseMetric):
    METRIC_NAME = "citation_match"

    @classmethod
    def evaluator_fn(cls, **kwargs):
        def citation_match(*, response, ground_truth, **kwargs):
            if response is None:
                logger.warning("Received response of None, can't compute citation_match metric. Setting to -1.")
                return {cls.METRIC_NAME: -1}
            # Return true if all citations in the truth are present in the response
            truth_citations = set(re.findall(r"\[([^\]]+)\.\w{3,4}(#page=\d+)*\]", ground_truth))
            response_citations = set(re.findall(r"\[([^\]]+)\.\w{3,4}(#page=\d+)*\]", response))
            citation_match = truth_citations.issubset(response_citations)
            return {cls.METRIC_NAME: citation_match}

        return citation_match

    @classmethod
    def get_aggregate_stats(cls, df):
        df = df[df[cls.METRIC_NAME] != -1]
        return {
            "total": int(df[cls.METRIC_NAME].sum()),
            "rate": round(df[cls.METRIC_NAME].mean(), 2),
        }


class LatencyMetric(BaseMetric):
    METRIC_NAME = "latency"

    @classmethod
    def evaluator_fn(cls, **kwargs):
        def latency(**kwargs):
            # Return no additional data, since latency is already stored in the target response
            return {}

        return latency

    @classmethod
    def get_aggregate_stats(cls, df):
        return {
            "mean": round(df[cls.METRIC_NAME].mean(), 2),
            "max": df[cls.METRIC_NAME].max(),
            "min": df[cls.METRIC_NAME].min(),
        }


class SearchScoreMetric(BaseMetric):
    """Azure Search confidence score of the top retrieved result."""

    METRIC_NAME = "search_score"

    @classmethod
    def evaluator_fn(cls, **kwargs):
        def search_score(*, search_score=None, **kwargs):
            if search_score is None:
                logger.warning("search_score not available in target response. Setting to -1.")
                return {cls.METRIC_NAME: -1}
            return {cls.METRIC_NAME: round(float(search_score), 4)}

        return search_score

    @classmethod
    def get_aggregate_stats(cls, df):
        df = df[df[cls.METRIC_NAME] != -1]
        return {
            "mean": round(df[cls.METRIC_NAME].mean(), 2),
            "max": round(df[cls.METRIC_NAME].max(), 2),
            "min": round(df[cls.METRIC_NAME].min(), 2),
        }


def _extract_article_number(truth: str) -> str | None:
    """Extract article number from a truth string like '[wbvsv art. 54]' or '[wbvsv art. 57-58]'."""
    match = re.search(r"art\.\s*(\d+(?:[a-zA-Z])?(?:-\d+)?)", truth, re.IGNORECASE)
    return match.group(1).split("-")[0] if match else None  # use first number in range


class ArticleInResultsMetric(BaseMetric):
    """Whether the expected article (from ground truth) appears in any retrieved result titel."""

    METRIC_NAME = "article_in_results"

    @classmethod
    def evaluator_fn(cls, **kwargs):
        def article_in_results(*, ground_truth, titles=None, **kwargs):
            if not titles:
                logger.warning("titles not available in target response. Setting article_in_results to -1.")
                return {cls.METRIC_NAME: -1}
            article_num = _extract_article_number(ground_truth)
            if article_num is None:
                logger.warning("Could not extract article number from truth: %s", ground_truth)
                return {cls.METRIC_NAME: -1}
            found = any(article_num in str(t) for t in titles if t)
            return {cls.METRIC_NAME: int(found)}

        return article_in_results

    @classmethod
    def get_aggregate_stats(cls, df):
        df = df[df[cls.METRIC_NAME] != -1]
        return {
            "total": int(df[cls.METRIC_NAME].sum()),
            "rate": round(df[cls.METRIC_NAME].mean(), 2),
        }


class MRRMetric(BaseMetric):
    """Mean Reciprocal Rank: 1/rank of the first result containing the expected article."""

    METRIC_NAME = "mrr"

    @classmethod
    def evaluator_fn(cls, **kwargs):
        def mrr(*, ground_truth, titles=None, **kwargs):
            if not titles:
                return {cls.METRIC_NAME: 0.0}
            article_num = _extract_article_number(ground_truth)
            if article_num is None:
                return {cls.METRIC_NAME: 0.0}
            for rank, titel in enumerate(titles, start=1):
                if titel and article_num in str(titel):
                    return {cls.METRIC_NAME: round(1.0 / rank, 4)}
            return {cls.METRIC_NAME: 0.0}

        return mrr

    @classmethod
    def get_aggregate_stats(cls, df):
        return {
            "mean": round(df[cls.METRIC_NAME].mean(), 4),
            "max": round(df[cls.METRIC_NAME].max(), 4),
        }
