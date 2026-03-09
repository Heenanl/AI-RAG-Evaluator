from azure.ai.evaluation import (
    CoherenceEvaluator,
    F1ScoreEvaluator,
    FluencyEvaluator,
    GroundednessEvaluator,
    QAEvaluator,
    RelevanceEvaluator,
    RetrievalEvaluator,
    SimilarityEvaluator,
)

from .base_metric import BaseMetric


class BuiltinRatingMetric(BaseMetric):
    REQUIRES_GPT = True

    @classmethod
    def get_aggregate_stats(cls, df):
        return cls.get_aggregate_stats_for_numeric_rating(df, cls.METRIC_NAME)


class BuiltinRelevanceMetric(BuiltinRatingMetric):
    METRIC_NAME = "gpt_relevance"

    @classmethod
    def evaluator_fn(cls, openai_config, **kwargs):
        return RelevanceEvaluator(openai_config)


class BuiltinCoherenceMetric(BuiltinRatingMetric):
    METRIC_NAME = "gpt_coherence"

    @classmethod
    def evaluator_fn(cls, openai_config, **kwargs):
        return CoherenceEvaluator(openai_config)


class BuiltinGroundednessMetric(BuiltinRatingMetric):
    METRIC_NAME = "gpt_groundedness"

    @classmethod
    def evaluator_fn(cls, openai_config, **kwargs):
        return GroundednessEvaluator(openai_config)


class BuiltinRetrievalMetric(BuiltinRatingMetric):
    METRIC_NAME = "gpt_retrieval"

    @classmethod
    def evaluator_fn(cls, openai_config, **kwargs):
        return RetrievalEvaluator(openai_config)


class BuiltinSimilarityMetric(BuiltinRatingMetric):
    METRIC_NAME = "gpt_similarity"

    @classmethod
    def evaluator_fn(cls, openai_config, **kwargs):
        return SimilarityEvaluator(openai_config)


class BuiltinFluencyMetric(BuiltinRatingMetric):
    METRIC_NAME = "gpt_fluency"

    @classmethod
    def evaluator_fn(cls, openai_config, **kwargs):
        return FluencyEvaluator(openai_config)


class BuiltinF1ScoreMetric(BaseMetric):
    METRIC_NAME = "f1_score"

    @classmethod
    def evaluator_fn(cls, **kwargs):
        return F1ScoreEvaluator()

    @classmethod
    def get_aggregate_stats(cls, df):
        return {
            "mean": round(df[cls.METRIC_NAME].mean(), 2),
            "max": round(df[cls.METRIC_NAME].max(), 2),
            "min": round(df[cls.METRIC_NAME].min(), 2),
        }


class BuiltinQAMetric(BaseMetric):
    """Runs groundedness, relevance, coherence, fluency, similarity, and f1 in one call."""

    METRIC_NAME = "gpt_qa"
    REQUIRES_GPT = True
    # Sub-metrics written to each row by QAEvaluator
    SUB_METRICS = ["gpt_groundedness", "gpt_relevance", "gpt_coherence", "gpt_fluency", "gpt_similarity", "f1_score"]

    @classmethod
    def evaluator_fn(cls, openai_config, **kwargs):
        return QAEvaluator(openai_config)

    @classmethod
    def get_aggregate_stats(cls, df):
        stats = {}
        for sub in cls.SUB_METRICS:
            if sub not in df.columns:
                continue
            if sub == "f1_score":
                # f1_score is a 0-1 float, not a 1-5 rating
                stats[sub] = {
                    "mean": round(df[sub].mean(), 2),
                    "max": round(df[sub].max(), 2),
                    "min": round(df[sub].min(), 2),
                }
            else:
                stats[sub] = cls.get_aggregate_stats_for_numeric_rating(df, sub)
        return stats
