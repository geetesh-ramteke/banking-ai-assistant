class Sentiment:
    """VADER compound score in [-1, 1]. Fast, no model download, good enough as an escalation signal."""

    def __init__(self):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        self._a = SentimentIntensityAnalyzer()

    def score(self, text: str) -> float:
        return float(self._a.polarity_scores(text)["compound"])
