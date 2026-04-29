from transformers import pipeline

# Global model (lazy loading)
_classifier = None


def _load():
    global _classifier
    if _classifier is None:
        _classifier = pipeline(
            "text-classification",
            model="distilbert-base-uncased-finetuned-sst-2-english"
        )
    return _classifier


def predict(text: str) -> tuple[bool, float]:
    classifier = _load()
    result = classifier(text)[0]

    label = result['label']
    raw_conf = float(result['score'])

    confidence = 0.5 + (raw_conf - 0.5) * 0.5

    is_true = True if label == "POSITIVE" else False

    return is_true, confidence