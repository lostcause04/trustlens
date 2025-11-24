from typing import Callable, List, Dict, Any


def lime_top_explanations(
    text: str,
    class_names: List[str],
    predict_proba: Callable[[List[str]], List[List[float]]],
    target_label: str,
    top_k: int = 5,
) -> List[str]:
    """
    Get top-k word attributions using LIME for a given text and predictor.
    Falls back to empty list if LIME is unavailable or errors.
    """
    try:
        from lime.lime_text import LimeTextExplainer
    except Exception:
        return []

    try:
        explainer = LimeTextExplainer(class_names=class_names)
        exp = explainer.explain_instance(
            text_instance=text,
            classifier_fn=predict_proba,
            num_features=top_k,
        )
        # Find the index for the target label
        if target_label in class_names:
            label_idx = class_names.index(target_label)
        else:
            label_idx = exp.available_labels()[0]
        weights = exp.as_list(label=label_idx)
        # Format as "token: weight"
        formatted = [f"{token}: {round(weight, 4)}" for token, weight in weights[:top_k]]
        return formatted
    except Exception:
        return []


