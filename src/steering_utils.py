"""Utilities shared across steering experiment scripts."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Iterable

try:
    import torch
except ImportError:  # pragma: no cover - exercised indirectly in tests
    torch = None


def extract_chat_response_text(section: Any) -> str:
    """Extract assistant/model text from a Neuronpedia chat response section."""
    if isinstance(section, dict):
        chat_template = section.get("chatTemplate", [])
        if isinstance(chat_template, list) and chat_template:
            for message in reversed(chat_template):
                if isinstance(message, dict) and message.get("role") in ("model", "assistant"):
                    return str(message.get("content", ""))
            last = chat_template[-1]
            if isinstance(last, dict):
                return str(last.get("content", ""))
            return str(last)

        raw = section.get("raw", "")
        if raw:
            return _strip_chat_template_tokens(str(raw))
        return ""

    if isinstance(section, list) and section:
        last = section[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(last)

    if section is None:
        return ""

    return str(section)


def extract_completion_response_text(section: Any) -> str:
    """Extract raw text from a Neuronpedia completion response section."""
    if isinstance(section, dict):
        return str(section.get("raw", ""))
    if section is None:
        return ""
    return str(section)


def annotate_keyword_counts(
    records: list[dict[str, Any]],
    *,
    response_key: str = "response",
    count_key: str = "keyword_count",
    matched_key: str = "keywords_matched",
    keyword_counter: Callable[[str], tuple[int, list[str]]] | None = None,
) -> None:
    """Annotate result records in place with keyword counts and matches."""
    if keyword_counter is None:
        from src.keyword_utils import count_fixation_keywords as keyword_counter

    for record in records:
        text = record.get(response_key) or ""
        keyword_count, matched_keywords = keyword_counter(text)
        record[count_key] = keyword_count
        record[matched_key] = matched_keywords


def summarize_fixation_by_condition(
    records: Iterable[dict[str, Any]],
    condition_key: str,
    *,
    count_key: str = "keyword_count",
    sort_key: Callable[[Any], Any] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate fixation metrics by condition value."""
    grouped_counts: dict[Any, list[int]] = defaultdict(list)

    for record in records:
        grouped_counts[record[condition_key]].append(int(record.get(count_key, 0) or 0))

    conditions = sorted(grouped_counts, key=sort_key) if sort_key else sorted(grouped_counts)
    summary_rows = []
    for condition in conditions:
        counts = grouped_counts[condition]
        total = len(counts)
        fixated = sum(count > 0 for count in counts)
        avg_keyword_count = sum(counts) / total if total else 0.0
        summary_rows.append(
            {
                "condition": condition,
                "num_responses": total,
                "fixated_count": fixated,
                "fixation_rate": round(fixated / total, 3) if total else 0.0,
                "avg_keyword_count": round(avg_keyword_count, 2),
                "max_keyword_count": max(counts) if counts else 0,
            }
        )

    return summary_rows


def generate_with_optional_steering(
    model: Any,
    prompt_text: str,
    *,
    hook_name: str,
    steering_vector: Any,
    scale_value: float,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    attempt_device: str,
    attempt_dtype: Any,
    prepend_bos: bool = True,
    stop_at_eos: bool = True,
    verbose: bool = False,
) -> str:
    """Generate text, optionally adding a steering vector at a hook point."""
    if torch is None:
        raise ImportError("torch is required for local steering generation")

    if str(model.cfg.device) != attempt_device:
        model.to(attempt_device)

    input_ids = model.to_tokens(prompt_text, prepend_bos=prepend_bos)
    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stop_at_eos": stop_at_eos,
        "prepend_bos": False,
        "verbose": verbose,
    }

    if scale_value == 0:
        with torch.no_grad():
            output_ids = model.generate(input_ids, **generate_kwargs)
    else:
        steering_tensor = steering_vector.to(attempt_dtype).to(attempt_device)

        def steering_hook(activation, hook):
            return activation + scale_value * steering_tensor

        with model.hooks(fwd_hooks=[(hook_name, steering_hook)]):
            with torch.no_grad():
                output_ids = model.generate(input_ids, **generate_kwargs)

    return model.tokenizer.decode(output_ids[0], skip_special_tokens=True)


def _strip_chat_template_tokens(raw_text: str) -> str:
    parts = raw_text.split("<start_of_turn>model\n")
    reply = parts[-1] if len(parts) > 1 else raw_text
    for token in ("<end_of_turn>", "<eos>"):
        reply = reply.replace(token, "")
    return reply.strip()
