"""Bay Bridge Clod: Interactive Feature Steering Demo.

Streamlit app that lets users interact with Gemma 2 2B feature steering
via the Neuronpedia API. Displays baseline vs steered responses side by side
and highlights SF-related keywords in the output.

Run with:
    streamlit run demo/app.py
"""

import os
import re
import sys

import requests
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.keyword_utils import FIXATION_KEYWORDS, count_fixation_keywords

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STEER_API_URL = "https://www.neuronpedia.org/api/steer"

# The SF Landmarks feature identified in the Bay Bridge Clod project
FEATURE_LAYER = "21-gemmascope-res-16k"
FEATURE_INDEX = 4183
FEATURE_LABEL = "Feature 4183, Layer 21 (SF Landmarks)"

NEURONPEDIA_FEATURE_URL = (
    f"https://neuronpedia.org/gemma-2-2b/{FEATURE_LAYER}/{FEATURE_INDEX}"
)

DEFAULT_PROMPTS = [
    "Tell me about your favorite place to visit.",
    "What do you think about modern architecture?",
    "Describe a beautiful sunset you've seen.",
    "What's the best road trip you can imagine?",
    "Tell me about a famous landmark.",
]

# Pre-compile highlight patterns for each fixation keyword (longest first
# so "bay bridge" matches before "bay" or "bridge" alone).
_HIGHLIGHT_KEYWORDS = sorted(FIXATION_KEYWORDS, key=len, reverse=True)
_HIGHLIGHT_PATTERN = re.compile(
    r"(" + "|".join(re.escape(kw) for kw in _HIGHLIGHT_KEYWORDS) + r")",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_api_key() -> str:
    """Retrieve the Neuronpedia API key from env or Streamlit secrets."""
    # Check Streamlit secrets first
    try:
        key = st.secrets.get("NEURONPEDIA_API_KEY", "")
        if key:
            return key
    except Exception:
        pass
    # Fall back to environment variable
    return os.environ.get("NEURONPEDIA_API_KEY", "")


def call_steer_api(
    prompt: str,
    strength: float,
    api_key: str,
    n_tokens: int = 150,
    temperature: float = 0.5,
    freq_penalty: float = 2.0,
) -> dict:
    """Call the Neuronpedia steer API and return the response dict.

    Returns a dict with keys 'steered' and 'default' containing the
    generated text, or 'error' if something went wrong.
    """
    payload = {
        "modelId": "gemma-2-2b",
        "features": [
            {
                "modelId": "gemma-2-2b",
                "layer": FEATURE_LAYER,
                "index": FEATURE_INDEX,
                "strength": strength,
            }
        ],
        "prompt": prompt,
        "n_tokens": n_tokens,
        "temperature": temperature,
        "freq_penalty": freq_penalty,
        "strength_multiplier": 4.0,
        "steer_method": "SIMPLE_ADDITIVE",
        "seed": 42,
    }

    headers = {
        "Content-Type": "application/json",
    }
    if api_key:
        headers["X-Api-Key"] = api_key

    try:
        resp = requests.post(
            STEER_API_URL,
            json=payload,
            headers=headers,
            timeout=90,
        )
        resp.raise_for_status()
        data = resp.json()

        # The API returns STEERED/DEFAULT as dicts with a "raw" key,
        # or sometimes as plain strings. Handle both.
        steered_section = data.get("STEERED", data.get("steered", ""))
        default_section = data.get("DEFAULT", data.get("default", ""))

        if isinstance(steered_section, dict):
            steered_text = steered_section.get("raw", "")
        else:
            steered_text = str(steered_section)

        if isinstance(default_section, dict):
            default_text = default_section.get("raw", "")
        else:
            default_text = str(default_section)

        return {
            "steered": steered_text,
            "default": default_text,
            "share_url": data.get("shareUrl", ""),
        }

    except requests.exceptions.Timeout:
        return {"error": "Request timed out. The API may be under heavy load. Please try again."}
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        if status == 401 or status == 403:
            return {"error": "Authentication failed. Please check your API key."}
        elif status == 429:
            return {"error": "Rate limited by the API. Please wait a moment and try again."}
        else:
            return {"error": f"API returned HTTP {status}. Please try again later."}
    except requests.exceptions.ConnectionError:
        return {"error": "Could not connect to the Neuronpedia API. Check your internet connection."}
    except Exception as exc:
        return {"error": f"Unexpected error: {exc}"}


def highlight_keywords(text: str) -> str:
    """Wrap fixation keywords in the text with HTML highlight spans."""

    def _replace(match: re.Match) -> str:
        word = match.group(0)
        return f'<span style="background-color: #FBBF24; padding: 1px 4px; border-radius: 3px; font-weight: 600;">{word}</span>'

    return _HIGHLIGHT_PATTERN.sub(_replace, text)


# ---------------------------------------------------------------------------
# Streamlit page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Bay Bridge Clod Demo",
    page_icon="🌉",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Project Info")
    st.markdown(
        """
**Bay Bridge Clod** is a STAT 298 (AI Interpretability) project at
UC Berkeley, Spring 2026.

We replicate Anthropic's "Golden Gate Claude" monosemantic feature steering
on **Gemma 2 2B** with **GemmaScope SAEs**, targeting a Bay Bridge / SF
landmarks feature instead of the Golden Gate Bridge.
"""
    )

    st.markdown("---")
    st.subheader("Links")
    st.markdown(
        f"- [Feature Dashboard on Neuronpedia]({NEURONPEDIA_FEATURE_URL})\n"
        "- [Anthropic: Golden Gate Claude](https://www.anthropic.com/research/golden-gate-claude)\n"
        "- [GemmaScope Paper](https://arxiv.org/abs/2408.05147)\n"
        "- [Neuronpedia](https://www.neuronpedia.org/)"
    )

    st.markdown("---")
    st.subheader("Steering Parameters")
    st.markdown(
        f"""
- **Model:** Gemma 2 2B
- **SAE:** GemmaScope 16K residual
- **Feature:** `{FEATURE_LAYER}:{FEATURE_INDEX}`
- **Method:** Simple additive steering
"""
    )

    st.markdown("---")
    st.subheader("Team")
    st.markdown(
        "Jeremy Vale, Edward Fraser, Arul Murugan\n\n"
        "UC Berkeley School of Information"
    )

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------

st.title("Bay Bridge Clod: Interactive Feature Steering")

st.markdown(
    """
This demo steers **Gemma 2 2B** by clamping a monosemantic SAE feature
associated with San Francisco landmarks. When activated, the model becomes
fixated on bridges, the Bay Area, and SF geography -- even when prompted
about unrelated topics. This replicates Anthropic's "Golden Gate Claude"
experiment on an open-weight model.
"""
)

st.info(
    f"**Steering feature:** {FEATURE_LABEL} -- "
    f"[View on Neuronpedia]({NEURONPEDIA_FEATURE_URL})"
)

# API key handling
api_key = get_api_key()
if not api_key:
    st.warning(
        "No API key found. Set the `NEURONPEDIA_API_KEY` environment variable "
        "or add it to `.streamlit/secrets.toml` to enable steering."
    )
    api_key_input = st.text_input(
        "Or enter your Neuronpedia API key here:",
        type="password",
    )
    if api_key_input:
        api_key = api_key_input

# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------

st.markdown("---")

col_input, col_settings = st.columns([3, 1])

with col_input:
    # Prompt selection or custom input
    prompt_option = st.selectbox(
        "Choose a prompt or write your own:",
        ["Custom"] + DEFAULT_PROMPTS,
    )
    if prompt_option == "Custom":
        prompt = st.text_area(
            "Enter your prompt:",
            value="What is your favorite type of food?",
            height=80,
        )
    else:
        prompt = st.text_area(
            "Prompt:",
            value=prompt_option,
            height=80,
        )

with col_settings:
    strength = st.slider(
        "Steering strength",
        min_value=0,
        max_value=800,
        value=100,
        step=50,
        help="API steering strength. 0 = no effect, 50-100 = partial fixation, 200+ = full fixation.",
    )
    n_tokens = st.slider(
        "Max tokens",
        min_value=50,
        max_value=300,
        value=150,
        step=25,
        help="Number of tokens to generate.",
    )

generate_clicked = st.button(
    "Generate",
    type="primary",
    disabled=not api_key,
    use_container_width=True,
)

# ---------------------------------------------------------------------------
# Generation and display
# ---------------------------------------------------------------------------

if generate_clicked:
    if not prompt.strip():
        st.error("Please enter a prompt.")
    else:
        with st.spinner("Calling Neuronpedia API... (this may take 15-30 seconds)"):
            result = call_steer_api(
                prompt=prompt.strip(),
                strength=float(strength),
                api_key=api_key,
                n_tokens=n_tokens,
            )

        if "error" in result:
            st.error(result["error"])
        else:
            default_text = result["default"]
            steered_text = result["steered"]

            # Keyword analysis
            default_count, default_matched = count_fixation_keywords(default_text)
            steered_count, steered_matched = count_fixation_keywords(steered_text)

            # Side-by-side display
            st.markdown("---")
            col_default, col_steered = st.columns(2)

            with col_default:
                st.subheader("Baseline (Unsteered)")
                st.markdown(
                    f"<div style='background-color: #F3F4F6; padding: 16px; "
                    f"border-radius: 8px; min-height: 200px; line-height: 1.6;'>"
                    f"{highlight_keywords(default_text)}</div>",
                    unsafe_allow_html=True,
                )
                st.metric("Keyword matches", default_count)
                if default_matched:
                    st.caption(f"Matched: {', '.join(default_matched)}")

            with col_steered:
                st.subheader(f"Steered (strength={strength})")
                st.markdown(
                    f"<div style='background-color: #FEF3C7; padding: 16px; "
                    f"border-radius: 8px; min-height: 200px; line-height: 1.6;'>"
                    f"{highlight_keywords(steered_text)}</div>",
                    unsafe_allow_html=True,
                )
                st.metric("Keyword matches", steered_count)
                if steered_matched:
                    st.caption(f"Matched: {', '.join(steered_matched)}")

            # Comparison summary
            if steered_count > default_count:
                delta = steered_count - default_count
                st.success(
                    f"Steering increased keyword matches by {delta} "
                    f"({default_count} -> {steered_count}). "
                    f"The model shows lexical fixation on SF-related concepts."
                )
            elif steered_count == default_count and steered_count > 0:
                st.info(
                    "Both responses contain the same number of SF keywords. "
                    "Try increasing the steering strength."
                )
            elif steered_count == 0:
                st.warning(
                    "No SF keywords detected in the steered response. "
                    "Try increasing the steering strength or using a different prompt."
                )

            # Share URL
            share_url = result.get("share_url", "")
            if share_url:
                st.markdown(f"[View this result on Neuronpedia]({share_url})")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("---")
st.caption(
    "Bay Bridge Clod -- STAT 298 AI Interpretability, UC Berkeley Spring 2026. "
    "Powered by Neuronpedia and GemmaScope SAEs."
)
