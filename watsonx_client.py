"""
watsonx_client.py
------------------
Thin wrapper around IBM watsonx.ai's foundation model inference API.

Two clients are provided:
  - WatsonxGraniteClient   -> text generation (prep packs, evaluations, reports)
  - WatsonxEmbeddingClient -> text embeddings (semantic retrieval over the
                               knowledge base; see rag_engine.py)

Both use the official `ibm-watsonx-ai` Python SDK and read credentials
that are passed in explicitly (per-request), falling back to environment
variables only as a local-development convenience.

IMPORTANT - credential scoping:
Earlier versions of this app wrote sidebar-entered credentials into
`os.environ`, which is a *process-global* dict. In a deployed, multi-user
Streamlit app, one visitor's API key would then be visible/usable by every
other concurrent session on that server process - a real security bug.
Both clients below accept credentials as constructor arguments so the
caller (app.py) can pass values from `st.session_state` (per-browser-tab)
instead. Environment variables / `.env` remain supported as a fallback for
local single-user development only.

Requires (via .env for local dev, or the app's sidebar per session):
    WATSONX_APIKEY          - Your IBM Cloud API key
    WATSONX_URL             - Regional endpoint, e.g. https://us-south.ml.cloud.ibm.com
    WATSONX_PROJECT_ID      - Your watsonx.ai Project ID
    WATSONX_MODEL_ID        - e.g. ibm/granite-4-h-small
    WATSONX_EMBED_MODEL_ID  - e.g. ibm/slate-125m-english-rtrvr (optional,
                               only needed for semantic retrieval mode)
"""

import os

try:
    from ibm_watsonx_ai import Credentials
    from ibm_watsonx_ai.foundation_models import ModelInference, Embeddings
    _SDK_AVAILABLE = True
except ImportError:
    _SDK_AVAILABLE = False


class WatsonxNotConfigured(Exception):
    pass


def _resolve(value: str, env_name: str, required: bool = True, default: str = None) -> str:
    """Prefer an explicitly-passed value; fall back to env var for local dev."""
    val = value or os.getenv(env_name, default)
    if required and not val:
        raise WatsonxNotConfigured(
            f"Missing {env_name}. Enter it in the sidebar, or set it in a local .env file."
        )
    return val


class WatsonxGraniteClient:
    """Wraps a single watsonx.ai foundation model for text generation."""

    def __init__(self, api_key: str = None, url: str = None,
                 project_id: str = None, model_id: str = None):
        if not _SDK_AVAILABLE:
            raise ImportError(
                "ibm-watsonx-ai is not installed. Run: pip install ibm-watsonx-ai"
            )

        self.api_key = _resolve(api_key, "WATSONX_APIKEY")
        self.url = _resolve(url, "WATSONX_URL")
        self.project_id = _resolve(project_id, "WATSONX_PROJECT_ID")
        self.model_id = _resolve(model_id, "WATSONX_MODEL_ID", required=False,
                                  default="ibm/granite-4-h-small")

        self.credentials = Credentials(url=self.url, api_key=self.api_key)

        self.params = {
            "decoding_method": "greedy",
            "max_new_tokens": 1200,
            "min_new_tokens": 1,
            "repetition_penalty": 1.05,
            "temperature": 0.7,
        }

        self.model = ModelInference(
            model_id=self.model_id,
            credentials=self.credentials,
            project_id=self.project_id,
            params=self.params,
        )

    def generate(self, prompt: str, max_new_tokens: int = None) -> str:
        params = dict(self.params)
        if max_new_tokens:
            params["max_new_tokens"] = max_new_tokens

        response = self.model.generate_text(prompt=prompt, params=params)
        # generate_text returns a plain string with the SDK's default settings
        return response


class WatsonxEmbeddingClient:
    """Wraps a watsonx.ai embedding model, used by rag_engine.py's semantic
    retrieval mode so retrieval - not just generation - actually runs
    against IBM's platform (in addition to the always-available local
    TF-IDF fallback, which requires no IBM credentials)."""

    def __init__(self, api_key: str = None, url: str = None,
                 project_id: str = None, model_id: str = None):
        if not _SDK_AVAILABLE:
            raise ImportError(
                "ibm-watsonx-ai is not installed. Run: pip install ibm-watsonx-ai"
            )

        self.api_key = _resolve(api_key, "WATSONX_APIKEY")
        self.url = _resolve(url, "WATSONX_URL")
        self.project_id = _resolve(project_id, "WATSONX_PROJECT_ID")
        self.model_id = _resolve(model_id, "WATSONX_EMBED_MODEL_ID", required=False,
                                  default="ibm/slate-125m-english-rtrvr")

        self.credentials = Credentials(url=self.url, api_key=self.api_key)
        self.model = Embeddings(
            model_id=self.model_id,
            credentials=self.credentials,
            project_id=self.project_id,
        )

    def embed(self, texts: list) -> list:
        """Returns a list of embedding vectors (list[list[float]]), one per
        input string. Batches internally via the SDK."""
        return self.model.embed_documents(texts=texts)

    def embed_query(self, text: str) -> list:
        return self.model.embed_query(text=text)


def generate_via_rest(prompt: str, max_new_tokens: int = 1200,
                       api_key: str = None, url: str = None,
                       project_id: str = None, model_id: str = None) -> str:
    """
    Reference REST fallback if you cannot install the ibm-watsonx-ai SDK.
    Not used by app.py by default -- kept here for environments where only
    `requests` is available.
    """
    import requests

    api_key = _resolve(api_key, "WATSONX_APIKEY")
    url = _resolve(url, "WATSONX_URL")
    project_id = _resolve(project_id, "WATSONX_PROJECT_ID")
    model_id = _resolve(model_id, "WATSONX_MODEL_ID", required=False,
                         default="ibm/granite-4-h-small")

    # Step 1: exchange API key for an IAM access token
    iam_resp = requests.post(
        "https://iam.cloud.ibm.com/identity/token",
        data={
            "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
            "apikey": api_key,
        },
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=30,
    )
    iam_resp.raise_for_status()
    access_token = iam_resp.json()["access_token"]

    # Step 2: call the text generation endpoint
    gen_resp = requests.post(
        f"{url}/ml/v1/text/generation?version=2024-05-31",
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json",
        },
        json={
            "model_id": model_id,
            "project_id": project_id,
            "input": prompt,
            "parameters": {
                "decoding_method": "greedy",
                "max_new_tokens": max_new_tokens,
                "repetition_penalty": 1.05,
            },
        },
        timeout=60,
    )
    gen_resp.raise_for_status()
    result = gen_resp.json()
    return result["results"][0]["generated_text"]
