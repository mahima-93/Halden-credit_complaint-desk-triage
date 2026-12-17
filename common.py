"""Shared helpers: config, data loading, splits, LLM calls with a call counter."""
import os, re, json, time, hashlib
import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split, StratifiedGroupKFold

try:
    from dotenv import load_dotenv
    load_dotenv()          # reads .env (GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY)
except ImportError:
    pass

# ---------------- CONFIG CELL: edit here (free-tier model names change) ----------------
CONFIG = {
    "default":  {"provider": "groq",       "model": "openai/gpt-oss-120b"},   # Groq first priority (llama-3.x were retired 16 Aug 2026)
    "second":   {"provider": "groq",       "model": "openai/gpt-oss-20b"},        # separate Groq rate-limit bucket; also the A2 screen model
    "fallback": {"provider": "gemini",     "model": "gemini-3.8-flash"},          # last resort, only if you have a key
    "fallback2": {"provider": "openrouter", "model": "meta-llama/llama-3.3-70b-instruct:free"},
}
KEY_ENV = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
RETRY_STATUS = {429, 500, 502, 503, 504}   # transient: back off and retry
DEAD_MODELS = set(["gemini-2.8-flash"])   # models that returned 404/not-found this run: skipped so they stop costing counted calls
LAST_USED = {"role": "second", "provider": "groq", "model": "openai/gpt-oss-20b"}   # which model answered the latest call
# Daily request limits: write down what each provider's limits screen shows on Day 1.
DAILY_LIMITS = {"gemini": None, "groq": None, "openrouter": 50}
CALL_CAP = int(os.getenv("CALL_CAP", "50"))   # tier C=50, B=100, A=150 (hard caps)
# ---------------------------------------------------------------------------------------

SEED = 42
DESKS = ["Credit reporting", "Debt collection", "Cards", "Bank and transfers",
         "Mortgage", "Student loan", "Vehicle loan", "Other lending"]
MAX_CHARS = 3000          # truncate long narratives sent to an LLM
CALL_LOG = "calls_log.jsonl"
CACHE_FILE = "llm_cache.jsonl"


def _load_cache():
    if not os.path.exists(CACHE_FILE):
        return {}
    out = {}
    with open(CACHE_FILE) as f:
        for line in f:
            try:
                j = json.loads(line); out[j["k"]] = j["text"]
            except Exception:
                pass
    return out


# ---------------- data ----------------
def load_sample(path="halden_sample.csv"):
    df = pd.read_csv(path)
    df["narrative"] = df["narrative"].fillna("").astype(str)
    return df


def split_stratified(df, seed=SEED):
    """80/20 split, stratified by desk."""
    return train_test_split(df, test_size=0.2, random_state=seed, stratify=df["desk"])


def split_grouped(df, seed=SEED):
    """80/20 split where narratives sharing the same first 60 chars stay on one side."""
    groups = df["narrative"].str[:60].str.lower().str.strip()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_idx, te_idx = next(sgkf.split(df, df["desk"], groups))
    return df.iloc[tr_idx], df.iloc[te_idx]


def load_eval40(path="eval40.csv"):
    """Output of make_eval40.py. Adjust the filename/columns if the script differs."""
    df = pd.read_csv(path)
    df["narrative"] = df["narrative"].fillna("").astype(str)
    return df


# ---------------- call counter ----------------
def calls_used():
    if not os.path.exists(CALL_LOG):
        return 0
    with open(CALL_LOG) as f:
        return sum(1 for _ in f)


def _log_call(role, provider, model, ok):
    with open(CALL_LOG, "a") as f:
        f.write(json.dumps({"t": time.time(), "role": role, "provider": provider,
                            "model": model, "ok": ok}) + "\n")


# ---------------- LLM ----------------
def _post(role, system, prompt, temperature, max_tokens):
    cfg = CONFIG[role]
    p, m = cfg["provider"], cfg["model"]
    if p == "gemini":
        key = os.environ["GEMINI_API_KEY"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={key}"
        body = {"contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        r = requests.post(url, json=body, timeout=60)
        return p, m, r, lambda j: j["candidates"][0]["content"]["parts"][0]["text"]
    base = {"groq": "https://api.groq.com/openai/v1/chat/completions",
            "openrouter": "https://openrouter.ai/api/v1/chat/completions"}[p]
    key = os.environ["GROQ_API_KEY" if p == "groq" else "OPENROUTER_API_KEY"]
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": prompt}]
    body = {"model": m, "messages": msgs, "temperature": temperature, "max_tokens": max_tokens}
    if p == "groq" and m.startswith("openai/gpt-oss"):
        body["max_tokens"] = max_tokens + 400        # reasoning tokens count against the limit
        body["reasoning_effort"] = "low"
        body["include_reasoning"] = False
    r = requests.post(base, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=60)
    return p, m, r, lambda j: j["choices"][0]["message"]["content"]


def call_llm(prompt, role="default", system=None, temperature=0.0, max_tokens=64, retries=2):
    """One LLM call with retry + automatic fallback. EVERY HTTP attempt is counted against CALL_CAP.

    Order tried: the requested role first, then the other configured roles (Groq models before Gemini/OpenRouter).
    Transient errors (429/5xx/timeouts) are retried with backoff on the same model, then the next model is tried.
    Roles whose provider key is missing from .env are skipped. The model that answered is in LAST_USED
    and in calls_log.jsonl.
    """
    # Identical request already answered? Reuse it: no HTTP call is made, so nothing is spent.
    ck = hashlib.sha256(json.dumps([system, prompt, temperature, max_tokens, CONFIG[role]], sort_keys=True).encode()).hexdigest()
    cache = _load_cache()
    if ck in cache:
        return cache[ck]
    chain = [role] + [r for r in ("default", "second", "fallback", "fallback2") if r != role]
    last_err = "no provider has a key in .env"
    for r_name in chain:
        cfg = CONFIG[r_name]
        if not os.getenv(KEY_ENV[cfg["provider"]]) or cfg["model"] in DEAD_MODELS:
            continue
        for attempt in range(retries + 1):
            if calls_used() >= CALL_CAP:
                raise RuntimeError(f"Call cap {CALL_CAP} reached. Stop, or raise CALL_CAP for the next tier.")
            try:
                p, m, r, extract = _post(r_name, system, prompt, temperature, max_tokens)
            except requests.RequestException as e:      # timeout / connection reset
                _log_call(r_name, cfg["provider"], cfg["model"], False)
                last_err = f"{cfg['provider']} network error: {e}"
                time.sleep(3 * (attempt + 1))
                continue
            _log_call(r_name, p, m, r.ok)
            if r.ok:
                try:
                    text = extract(r.json()).strip()
                except (KeyError, IndexError, ValueError):
                    text = ""
                LAST_USED.update(role=r_name, provider=p, model=m)
                if text:
                    with open(CACHE_FILE, "a") as cf:
                        cf.write(json.dumps({"k": ck, "text": text}) + "\n")
                if p == "groq":
                    time.sleep(2.1)      # stay under Groq free-tier 30 requests/min, avoids wasted 429 calls
                return text
            last_err = f"{p}/{m} error {r.status_code}: {r.text[:200]}"
            if r.status_code in RETRY_STATUS and attempt < retries:
                time.sleep(5 * (2 ** attempt))           # 5s, 10s
                continue
            print(f"[call_llm] {last_err} -> trying next model")
            if r.status_code in (400, 404) and "model" in r.text.lower():
                DEAD_MODELS.add(cfg["model"])            # do not try this model again this run
                print(f"[call_llm] '{cfg['model']}' marked unusable. Fix its name in CONFIG at the top of common.py.")
            break
    raise RuntimeError(f"All providers failed. Last error: {last_err}")


# ---------------- routing helpers ----------------
def parse_desk(text):
    """Return a desk only if the output is exactly one of the eight desks (case-insensitive)."""
    t = re.sub(r"[\"'`.\s]+$|^[\"'`\s]+", "", text.strip())
    for d in DESKS:
        if t.lower() == d.lower():
            return d
    return None


def desk_list_str():
    return "\n".join(f"- {d}" for d in DESKS)


def metrics_table(rows):
    """rows: list of dicts -> markdown table."""
    return pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f")