"""B3: holding-reply step. For each eval-40 complaint + its routed desk, return JSON
{desk, reply, needs_human}. Reports how many outputs are valid JSON with the right fields.
Cost: 40 calls (use the routed desk from the C3 answers; INVALID routes are skipped and counted invalid).
"""
import json, re
import pandas as pd
from common import call_llm, DESKS, MAX_CHARS, load_eval40

PROMPT = """You write the first holding reply for a lender's complaint desk.

Complaint:
\"\"\"
{narrative}
\"\"\"
Routed to desk: {desk}

Return ONLY a JSON object, no markdown, with exactly these fields:
{{"desk": "<the desk above>", "reply": "<2-3 sentence polite acknowledgement; promise a response, do not admit fault or promise outcomes>", "needs_human": <true or false>}}
Set needs_human to true if the complaint mentions legal action, threats, fraud, hardship or vulnerability."""


def valid(raw):
    s = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        j = json.loads(s)
    except Exception:
        return False, None
    ok = (isinstance(j, dict) and set(j) == {"desk", "reply", "needs_human"}
          and j["desk"] in DESKS and isinstance(j["reply"], str) and j["reply"].strip()
          and isinstance(j["needs_human"], bool))
    return bool(ok), j


if __name__ == "__main__":
    ev = load_eval40()
    routed = pd.read_csv("llm_eval40_answers.csv")[["complaint_id", "pred"]]
    ev = ev.merge(routed, on="complaint_id")
    rows = []
    for _, r in ev.iterrows():
        if r["pred"] not in DESKS:
            rows.append({"complaint_id": r["complaint_id"], "raw": "", "valid": False}); continue
        raw = call_llm(PROMPT.format(narrative=r["narrative"][:MAX_CHARS], desk=r["pred"]),
                       max_tokens=250)
        ok, _ = valid(raw)
        rows.append({"complaint_id": r["complaint_id"], "raw": raw, "valid": ok})
    out = pd.DataFrame(rows)
    out.to_csv("b3_replies.csv", index=False)
    print(f"Valid JSON with right fields: {out['valid'].sum()}/{len(out)}")
