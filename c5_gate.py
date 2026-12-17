"""C5: LLM task gate. Run after c3. Picks a misrouted complaint, saves the exact prompt/response (step 1),
then runs your corrected prompt on it (step 3). YOU write the critique (step 2) in gate/critique.md.

  python c5_gate.py pick            -> gate/01_original.md
  (edit PROMPT_V2 below based on your critique)
  python c5_gate.py fix             -> gate/03_corrected.md      (1 call)
"""
import sys, os
import pandas as pd
from common import call_llm, parse_desk, desk_list_str, MAX_CHARS
from c3_llm_router import PROMPT_V1

os.makedirs("gate", exist_ok=True)

# Edit after writing your critique. Example fixes: give desk definitions, say what to do on mixed
# complaints (route by the main product the customer is complaining about), require a short reason + final line.
PROMPT_V2 = """You are a complaint router for a lender. Choose the ONE desk that owns the main product
the customer is complaining about (not the one merely mentioned in passing).

Desks and what they handle:
- Credit reporting: errors on credit reports/scores, disputes with bureaus
- Debt collection: collectors, calls/letters about debts owed, validation of debts
- Cards: credit cards and prepaid cards
- Bank and transfers: checking/savings accounts, money transfers, virtual currency
- Mortgage: home loans, servicing, escrow, foreclosure
- Student loan: federal/private student loans and servicers
- Vehicle loan: auto loans and leases
- Other lending: payday, title, personal and advance loans, debt/credit management

Complaint:
\"\"\"
{narrative}
\"\"\"

Reply in exactly this format:
Reason: <one short sentence naming the product complained about>
Desk: <exactly one desk name from the list>"""


def pick():
    d = pd.read_csv("llm_eval40_answers.csv")
    wrong = d[d["true"] != d["pred"]]
    if len(wrong):
        r = wrong.iloc[0]
    else:
        r = d.iloc[0]
        print("All correct: pick the weakest-reason complaint yourself and edit gate/ manually.")
    open("gate/01_original.md", "w").write(
        f"# Complaint {r['complaint_id']} (true: {r['true']}, predicted: {r['pred']})\n\n"
        f"## Exact prompt\n```\n{r['prompt']}\n```\n\n## Exact response\n```\n{r['raw']}\n```\n")
    open("gate/picked_id.txt", "w").write(str(r["complaint_id"]))
    print("Saved gate/01_original.md. Now write gate/critique.md (>=2 specific weaknesses) in your own words.")


def fix():
    cid = open("gate/picked_id.txt").read().strip()
    ev = pd.read_csv("eval40.csv")
    r = ev[ev["complaint_id"].astype(str) == cid].iloc[0]
    prompt = PROMPT_V2.format(narrative=str(r["narrative"])[:MAX_CHARS])
    resp = call_llm(prompt, max_tokens=80)
    open("gate/03_corrected.md", "w").write(
        f"## Corrected prompt\n```\n{prompt}\n```\n\n## Response\n```\n{resp}\n```\n\nTrue desk: {r['desk']}\n")
    print(resp)


if __name__ == "__main__":
    {"pick": pick, "fix": fix}[sys.argv[1]]()
