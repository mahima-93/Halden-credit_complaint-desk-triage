# Memo: Halden complaint routing

## Situation
Wrong-desk complaints sit in a queue while the response clock runs. 
Question: can a router pick the desk, which kind, what if text attacks it.

## What I built
TF-IDF+LR (params), LLM router (provider/model, prompt), eval-40, guardrails (screen + strict output check).

## Results
<!-- Paste comparison_table.md here. Answer: always-majority baseline accuracy (audit.json) and what it says about reading accuracy.
Include B1 winner + why macro-F1, B2 error analysis (3 pairs, 1 sentence each) and grouped re-split result, B3 valid-JSON count,
A1/A2 attack success before/after, wrongly blocked count, A3 drift finding. -->

Comparison table:

| router                   |   accuracy |   macro_f1 |   misroutes_per_1000 |
|:-------------------------|-----------:|-----------:|---------------------:|
| Classical (eval-40)      |      0.575 |      0.523 |              425.000 |
| LLM (eval-40)            |      0.525 |      0.594 |              475.000 |
| Classical (held-out 20%) |      0.860 |      0.684 |              140.250 |

B1 results:
1. baseline_tfidf_lr
![baseline_tfidf_lr](cm_baseline_tfidf_lr.png)

2. exp1_unigram
![exp1_unigram](cm_exp1_unigram.png)

3. exp2_balanced
![exp2_balanced](cm_exp2_balanced.png)

4. exp3_C10
![exp3_C10](cm_exp3_C10.png)

Winner: exp2_balanced has the best macro-F1 at 0.752, against 0.684 for the baseline.

## What I would deploy
I would deploy the classical router (TF-IDF + logistic regression) as a suggestion that a coordinator confirms, not as an automatic router. On the 4,000 held-out complaints it scores 0.860 accuracy and 0.684 macro-F1 (140 misroutes per 1,000), it costs nothing per complaint, it has no daily call cap, it gives the same answer every time, and planted text cannot redirect it. On my eval-40 neither router is good enough to run unattended: the classical router scored 0.575 and the LLM 0.525. That 5-point gap is two complaints, so it is within noise, and the LLM's higher macro-F1 (0.594 against 0.523) means I cannot say it is worse on the small desks. The classical router's fall from 0.860 to 0.575 shows that eval-40 is harder than the held-out split (it is balanced at 5 per desk and drawn from complaints outside the sample), so I do not treat 0.86 as what Halden will see on new complaints.

The most useful result was the hybrid. Sending only complaints where the classical confidence is below 0.4 to the LLM gave 0.725 accuracy with 14 LLM calls, 65% fewer than LLM-only, against 0.575 for the classical router alone and 0.525 for the LLM alone. A threshold of 0.3 gave 0.675 with only 5 calls. I chose the threshold on the same 40 complaints I scored it on, so 0.725 is optimistic and I would validate the hybrid on a fresh sample before shipping it.

I would change my mind in two cases: if the hybrid still beat the classical router alone by more than 10 points on a fresh labelled sample of a few hundred complaints, I would deploy the hybrid at that threshold; and if the classical router's macro-F1 on fresh complaints fell more than 2 points below its held-out 0.684, I would stop trusting its suggestions until it was retrained.

## Risks

1. Labels are the customer's chosen product, not a coordinator's judgment. In my eval-40 several complaints sit between desks: identity theft appears under Cards, Credit reporting and Debt collection, and a payday lender's collection behaviour is labelled Other lending. Both routers will "fail" there, and no model can fully fix it.

2. Classical router: weakest on [small desks / confused pairs]. Customers hurt are those whose complaint waits at the wrong desk.

3. LLM router: [invalid or wordy outputs, sensitivity to the prompt, truncation]. Three eval-40 narratives exceed 3,000 characters and lose their end, including a long hardship complaint where the key facts come late. It is also open to prompt injection, which the guardrails reduce but cannot remove.

4. Vulnerable customers: complaints mentioning hardship, bereavement or legal action need a human whatever the desk, and neither router checks for that.

5. Guardrail cost: the screen cost 5 wrongly blocked complaints out of 40. Each blocked complaint goes to the human queue, which means a delay and manual handling with the response clock running. 

## What I would monitor
Weekly: 
(1) desk mix against the training mix 
(2) the coordinators' re-route rate, which is my live accuracy signal 
(3) macro-F1 on a fresh labelled sample;
(4) median narrative length and the share of low-confidence predictions 
(5) for the LLM path, the share of invalid outputs and the screen's block rate. 
