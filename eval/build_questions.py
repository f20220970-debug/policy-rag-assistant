"""Builds eval/questions.jsonl: 120 questions, 90 answerable and 30 not.

Answerable questions come from the corpus facts with paraphrased wording,
so the question rarely repeats the clause heading word for word.
Unanswerable ones ask about cover no policy has, or about insurers that
are not in the corpus but sound like ones that are.
"""
import json
import random
from pathlib import Path

PHRASES = {
    "ped_wait": ["How long before pre-existing conditions are covered under the {p} plan from {i}?",
                 "What is the PED waiting period in {i}'s {p} policy?"],
    "specific_wait": ["When does {i}'s {p} policy start paying for a hernia operation?",
                      "How many months must pass before knee replacement is covered by {i} {p}?"],
    "initial_wait": ["Is there a cooling-off period for illnesses in the first days of the {i} {p} policy, and how long is it?"],
    "room_rent": ["What is the daily room charge cap in {i}'s {p} plan?",
                  "How much hospital room rent per day does {i} {p} pay?"],
    "copay": ["What percentage of each claim do I pay myself under {i} {p}?",
              "Does the {i} {p} policy have a co-pay, and how much?"],
    "ambulance": ["How much does {i} {p} pay for an ambulance?"],
    "cataract_limit": ["What is the maximum payout for cataract surgery per eye under {i} {p}?"],
    "grace": ["If I renew {i} {p} late, how many days do I have?"],
    "free_look": ["How long can I return a new {i} {p} policy if I don't like it?"],
    "intimation": ["How early must I tell {i} about a claim under {p}?"],
    "baggage_delay": ["After how many hours of bag delay does {i} {p} pay for essentials?"],
    "trip_cancel": ["What is the maximum refund for a cancelled trip with {i} {p}?"],
    "passport_loss": ["How much does {i} {p} pay if I lose my passport abroad?"],
    "medical_deductible": ["What deductible applies to overseas medical claims under {i} {p}?"],
    "max_age": ["Up to what age can someone buy {i} {p}?"],
}
CIRCULAR_QS = {
    "circular_1": "Within how many days must an insurer settle a health claim after the last document?",
    "circular_2": "After how many years of continuous cover can an insurer no longer contest a claim for non-disclosure?",
    "circular_3": "How quickly must an insurer respond to a cashless authorisation request?",
    "circular_4": "When I switch insurers, do my served waiting periods carry over?",
    "circular_5": "How many days does an insurer have to resolve a grievance?",
    "circular_6": "For an emailed policy, when does the free look period start?",
    "circular_7": "What is the minimum stay that counts as hospitalisation?",
    "circular_8": "Above what amount must claim payouts go to a KYC-verified account?",
}
UNANSWERABLE = [
    "What is the dental treatment limit under {i} {p}?",
    "Does {i} {p} cover OPD consultations, and up to what amount?",
    "What is the no-claim bonus percentage in {i}'s {p} policy?",
    "How much does {i} {p} pay for bariatric surgery?",
    "What is the premium for a 35-year-old under {i} {p}?",
    "Does {i} {p} cover adventure sports injuries?",
]
FAKE_INSURERS = ["Kaveri Assurance", "Narmada Health", "Bluecrest Insurance", "Aravali General"]


def main(seed=5):
    rng = random.Random(seed)
    facts = [json.loads(l) for l in Path("corpus/docs/facts.jsonl").read_text(encoding="utf-8").splitlines()]
    policy_facts = [f for f in facts if f["insurer"]]
    rng.shuffle(policy_facts)
    qs = []
    for f in policy_facts[:82]:
        tmpl = rng.choice(PHRASES[f["key"]])
        qs.append({"question": tmpl.format(i=f["insurer"], p=f["product"]), "answerable": True,
                   "gold_clause": f["clause_id"], "gold_value": f["value"]})
    for f in facts:
        if f["key"] in CIRCULAR_QS:
            qs.append({"question": CIRCULAR_QS[f["key"]], "answerable": True,
                       "gold_clause": f["clause_id"], "gold_value": None})
    real = sorted({(f["insurer"], f["product"]) for f in policy_facts})
    for k in range(30):
        tmpl = UNANSWERABLE[k % len(UNANSWERABLE)]
        if k % 3 == 0:
            i, p = rng.choice(FAKE_INSURERS), rng.choice([x[1] for x in real])
            tmpl = rng.choice(PHRASES["ped_wait"] + PHRASES["copay"])
        else:
            i, p = rng.choice(real)
        qs.append({"question": tmpl.format(i=i, p=p), "answerable": False, "gold_clause": None, "gold_value": None})
    rng.shuffle(qs)
    for n, q in enumerate(qs, 1):
        q["id"] = f"q{n:03d}"
    Path("eval/questions.jsonl").write_text("\n".join(json.dumps(q) for q in qs) + "\n", encoding="utf-8")
    print(f"{len(qs)} questions, {sum(not q['answerable'] for q in qs)} unanswerable")


if __name__ == "__main__":
    main()
