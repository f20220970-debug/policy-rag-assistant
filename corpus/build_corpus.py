"""Builds a 40-document corpus: 32 health and travel policy wordings from
8 fictional insurers, plus 8 regulatory circulars. Everything is synthetic.

The policies are near-duplicates on purpose. Every insurer has a clause on
waiting periods, room rent and co-payment, so the retriever has to find the
right insurer's clause, not just the right topic. Writes the documents and
a facts file that the question set is built from.
"""
import json
import random
from pathlib import Path

INSURERS = ["Aranya General", "Bluepeak Insurance", "Cauvery Assurance", "Dhruva Health",
            "Everest Mutual", "Falcon Shield", "Godavari General", "Himgiri Insurance"]
PRODUCTS = {
    "Family Floater Health": "health",
    "Senior Citizen Health": "health",
    "Individual Health Plus": "health",
    "International Travel": "travel",
}

HEALTH_CLAUSES = [
    ("ped_wait", "Waiting period for pre-existing diseases",
     "Expenses related to the treatment of a pre-existing disease and its direct complications are excluded until the expiry of {v} months of continuous coverage after the date of inception of the first policy with us.",
     [24, 36, 48]),
    ("specific_wait", "Specified disease waiting period",
     "Expenses for cataract, hernia, joint replacement and benign prostatic hypertrophy are excluded until {v} months of continuous coverage have elapsed.",
     [12, 24]),
    ("initial_wait", "Initial waiting period",
     "Expenses for any illness contracted within {v} days from the first policy commencement date are excluded, except claims arising from an accident.",
     [30, 60]),
    ("room_rent", "Room rent limit",
     "Room, boarding and nursing expenses are payable up to {v} per cent of the sum insured per day. Where a higher category is chosen, all associated medical expenses are paid in proportion.",
     [1, 2]),
    ("copay", "Co-payment",
     "Each admissible claim is subject to a co-payment of {v} per cent, which the insured person bears.",
     [0, 10, 20]),
    ("ambulance", "Road ambulance",
     "Expenses on road ambulance services are payable up to Rs. {v} per hospitalisation.",
     [2000, 3000, 5000]),
    ("cataract_limit", "Cataract sub-limit",
     "Claims for cataract treatment are payable up to Rs. {v} per eye per policy year.",
     [25000, 40000, 60000]),
    ("grace", "Grace period",
     "A grace period of {v} days is allowed for renewal. Coverage is not available for the period for which no premium is received.",
     [15, 30]),
    ("free_look", "Free look period",
     "The policyholder may cancel a new policy within {v} days of receipt of the policy document if not satisfied with its terms.",
     [15, 30]),
    ("intimation", "Claim intimation",
     "Planned hospitalisation must be intimated at least {v} hours before admission. Emergency hospitalisation must be intimated within 24 hours of admission.",
     [48, 72]),
]
TRAVEL_CLAUSES = [
    ("baggage_delay", "Delay of checked-in baggage",
     "If checked-in baggage is delayed by more than {v} hours, the company pays for emergency purchases up to the limit in the schedule.",
     [6, 12]),
    ("trip_cancel", "Trip cancellation",
     "Non-refundable travel and accommodation costs are reimbursed up to Rs. {v} if the trip is cancelled because of the insured person's hospitalisation or death of an immediate family member.",
     [50000, 100000]),
    ("passport_loss", "Loss of passport",
     "Costs of obtaining a duplicate or fresh passport are payable up to Rs. {v}.",
     [15000, 25000]),
    ("medical_deductible", "Medical expenses deductible",
     "Each claim for medical expenses abroad is subject to a deductible of USD {v}.",
     [0, 50, 100]),
    ("max_age", "Maximum entry age",
     "Cover is available to persons aged up to {v} years on the date of departure.",
     [70, 80]),
    ("intimation", "Claim intimation",
     "Any event that may give rise to a claim must be notified to the assistance provider within {v} days.",
     [7, 30]),
]
CIRCULARS = [
    ("Settlement of health claims within thirty days", "Insurers shall settle or reject a health claim within 30 days of receipt of the last necessary document. Where a claim is delayed beyond this period, the insurer shall pay interest at 2 per cent above the bank rate."),
    ("Moratorium on health policies", "After 60 continuous months of coverage, no health claim shall be contested on grounds of non-disclosure or misrepresentation, except for established fraud."),
    ("Cashless authorisation timelines", "Insurers shall decide on a cashless authorisation request within one hour and on final discharge authorisation within three hours of the request from the hospital."),
    ("Portability of health policies", "A policyholder may port a policy to another insurer at renewal. Waiting periods already served shall be credited by the new insurer up to the sum insured of the previous policy."),
    ("Grievance redressal", "Insurers shall acknowledge a grievance within 3 days and resolve it within 14 days. Unresolved complaints may be escalated to the Insurance Ombudsman."),
    ("Free look period for electronic policies", "For policies issued electronically, the free look period shall be counted from the date the policyholder receives the policy document by email."),
    ("Standard definitions in health insurance", "Hospitalisation means admission for a minimum period of 24 consecutive in-patient care hours, except for listed day-care procedures."),
    ("Know your customer for claim payouts", "Claim payments above Rs. 1,00,000 shall be made only to a bank account verified through KYC in the name of the policyholder or nominee."),
]


def main(out="corpus/docs", seed=11):
    rng = random.Random(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    facts = []
    n = 0
    for insurer in INSURERS:
        for product, kind in PRODUCTS.items():
            clauses = HEALTH_CLAUSES if kind == "health" else TRAVEL_CLAUSES
            title = f"{insurer} {product} Policy Wording"
            doc_id = f"P{n + 1:02d}"
            lines = [title, "", "Section 1. Preamble",
                     f"1.1 This policy is a contract between {insurer} Limited and the policyholder named in the schedule."]
            for i, (key, heading, text, choices) in enumerate(clauses, 1):
                v = rng.choice(choices)
                clause_id = f"{doc_id}-{i + 1}.1"
                lines += ["", f"Section {i + 1}. {heading}", f"{i + 1}.1 " + text.format(v=f"{v:,}" if v >= 1000 else v)]
                facts.append({"doc_id": doc_id, "insurer": insurer, "product": product, "key": key,
                              "heading": heading, "value": v, "clause_id": clause_id})
            (out / f"{doc_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            n += 1
    for j, (title, body) in enumerate(CIRCULARS, 1):
        doc_id = f"C{j:02d}"
        (out / f"{doc_id}.txt").write_text(f"Circular: {title}\n\n1.1 {body}\n", encoding="utf-8")
        facts.append({"doc_id": doc_id, "insurer": None, "product": "circular", "key": f"circular_{j}",
                      "heading": title, "value": body, "clause_id": f"{doc_id}-1.1"})
        n += 1
    (out / "facts.jsonl").write_text("\n".join(json.dumps(f) for f in facts) + "\n", encoding="utf-8")
    print(f"wrote {n} documents to {out}")
    return n


if __name__ == "__main__":
    main()
