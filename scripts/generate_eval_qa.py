from pathlib import Path
import csv

OUTPUT_PATH = Path("data/qa/eval_qa.csv")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

QUESTIONS = [
  "Which services require prior authorization?",
  "What is the standard claim submission deadline after date of service?",
  "What are the top reasons a claim is denied?",
  "How long does the first-level appeal review take?",
  "What documents are required for a medical necessity review?",
  "When is an out-of-network exception allowed?",
  "What is the escalation path for urgent provider disputes?",
  "Who can submit an appeal on behalf of a member?",
  "Which denial code indicates missing prior authorization?",
  "What is the difference between grievance and appeal?",
  "What is the timeline for acknowledging an appeal receipt?",
  "What happens if claim data is incomplete at intake?",
  "Which referral scenarios require precertification?",
  "What pharmacy cases need prior authorization?",
  "What are valid reasons for expedited appeal handling?",
  "What is the resubmission window after denial correction?",
  "Which documents are mandatory for high-cost imaging requests?",
  "How should staff handle calls about denied emergency claims?",
  "Which role approves exception requests in the SOP?",
  "What quality checks are required before claim finalization?",
  "What member FAQ guidance is given for appeal status checks?",
  "How is duplicate claim detection handled?",
  "What supporting evidence is needed for retrospective authorization?",
  "Which job aid maps denial codes to corrective actions?",
  "What is the SLA for provider callback after escalation?",
  "What are the top compliance risks in documentation quality?",
  "How are urgent cases flagged in appeal triage?",
  "What template sections must be present in an appeal letter?",
  "What checklist items are required for medical necessity packages?",
  "When should a request be routed to clinical review?",
]

def main() -> None:
  with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as f:
      writer = csv.writer(f)
      writer.writerow(["qid", "question", "gold_sources"])
      for i, q in enumerate(QUESTIONS, start=1):
          writer.writerow([i, q, ""])  # leave gold_sources blank initially

  print(f"[OK] Created starter eval file: {OUTPUT_PATH.resolve()}")
  print("[INFO] Next step: fill gold_sources after first retrieval pass.")
  print("       Expected format per row example:")
  print('       policy_prior_authorization.md::p1::c0')
  print('       or multiple: docA::p1::c0,docB::p2::c1')

if __name__ == "__main__":
  main()
