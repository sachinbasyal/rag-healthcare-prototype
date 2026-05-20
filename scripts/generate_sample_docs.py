from pathlib import Path
from datetime import date

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

today = date.today().isoformat()

DOCS = [
  # Policy documents (8)
  ("policy_prior_authorization.md", "Policy: Prior Authorization", "Defines when prior authorization is required before services are rendered."),
  ("policy_claim_submission.md", "Policy: Claim Submission", "Defines claim filing requirements, deadlines, and validation checks."),
  ("policy_claim_denials.md", "Policy: Claim Denials", "Defines denial reasons, coding standards, and rework expectations."),
  ("policy_appeals_and_grievances.md", "Policy: Appeals and Grievances", "Defines appeal and grievance handling for fair and timely resolution."),
  ("policy_medical_necessity.md", "Policy: Medical Necessity", "Defines medical necessity criteria and supporting evidence requirements."),
  ("policy_out_of_network_coverage.md", "Policy: Out-of-Network Coverage", "Defines out-of-network eligibility, exceptions, and cost-sharing rules."),
  ("policy_referrals_and_precert.md", "Policy: Referrals and Precertification", "Defines referral and precertification requirements by service type."),
  ("policy_pharmacy_prior_auth.md", "Policy: Pharmacy Prior Authorization", "Defines medication prior authorization, step therapy, and exception workflow."),

  # SOP / workflow docs (6)
  ("sop_claim_intake_workflow.md", "SOP: Claim Intake Workflow", "Operational workflow for receiving, validating, and routing incoming claims."),
  ("sop_denial_review_workflow.md", "SOP: Denial Review Workflow", "Operational workflow to review denied claims and initiate corrective actions."),
  ("sop_appeal_triage_workflow.md", "SOP: Appeal Triage Workflow", "Operational workflow for triaging standard vs expedited appeals."),
  ("sop_provider_escalation.md", "SOP: Provider Escalation", "Operational workflow for provider escalations and callback SLAs."),
  ("sop_member_support_call_handling.md", "SOP: Member Support Call Handling", "Operational workflow for handling member calls on claim status and denials."),
  ("sop_document_quality_checks.md", "SOP: Document Quality Checks", "Operational workflow for quality checks and compliance on documentation."),

  # FAQ / job aids (4)
  ("faq_provider_billing.md", "FAQ: Provider Billing", "Frequently asked questions on provider billing, coding, and submission issues."),
  ("faq_member_claims.md", "FAQ: Member Claims", "Frequently asked questions on member claims, denials, and appeals."),
  ("job_aid_denial_code_mapping.md", "Job Aid: Denial Code Mapping", "Quick reference mapping denial codes to corrective actions."),
  ("job_aid_required_documents.md", "Job Aid: Required Documents", "Quick reference for required documents by request type."),

  # Templates (2)
  ("template_appeal_letter.md", "Template: Appeal Letter", "Template sections and language for submitting claim appeals."),
  ("template_medical_necessity_checklist.md", "Template: Medical Necessity Checklist", "Checklist template for medical necessity package completeness."),
]


def build_content(title: str, purpose: str, idx: int) -> str:
  # simple deterministic variations to make docs less identical
  review_days = 14 + (idx % 4) * 4      # 14,18,22,26
  appeal_days = 30 + (idx % 3) * 5      # 30,35,40
  ack_days = 3 + (idx % 3)              # 3,4,5
  expedited_hours = 48 + (idx % 2) * 24 # 48 or 72

  return f"""# {title}

## Purpose
{purpose}

## Scope
Applies to members, providers, and internal operations teams for standard and urgent processing scenarios.

## Definitions
- Appeal: A request to reconsider a decision on a claim or coverage.
- Grievance: A complaint about service quality or access not directly tied to claim payment.
- Prior Authorization: Pre-approval required before selected services or medications.

## Policy / Procedure Rules
1. Requests must include complete member/provider identifiers and service details.
2. Incomplete submissions are pended for documentation; unresolved pends may be closed administratively.
3. Decisions must be documented with rationale and traceable references to policy sections.
4. Denial communications should include corrective next steps and escalation channels.

## Exceptions
- Urgent/expedited handling applies when delay may risk member health.
- Retrospective review may be considered for emergency stabilization events.
- Out-of-network exceptions may apply when no in-network equivalent is reasonably available.

## Timelines / SLA
- Acknowledgement of receipt: within {ack_days} calendar days
- Standard review: within {review_days} business days
- Appeal resolution target: within {appeal_days} calendar days
- Expedited handling target: within {expedited_hours} hours

## Required Documentation
- Request form (or equivalent structured request)
- Clinical notes and supporting records (if applicable)
- Relevant coding/billing details
- Prior decision notice (for appeals)

## Denial/Decision Codes
- D001: Missing prior authorization
- D002: Incomplete supporting documentation
- D003: Service not covered under current policy
- D004: Duplicate submission detected

## Escalation Path
- Level 1: Operations Specialist
- Level 2: Clinical/Technical Reviewer
- Level 3: Appeals or Governance Committee

## Contact
- Provider Support: provider_support@example.org
- Member Support: member_support@example.org

## Last Updated
{today}
"""


def main():
  created = 0
  for i, (filename, title, purpose) in enumerate(DOCS, start=1):
      content = build_content(title, purpose, i)
      out_path = OUTPUT_DIR / filename
      out_path.write_text(content, encoding="utf-8")
      created += 1

  print(f"[OK] Generated {created} documents in: {OUTPUT_DIR.resolve()}")
  print("Sample files:")
  for f in sorted(OUTPUT_DIR.glob("*.md"))[:5]:
      print(f" - {f.name}")


if __name__ == "__main__":
  main()
