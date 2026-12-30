"""Plain-language summaries for commonly encountered 835 codes.

Check new entries against the maintained X12 lists. Unmapped codes are
reported as received so the user can look them up in the source lists.
"""

ADJUSTMENT_CODES_URL = "https://x12.org/codes/claim-adjustment-reason-codes"
REMARK_CODES_URL = "https://x12.org/codes/remittance-advice-remark-codes"
PROVIDER_ADJUSTMENT_CODES_URL = "https://x12.org/codes/provider-adjustment-reason-codes"
CODE_MAP_VERSION = "paper-remittance-subset-2026-12-30"

_ADJUSTMENTS = {
    "1": "Amount applied to the deductible.",
    "2": "Coinsurance for the service.",
    "3": "Copay for the service.",
    "16": "Claim details are incomplete or contain an error. Check the accompanying remark code.",
    "18": "The payer identified a duplicate claim or service.",
    "23": "An earlier payer's decision affected this amount.",
    "29": "The payer received the claim after its filing deadline.",
    "45": "The billed charge exceeded the applicable fee or contracted amount.",
    "50": "The payer did not cover the service under its medical-necessity criteria.",
    "96": "The plan did not cover these charges. Check the accompanying remark code.",
    "97": "The payment for another service already includes this benefit.",
    "109": "The payer says the claim should go to another payer or contractor.",
    "197": "Required authorization or notification was missing.",
    "204": "The patient's current plan does not cover this service, equipment, or drug.",
}

_REMARKS = {
    "M20": "The procedure code is missing, incomplete, or invalid.",
    "MA18": "The payer is forwarding the claim to the patient's supplemental insurer.",
    "N115": "The decision used a Local Coverage Determination.",
    "N130": "The plan's benefit documents explain the restrictions on this service.",
}


_GROUP_REASON = {
    ("CO", "45"): "Contractual adjustment to the fee or contracted amount.",
    ("PR", "1"): "Deductible.",
    ("PR", "2"): "Coinsurance.",
    ("PR", "3"): "Copayment.",
    ("CO", "97"): "Included in the payment for another service.",
}
_PROVIDER_REASONS = {"FB": "Forward balance.", "WO": "Overpayment recovery.", "L6": "Interest on a payment."}


def explain_adjustment(code: str, group: str | None = None) -> str:
    if group and (label := _GROUP_REASON.get((group, code))):
        return label
    return _ADJUSTMENTS.get(code, "Unmapped adjustment code. Check the X12 code list.")


def explain_remark(code: str) -> str:
    return _REMARKS.get(code, "Unmapped remark code. Check the X12 code list.")


def explain_provider_adjustment(code: str) -> str:
    return _PROVIDER_REASONS.get(code, "Unmapped provider adjustment code. Check the X12 code list.")
