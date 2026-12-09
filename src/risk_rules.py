from __future__ import annotations

from typing import Dict

HIGH_RISK_MERCHANTS = {"gift_cards", "crypto"}


def score_transaction(tx: Dict) -> int:
    """Return a simple fraud risk score from 0 to 100."""
    score = 0

    # Riskier devices add more risk.
    if tx["device_risk_score"] >= 70:
        score += 25
    elif tx["device_risk_score"] >= 40:
        score += 10

    # International transactions add risk.
    if tx["is_international"] == 1:
        score += 15

    # High purchase amounts should matter.
    if tx["amount_usd"] >= 1000:
        score += 25
    elif tx["amount_usd"] >= 500:
        score += 10

    # Bursts of activity (high velocity) add risk.
    if tx["velocity_24h"] >= 6:
        score += 20
    elif tx["velocity_24h"] >= 3:
        score += 5

    # Prior login failures can signal account takeover.
    if tx["failed_logins_24h"] >= 5:
        score += 20
    elif tx["failed_logins_24h"] >= 2:
        score += 10

    # Prior chargeback history adds risk.
    if tx["prior_chargebacks"] >= 2:
        score += 20
    elif tx["prior_chargebacks"] == 1:
        score += 5

    # Gift cards and crypto are common ways to cash out stolen funds.
    if tx.get("merchant_category") in HIGH_RISK_MERCHANTS:
        score += 10

    return max(0, min(score, 100))


def label_risk(score: int) -> str:
    if score >= 60:
        return "high"
    if score >= 30:
        return "medium"
    return "low"


# What the fraud team does with each risk label.
# Medium-risk transactions go to a person for manual review rather than being
# blocked, so good customers who look unusual are not turned away.
RISK_ACTIONS = {
    "high": "priority review",
    "medium": "manual review",
    "low": "approve",
}


def recommend_action(label: str) -> str:
    return RISK_ACTIONS[label]
