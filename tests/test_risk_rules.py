"""Rule-level tests for the fraud risk score.

Approach: start from a "clean" transaction that has no red flags (score 0),
change ONE field at a time, and check the score moves in the right direction.
That isolates each rule so a failure points straight at the broken rule.
"""

import pytest

from risk_rules import label_risk, recommend_action, score_transaction


# A low-risk domestic purchase: safe device, small amount, normal activity,
# no failed logins, no chargeback history. Every rule should add 0 points.
CLEAN_TX = {
    "device_risk_score": 10,
    "is_international": 0,
    "amount_usd": 50,
    "velocity_24h": 1,
    "failed_logins_24h": 0,
    "prior_chargebacks": 0,
}


def score_with(**changes) -> int:
    """Score the clean transaction with a few fields changed."""
    return score_transaction({**CLEAN_TX, **changes})


# --- Baseline -----------------------------------------------------------------

def test_clean_transaction_scores_zero_and_low():
    assert score_transaction(CLEAN_TX) == 0
    assert label_risk(score_transaction(CLEAN_TX)) == "low"


# --- Existing checks ----------------------------------------------------------

def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_label_risk_exact_cutoffs():
    assert label_risk(29) == "low"
    assert label_risk(30) == "medium"
    assert label_risk(59) == "medium"
    assert label_risk(60) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


# --- Fix 1: device risk -------------------------------------------------------

def test_risky_device_adds_risk():
    assert score_with(device_risk_score=85) > score_with(device_risk_score=10)


def test_device_risk_never_lowers_score_as_it_rises():
    # Safe < somewhat risky < very risky. Catches "the riskiest tier is rewarded".
    safe = score_with(device_risk_score=10)
    medium = score_with(device_risk_score=55)
    risky = score_with(device_risk_score=85)
    assert safe < medium < risky


def test_device_risk_cutoff_at_70():
    # Crossing the 70 line must not make a transaction look safer.
    assert score_with(device_risk_score=70) > score_with(device_risk_score=69)


# --- Fix 2: international -----------------------------------------------------

def test_international_adds_risk():
    assert score_with(is_international=1) > score_with(is_international=0)


# --- Fix 3: velocity ----------------------------------------------------------

def test_high_velocity_adds_risk():
    assert score_with(velocity_24h=8) > score_with(velocity_24h=1)


def test_velocity_never_lowers_score_as_it_rises():
    normal = score_with(velocity_24h=1)
    elevated = score_with(velocity_24h=4)
    burst = score_with(velocity_24h=8)
    assert normal < elevated < burst


def test_velocity_cutoff_at_6():
    assert score_with(velocity_24h=6) > score_with(velocity_24h=5)


# --- Fix 4: prior chargebacks -------------------------------------------------

def test_prior_chargebacks_add_risk():
    assert score_with(prior_chargebacks=2) > score_with(prior_chargebacks=0)


def test_more_chargebacks_mean_more_risk():
    none = score_with(prior_chargebacks=0)
    one = score_with(prior_chargebacks=1)
    repeat = score_with(prior_chargebacks=3)
    assert none < one < repeat


# --- Whole-profile checks -----------------------------------------------------

def test_every_red_flag_present_is_high_risk():
    # Looks like real fraud in the data: bad device, foreign, big, bursty,
    # failed logins, chargeback history.
    fraud_like = {
        "device_risk_score": 85,
        "is_international": 1,
        "amount_usd": 1400,
        "velocity_24h": 8,
        "failed_logins_24h": 7,
        "prior_chargebacks": 2,
    }
    assert label_risk(score_transaction(fraud_like)) == "high"


@pytest.mark.parametrize(
    "red_flag",
    [
        {"device_risk_score": 85},
        {"is_international": 1},
        {"amount_usd": 1200},
        {"velocity_24h": 8},
        {"failed_logins_24h": 6},
        {"prior_chargebacks": 2},
    ],
)
def test_no_red_flag_ever_lowers_the_score(red_flag):
    # Any single red flag should add risk compared to the clean transaction.
    # Uses a mid-range starting point so a subtraction can't hide behind the 0 floor.
    start = {**CLEAN_TX, "device_risk_score": 55, "amount_usd": 600}
    assert score_transaction({**start, **red_flag}) > score_transaction(start)


def test_score_stays_between_0_and_100():
    worst = {
        "device_risk_score": 99,
        "is_international": 1,
        "amount_usd": 5000,
        "velocity_24h": 20,
        "failed_logins_24h": 20,
        "prior_chargebacks": 5,
    }
    assert 0 <= score_transaction(worst) <= 100
    assert 0 <= score_transaction(CLEAN_TX) <= 100


# --- Review policy: what happens to each label --------------------------------

def test_medium_risk_goes_to_manual_review_not_blocked():
    assert recommend_action("medium") == "manual review"


def test_low_risk_is_approved_and_high_risk_is_reviewed():
    assert recommend_action("low") == "approve"
    assert recommend_action("high") == "priority review"


# --- High-risk merchants (gift cards, crypto) ---------------------------------

@pytest.mark.parametrize("merchant", ["gift_cards", "crypto"])
def test_high_risk_merchant_adds_10_points(merchant):
    assert score_with(merchant_category=merchant) == score_with(merchant_category="grocery") + 10


def test_ordinary_merchant_adds_nothing():
    assert score_with(merchant_category="grocery") == 0
    assert score_with(merchant_category="travel") == 0


def test_gift_card_purchase_alone_is_still_approved():
    # A normal gift-card buyer with no other red flags should not be flagged.
    assert label_risk(score_with(merchant_category="gift_cards")) == "low"
