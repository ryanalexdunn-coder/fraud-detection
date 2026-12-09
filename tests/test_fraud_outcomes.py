"""Business-outcome tests: run the real pipeline on the real data files.

These answer the questions fraud ops cares about: are confirmed fraud cases
flagged, how many fraud dollars land in the high-risk bucket, and are good
customers being wrongly flagged as high risk?
"""

import pytest

from analyze_fraud import load_inputs, score_transactions, summarize_results


@pytest.fixture(scope="module")
def scored():
    accounts, transactions, chargebacks = load_inputs()
    df = score_transactions(transactions, accounts)
    df["is_fraud"] = df["transaction_id"].isin(chargebacks["transaction_id"])
    return df


@pytest.fixture(scope="module")
def chargebacks():
    return load_inputs()[2]


def test_every_transaction_is_scored(scored):
    assert scored["risk_score"].notna().all()
    assert set(scored["risk_label"]) <= {"low", "medium", "high"}


def test_no_confirmed_fraud_is_labeled_low(scored):
    missed = scored[scored["is_fraud"] & (scored["risk_label"] == "low")]
    assert missed.empty, f"Fraud labeled low: {missed['transaction_id'].tolist()}"


def test_most_fraud_dollars_are_in_high_risk(scored, chargebacks):
    loss = scored.merge(chargebacks, on="transaction_id")
    caught = loss.loc[loss["risk_label"] == "high", "loss_amount_usd"].sum()
    total = loss["loss_amount_usd"].sum()
    assert caught / total >= 0.80, f"Only ${caught:,.2f} of ${total:,.2f} in high"


def test_no_good_customer_is_labeled_high(scored):
    false_positives = scored[~scored["is_fraud"] & (scored["risk_label"] == "high")]
    assert false_positives.empty, (
        f"Non-fraud labeled high: {false_positives['transaction_id'].tolist()}"
    )


def test_fraud_scores_higher_than_non_fraud_on_average(scored):
    fraud_avg = scored.loc[scored["is_fraud"], "risk_score"].mean()
    good_avg = scored.loc[~scored["is_fraud"], "risk_score"].mean()
    assert fraud_avg > good_avg


def test_high_risk_bucket_has_highest_chargeback_rate(scored, chargebacks):
    summary = summarize_results(scored, chargebacks).set_index("risk_label")
    assert "high" in summary.index, "No transactions labeled high at all"
    assert summary["chargeback_rate"].idxmax() == "high"


def test_good_customers_in_medium_go_to_manual_review(scored):
    # UK VIP travel bookings (50005, 50018) and the $560 purchase from an
    # account with chargeback history (50017): reviewed by a person, not blocked.
    flagged = scored.set_index("transaction_id").loc[[50005, 50018, 50017]]
    assert (flagged["risk_label"] == "medium").all()
    assert (flagged["action"] == "manual review").all()


def test_every_risk_label_has_a_matching_action(scored):
    expected = {"high": "priority review", "medium": "manual review", "low": "approve"}
    assert (scored["risk_label"].map(expected) == scored["action"]).all()


def test_summary_is_ranked_by_severity(scored, chargebacks):
    summary = summarize_results(scored, chargebacks)
    assert summary["risk_label"].tolist() == ["high", "medium", "low"]


def test_all_confirmed_fraud_is_labeled_high(scored):
    missed = scored[scored["is_fraud"] & (scored["risk_label"] != "high")]
    assert missed.empty, f"Fraud not labeled high: {missed['transaction_id'].tolist()}"


def test_gift_card_fraud_50008_is_now_high(scored):
    row = scored.set_index("transaction_id").loc[50008]
    assert row["risk_score"] == 60
    assert row["risk_label"] == "high"
