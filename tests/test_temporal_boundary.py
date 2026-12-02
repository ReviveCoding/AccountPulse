"""Strict cutoff and encoder behavior for customers with no previous purchase."""
import pandas as pd
import pytest
import torch

from accountpulse.temporal import TemporalTransformer, make_sequences


@pytest.mark.parametrize("unit,timezone", [("ns", None), ("us", "UTC")])
def test_empty_purchase_history_is_padded_and_scores_as_head_bias(unit, timezone):
    dates = pd.date_range("2020-01-01", periods=22, tz=timezone).as_unit(unit)
    baskets = pd.DataFrame(
        {
            "customer_id": "client",
            "invoice_date": dates,
            "positive_spend": 1,
            "item_count": 1,
            "distinct_products": 1,
            "cancellation_signal": 0,
        }
    )
    snapshots = pd.DataFrame(
        {"customer_id": "client", "cutoff": [dates[0] - pd.Timedelta(days=1), *dates]}
    )
    events, masks = make_sequences(baskets, snapshots)
    assert masks.sum(axis=1).tolist() == [0, *range(20), 20, 20]
    assert not events[:2].any()
    model = TemporalTransformer(d_model=8, heads=2, layers=1, dropout=0).eval()
    with torch.no_grad():
        scores = model(torch.from_numpy(events), torch.from_numpy(masks))
    assert scores.isfinite().all()
    torch.testing.assert_close(scores[:2], model.head.bias.expand(2))
