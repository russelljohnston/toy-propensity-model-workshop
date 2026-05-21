import random

import numpy as np
import pandas as pd


def create_mock_customer_data(n_rows: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """Create fake customer data for a campaign propensity example.

    This replaces a notebook data-loading cell with a reusable function. In a
    real project this file might read from a database or CSV instead.
    """
    rng = np.random.default_rng(random_state)

    age = rng.integers(25, 76, size=n_rows)
    annual_income = np.clip(rng.normal(52000, 18000, size=n_rows), 18000, 150000)
    years_as_customer = np.clip(rng.poisson(lam=np.maximum((age - 24) / 6, 1)), 0, 35)
    pension_pot_value = np.clip(
        annual_income * rng.lognormal(mean=0.8, sigma=0.7, size=n_rows) * (age / 50),
        0,
        900000,
    )
    has_protection_product = rng.binomial(1, p=np.where(age > 45, 0.42, 0.28))
    digital_engagement_score = np.clip(rng.beta(2.2, 2.0, size=n_rows) * 100, 0, 100)
    previous_campaign_responses = rng.poisson(lam=0.25 + (digital_engagement_score / 100) * 1.2)
    number_of_products = np.clip(
        rng.poisson(lam=1.2 + has_protection_product + years_as_customer / 18),
        1,
        6,
    )
    advice_flag = rng.binomial(1, p=np.clip(0.15 + pension_pot_value / 1_200_000, 0.05, 0.65))

    # The target is synthetic, but it is linked to plausible propensity drivers.
    logit = (
        -3.0
        + 0.025 * (digital_engagement_score - 50)
        + 0.55 * previous_campaign_responses
        + 0.45 * advice_flag
        + 0.25 * (number_of_products >= 3)
        + 0.35 * (pension_pot_value > 100_000)
        - 0.20 * has_protection_product
        + 0.012 * (age - 45)
    )
    response_probability = 1 / (1 + np.exp(-logit))
    target = rng.binomial(1, p=response_probability)

    return pd.DataFrame(
        {
            "customer_id": [f"FAKE-CUST-{i:05d}" for i in range(1, n_rows + 1)],
            "age": age,
            "annual_income": annual_income.round(2),
            "pension_pot_value": pension_pot_value.round(2),
            "has_protection_product": has_protection_product,
            "years_as_customer": years_as_customer,
            "digital_engagement_score": digital_engagement_score.round(1),
            "previous_campaign_responses": previous_campaign_responses,
            "number_of_products": number_of_products,
            "advice_flag": advice_flag,
            "target": target,
        }
    )
