"""Benchmark suite for validating evaluator SLAs (Service Level Agreements) under load."""

import time

import numpy as np
import pandas as pd

from datapulse.engine.evaluators.cross_table import evaluate_cross_table
from datapulse.engine.evaluators.pattern import evaluate_patterns

size = 500_000
df = pd.DataFrame(
    {
        "status": np.random.choice(
            ["ACTIVE", "PENDING", "INACTIVE", "INVALID"], size=size
        ),
        "comment": ["Standard text record with valid formatting"] * size,
    }
)

start = time.perf_counter()
res = evaluate_cross_table(
    df, "status", approved_values=["ACTIVE", "PENDING", "INACTIVE"]
)
duration = (time.perf_counter() - start) * 1000
print(f"Cross-table (500k rows): {duration:.2f} ms [Status: {res.status.value}]")

start = time.perf_counter()
res = evaluate_patterns(df, "comment", check_whitespace=True)
duration = (time.perf_counter() - start) * 1000
print(f"Pattern audit (500k rows): {duration:.2f} ms [Status: {res.status.value}]")
