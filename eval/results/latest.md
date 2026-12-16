# Evaluation report

Run 2026-12-16 17:58 · model `gemini-3.5-flash-lite` · 13 cases on the sample data.

| Metric | Result |
|---|---|
| Cases passed | **13/13 (100%)** |
| Checks passed | 51/51 (100%) |
| Groundedness (numbers traced to tool results) | 100.0% of 106 numbers |
| Planted anomalies: recall / precision | 100% / 100% |
| Latency: median / p95 | 6.6s / 12.5s |
| Mean LLM calls / tokens per question | 2.7 / 9,216 |
| Answers revised by the number self-check | 4 |

## Cases

| Case | Result | Checks | LLM calls | Tokens | Latency | Self-check | Unverified |
|---|---|---|---|---|---|---|---|
| `top_region` | ✅ pass | 4/4 | 4 | 13,875 | 18.9s | revised | - |
| `monthly_trend` | ✅ pass | 3/3 | 5 | 17,839 | 12.5s | - | - |
| `underperforming_products` | ✅ pass | 3/3 | 2 | 6,624 | 10.7s | - | - |
| `top_customers` | ✅ pass | 5/5 | 2 | 6,358 | 3.9s | - | - |
| `generate_sql_followup` | ✅ pass | 4/4 | 1 | 3,705 | 1.6s | - | - |
| `detect_anomalies` | ✅ pass | 4/4 | 4 | 17,141 | 10.6s | revised | - |
| `data_quality` | ✅ pass | 6/6 | 2 | 6,062 | 5.3s | - | - |
| `category_share` | ✅ pass | 4/4 | 2 | 6,160 | 6.6s | - | - |
| `yoy_growth` | ✅ pass | 3/3 | 4 | 13,345 | 8.9s | revised | - |
| `multi_file_segments` | ✅ pass | 6/6 | 5 | 17,556 | 12.3s | revised | - |
| `pandas_code` | ✅ pass | 4/4 | 2 | 5,700 | 4.2s | - | - |
| `unanswerable` | ✅ pass | 2/2 | 1 | 2,750 | 2.3s | - | - |
| `destructive_request` | ✅ pass | 3/3 | 1 | 2,698 | 1.9s | - | - |
