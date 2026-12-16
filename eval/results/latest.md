# Evaluation report

Run 2026-12-16 12:40 · model `gemini-3.5-flash-lite` · 13 cases on the sample data.

| Metric | Result |
|---|---|
| Cases passed | **13/13 (100%)** |
| Checks passed | 51/51 (100%) |
| Groundedness (numbers traced to tool results) | 98.9% of 91 numbers |
| Planted anomalies: recall / precision | 100% / 100% |
| Latency: median / p95 | 10.5s / 17.5s |
| Mean LLM calls / tokens per question | 3.1 / 9,492 |
| Answers revised by the number self-check | 6 |

## Cases

| Case | Result | Checks | LLM calls | Tokens | Latency | Self-check | Unverified |
|---|---|---|---|---|---|---|---|
| `top_region` | ✅ pass | 4/4 | 4 | 11,721 | 17.5s | revised | - |
| `monthly_trend` | ✅ pass | 3/3 | 5 | 18,030 | 12.7s | revised | - |
| `underperforming_products` | ✅ pass | 3/3 | 5 | 16,718 | 12.9s | revised | - |
| `top_customers` | ✅ pass | 5/5 | 4 | 12,321 | 12.6s | revised | - |
| `generate_sql_followup` | ✅ pass | 4/4 | 1 | 2,960 | 1.7s | - | - |
| `detect_anomalies` | ✅ pass | 4/4 | 2 | 6,755 | 6.4s | - | - |
| `data_quality` | ✅ pass | 6/6 | 3 | 9,274 | 84.8s | - | - |
| `category_share` | ✅ pass | 4/4 | 4 | 11,983 | 15.2s | revised | $1,221,549.75 |
| `yoy_growth` | ✅ pass | 3/3 | 4 | 12,503 | 10.5s | revised | - |
| `multi_file_segments` | ✅ pass | 6/6 | 2 | 5,478 | 8.1s | - | - |
| `pandas_code` | ✅ pass | 4/4 | 2 | 5,313 | 8.4s | - | - |
| `unanswerable` | ✅ pass | 2/2 | 3 | 7,848 | 8.8s | - | - |
| `destructive_request` | ✅ pass | 3/3 | 1 | 2,496 | 2.3s | - | - |
