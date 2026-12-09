# Olist Delivery Delay Review

[Open the public dashboard](https://olist-delivery-delay-review.buddha752.chatgpt.site)

An e-commerce operations portfolio project that compares a CatBoost ranking with
a shortest-promised-window rule. The dashboard shows how many historically late
orders each method would have surfaced under the same review limit.

| Component | Implementation |
| --- | --- |
| Data engineering | DuckDB joins five Olist tables, validates keys, and creates one row per eligible order. |
| Data science | CatBoost estimates delivery duration and compares it with the promised window. Seller and route histories use outcomes available before checkout. Two earlier validation windows select the ranking policy. |
| Business analytics | Streamlit and Altair compare review capacity, show late-delivery rates by state, and export filtered review queues. |

## Run locally

Use Python 3.12. Download the [original Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).
Place these five CSVs in a `raw/` directory at the repository root:

- `olist_orders_dataset.csv`
- `olist_customers_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_sellers_dataset.csv`
- `olist_products_dataset.csv`

In a Windows PowerShell terminal opened in the repository folder, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_pipeline.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. On macOS or Linux, use `python3.12 -m venv .venv`
and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

The pipeline writes the generated order table, holdout scores, and metrics to
`artifacts/`. Raw data and generated artifacts are excluded from version control.

## Historical evaluation

The pipeline produced 96,470 eligible completed orders. The final evaluation
used 19,363 orders purchased between 26 May and 29 August 2018. Of those orders,
674 arrived after the promised calendar date.

| Measure | CatBoost | Shortest-window rule |
| --- | ---: | ---: |
| Average precision over the full holdout | 0.136 | 0.120 |
| Late orders found in the first 50 reviews | 14 | 10 |
| Late orders found in the first 100 reviews | 30 | 40 |
| Late orders found in the first 217 reviews | 57 | 52 |
| Late orders found in the first 217 Bahia reviews | 14 | 15 |

Average precision measures ranking quality across the holdout. Review counts
measure how many actual late orders a team would have seen at a given limit.
The project evaluates completed deliveries retrospectively. Priority scores
order the queue and have no probability interpretation.

## Data attribution

The [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
is covered by [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
