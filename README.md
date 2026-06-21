# Blinkit Product Performance Analysis

## Files

```text
blinkit-product-analysis/
|-- blinkit_dataset.csv
|-- blinkit_eda_notebook.ipynb
|-- app.py
|-- requirements.txt
|-- README.md
```

Place your Kaggle dataset in this folder as `blinkit_dataset.csv`.

## Expected Columns

```text
product_id
product_name
category
brand
price
discount_pct
final_price
rating
num_reviews
delivery_time_min
```

## Run The Streamlit App

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app also supports uploading a CSV from the sidebar if `blinkit_dataset.csv` is not present.

## Project Outputs

- Beginner-friendly Jupyter EDA notebook
- Interactive Streamlit dashboard
- Category and brand performance summaries
- Pricing and discount analysis
- Rating and review behavior analysis
- Delivery performance analysis
- Product success score and opportunity tables
- Downloadable filtered data and summary tables
