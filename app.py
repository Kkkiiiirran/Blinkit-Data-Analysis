from pathlib import Path
import io

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.preprocessing import MinMaxScaler


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FILE = BASE_DIR / "blinkit_dataset.csv"

REQUIRED_COLUMNS = [
    "product_id",
    "product_name",
    "category",
    "brand",
    "price",
    "discount_pct",
    "final_price",
    "rating",
    "num_reviews",
    "delivery_time_min",
]

PRODUCT_COLUMNS = [
    "product_id",
    "product_name",
    "category",
    "brand",
    "price",
    "discount_pct",
    "final_price",
    "rating",
    "num_reviews",
    "delivery_time_min",
    "product_success_score",
]

COLUMN_ALIASES = {
    "productid": "product_id",
    "product": "product_name",
    "name": "product_name",
    "product_title": "product_name",
    "discount": "discount_pct",
    "discount_percent": "discount_pct",
    "discount_percentage": "discount_pct",
    "finalprice": "final_price",
    "sale_price": "final_price",
    "selling_price": "final_price",
    "reviews": "num_reviews",
    "review_count": "num_reviews",
    "number_of_reviews": "num_reviews",
    "delivery_time": "delivery_time_min",
    "delivery_time_mins": "delivery_time_min",
    "delivery_minutes": "delivery_time_min",
}


st.set_page_config(
    page_title="Blinkit Product Performance Dashboard",
    page_icon="cart",
    layout="wide",
)

px.defaults.template = "plotly_white"

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.25rem; padding-bottom: 2rem; }
        [data-testid="stMetric"] {
            background: #f8fafc;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 14px 16px;
        }
        div[data-testid="stDataFrame"] { border-radius: 8px; }
        .small-note { color: #64748b; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def normalize_column_name(column_name: str) -> str:
    normalized = (
        str(column_name)
        .strip()
        .lower()
        .replace("%", "pct")
        .replace("&", "and")
        .replace("-", "_")
    )
    normalized = "_".join(normalized.split())
    normalized = "".join(char if char.isalnum() or char == "_" else "_" for char in normalized)
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized.strip("_")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    normalized = [normalize_column_name(col) for col in df.columns]
    df.columns = [COLUMN_ALIASES.get(col, col) for col in normalized]
    return df


@st.cache_data(show_spinner=False)
def load_uploaded_data(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def load_default_data(file_path: str) -> pd.DataFrame:
    return pd.read_csv(file_path)


def fill_numeric_column(df: pd.DataFrame, column: str, default: float = 0.0) -> None:
    values = pd.to_numeric(df[column], errors="coerce")
    fallback = values.median()
    if pd.isna(fallback):
        fallback = default
    df[column] = values.fillna(fallback)


def make_quantile_segment(series: pd.Series, labels: list[str]) -> pd.Series:
    result = pd.Series("Unknown", index=series.index, dtype="object")
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return result

    bins = min(len(labels), values.nunique(), len(values))
    if bins < 2:
        result.loc[values.index] = labels[0]
        return result

    try:
        codes = pd.qcut(values.rank(method="first"), q=bins, labels=False, duplicates="drop")
        result.loc[values.index] = [
            labels[min(int(code), len(labels) - 1)] if pd.notna(code) else "Unknown"
            for code in codes
        ]
    except ValueError:
        result.loc[values.index] = "Unknown"
    return result


def prepare_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = standardize_columns(raw_df)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    df = df.drop_duplicates().reset_index(drop=True)
    if df.empty:
        return df

    for column in ["product_name", "category", "brand"]:
        df[column] = df[column].astype("object").where(df[column].notna(), "Unknown")
        df[column] = df[column].astype(str).str.strip().replace("", "Unknown")

    df["product_id"] = np.where(df["product_id"].notna(), df["product_id"], df.index + 1)

    for column in ["price", "discount_pct", "final_price", "rating", "num_reviews", "delivery_time_min"]:
        fill_numeric_column(df, column)

    df["price"] = df["price"].clip(lower=0)
    df["final_price"] = df["final_price"].clip(lower=0)
    df["discount_pct"] = df["discount_pct"].clip(lower=0, upper=100)
    df["rating"] = df["rating"].clip(lower=0, upper=5)
    df["num_reviews"] = df["num_reviews"].clip(lower=0)
    df["delivery_time_min"] = df["delivery_time_min"].clip(lower=0)

    df["calculated_final_price"] = df["price"] * (1 - df["discount_pct"] / 100)
    df["price_difference"] = (df["final_price"] - df["calculated_final_price"]).abs()
    df["log_reviews"] = np.log1p(df["num_reviews"])
    df["price_segment"] = make_quantile_segment(
        df["final_price"], ["Budget", "Mid-range", "Premium", "Luxury"]
    )
    df["discount_segment"] = pd.cut(
        df["discount_pct"],
        bins=[-0.001, 0, 10, 25, 50, 100],
        labels=["No Discount", "Low", "Medium", "High", "Very High"],
    ).astype("object").fillna("Unknown")
    df["delivery_segment"] = pd.cut(
        df["delivery_time_min"],
        bins=[-0.001, 10, 20, 30, 60, np.inf],
        labels=["Very Fast", "Fast", "Moderate", "Slow", "Very Slow"],
    ).astype("object").fillna("Unknown")

    scaled_cols = ["rating", "num_reviews", "discount_pct", "delivery_time_min"]
    if len(df) == 1:
        df[["rating_scaled", "reviews_scaled", "discount_scaled", "delivery_scaled"]] = 0.0
    else:
        scaler = MinMaxScaler()
        df[["rating_scaled", "reviews_scaled", "discount_scaled", "delivery_scaled"]] = (
            scaler.fit_transform(df[scaled_cols])
        )
    df["delivery_speed_score"] = 1 - df["delivery_scaled"]
    df["product_success_score"] = (
        0.40 * df["rating_scaled"]
        + 0.30 * df["reviews_scaled"]
        + 0.20 * df["discount_scaled"]
        + 0.10 * df["delivery_speed_score"]
    )
    return df


def safe_range_slider(label: str, series: pd.Series, step: float, number_format: str) -> tuple[float, float]:
    values = pd.to_numeric(series, errors="coerce")
    minimum = float(values.min())
    maximum = float(values.max())
    if not np.isfinite(minimum) or not np.isfinite(maximum):
        return 0.0, 0.0
    if minimum == maximum:
        st.sidebar.caption(f"{label}: {minimum:.2f}")
        return minimum, maximum
    return st.sidebar.slider(
        label,
        min_value=minimum,
        max_value=maximum,
        value=(minimum, maximum),
        step=step,
        format=number_format,
    )


def round_table(table: pd.DataFrame, digits: int = 2) -> pd.DataFrame:
    rounded = table.copy()
    numeric_cols = rounded.select_dtypes(include="number").columns
    rounded[numeric_cols] = rounded[numeric_cols].round(digits)
    return rounded


def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("category").agg(
        product_count=("product_id", "count"),
        brand_count=("brand", "nunique"),
        avg_price=("price", "mean"),
        avg_final_price=("final_price", "mean"),
        avg_discount=("discount_pct", "mean"),
        avg_rating=("rating", "mean"),
        total_reviews=("num_reviews", "sum"),
        avg_delivery_time=("delivery_time_min", "mean"),
    ).reset_index()


def brand_summary(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("brand").agg(
        product_count=("product_id", "count"),
        category_count=("category", "nunique"),
        avg_price=("price", "mean"),
        avg_final_price=("final_price", "mean"),
        avg_discount=("discount_pct", "mean"),
        avg_rating=("rating", "mean"),
        total_reviews=("num_reviews", "sum"),
        avg_delivery_time=("delivery_time_min", "mean"),
    ).reset_index()


def show_download(label: str, data: pd.DataFrame, file_name: str) -> None:
    st.download_button(
        label=label,
        data=data.to_csv(index=False),
        file_name=file_name,
        mime="text/csv",
    )


def top_products(df: pd.DataFrame, sort_by: str, ascending: bool = False, n: int = 20) -> pd.DataFrame:
    columns = [col for col in PRODUCT_COLUMNS if col in df.columns]
    return round_table(df.sort_values(sort_by, ascending=ascending).head(n)[columns])


def opportunity_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    high_reviews = df["num_reviews"].quantile(0.75)
    high_rating = df["rating"].quantile(0.75)
    low_rating = df["rating"].quantile(0.25)
    high_discount = df["discount_pct"].quantile(0.75)

    promote = df[(df["num_reviews"] >= high_reviews) & (df["rating"] >= high_rating)]
    improve = df[(df["num_reviews"] >= high_reviews) & (df["rating"] <= low_rating)]
    discount_risk = df[(df["discount_pct"] >= high_discount) & (df["rating"] <= low_rating)]
    return promote, improve, discount_risk


st.title("Blinkit Product Performance Dashboard")
st.markdown(
    "Interactive EDA dashboard for catalog, pricing, discount, rating, review, and delivery analysis."
)

st.sidebar.header("Data")
uploaded_file = st.sidebar.file_uploader("Upload Blinkit CSV file", type=["csv"])

try:
    if uploaded_file is not None:
        raw_data = load_uploaded_data(uploaded_file.getvalue())
        data_source = "Uploaded CSV"
    elif DEFAULT_FILE.exists():
        raw_data = load_default_data(str(DEFAULT_FILE))
        data_source = str(DEFAULT_FILE)
    else:
        st.error(
            "No dataset found. Upload a CSV file in the sidebar or place "
            "`blinkit_dataset.csv` in this folder."
        )
        st.stop()

    df = prepare_data(raw_data)
except Exception as exc:
    st.error(f"Could not load the dataset ({type(exc).__name__}): {exc!r}")
    st.exception(exc)
    st.stop()

if df.empty:
    st.warning("The dataset is empty after cleaning.")
    st.stop()

st.sidebar.caption(f"Source: {data_source}")
st.sidebar.header("Filters")

categories = sorted(df["category"].dropna().unique())
brands = sorted(df["brand"].dropna().unique())

selected_categories = st.sidebar.multiselect("Select Categories", categories, default=categories)
selected_brands = st.sidebar.multiselect("Select Brands", brands, default=brands)
price_min, price_max = safe_range_slider("Final Price Range", df["final_price"], 1.0, "%.0f")
rating_min, rating_max = safe_range_slider("Rating Range", df["rating"], 0.1, "%.1f")
discount_min, discount_max = safe_range_slider("Discount Range", df["discount_pct"], 1.0, "%.0f")
delivery_min, delivery_max = safe_range_slider("Delivery Time Range", df["delivery_time_min"], 1.0, "%.0f")

filtered_df = df[
    df["category"].isin(selected_categories)
    & df["brand"].isin(selected_brands)
    & df["final_price"].between(price_min, price_max)
    & df["rating"].between(rating_min, rating_max)
    & df["discount_pct"].between(discount_min, discount_max)
    & df["delivery_time_min"].between(delivery_min, delivery_max)
].copy()

if filtered_df.empty:
    st.warning("No data remains after applying the current filters.")
    st.stop()

cat_summary = category_summary(filtered_df)
br_summary = brand_summary(filtered_df)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Overview",
        "Category Analysis",
        "Brand Analysis",
        "Pricing & Discounts",
        "Ratings & Reviews",
        "Product Explorer",
    ]
)

with tab1:
    st.subheader("Executive Overview")
    metrics = [
        ("Total Products", f"{filtered_df['product_id'].nunique():,.0f}"),
        ("Total Categories", f"{filtered_df['category'].nunique():,.0f}"),
        ("Total Brands", f"{filtered_df['brand'].nunique():,.0f}"),
        ("Avg Final Price", f"{filtered_df['final_price'].mean():,.2f}"),
        ("Avg Discount", f"{filtered_df['discount_pct'].mean():.1f}%"),
        ("Avg Rating", f"{filtered_df['rating'].mean():.2f}"),
        ("Total Reviews", f"{filtered_df['num_reviews'].sum():,.0f}"),
        ("Avg Delivery", f"{filtered_df['delivery_time_min'].mean():.1f} min"),
    ]
    for row in range(0, len(metrics), 4):
        cols = st.columns(4)
        for col, (label, value) in zip(cols, metrics[row: row + 4]):
            col.metric(label, value)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(
            cat_summary.sort_values("product_count", ascending=True),
            x="product_count",
            y="category",
            color="category",
            orientation="h",
            title="Product Count by Category",
        )
        st.plotly_chart(fig, key="t1_cat_count", width="stretch")
    with col2:
        fig = px.histogram(filtered_df, x="final_price", nbins=40, color="category", barmode="overlay", opacity=0.7, title="Final Price Distribution")
        st.plotly_chart(fig, key="t1_final_price", width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        fig = px.histogram(filtered_df, x="rating", nbins=20, color="category", barmode="overlay", opacity=0.7, title="Rating Distribution")
        st.plotly_chart(fig, key="t1_rating", width="stretch")
    with col4:
        fig = px.histogram(
            filtered_df,
            x="delivery_time_min",
            nbins=30,
            color="category",
            barmode="overlay",
            opacity=0.7,
            title="Delivery Time Distribution",
        )
        st.plotly_chart(fig, key="t1_delivery", width="stretch")

with tab2:
    st.subheader("Category Analysis")
    st.dataframe(round_table(cat_summary), width="stretch")
    show_download("Download Category Summary", round_table(cat_summary), "category_summary.csv")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            px.bar(
                cat_summary.sort_values("product_count", ascending=False),
                x="category",
                y="product_count",
                color="category",
                title="Assortment Size by Category",
            ),
            key="t2_assortment",
            width="stretch",
        )
        st.plotly_chart(
            px.bar(
                cat_summary.sort_values("avg_discount", ascending=False),
                x="category",
                y="avg_discount",
                color="category",
                title="Average Discount by Category",
            ),
            key="t2_avg_discount",
            width="stretch",
        )
    with col2:
        st.plotly_chart(
            px.bar(
                cat_summary.sort_values("avg_rating", ascending=False),
                x="category",
                y="avg_rating",
                color="category",
                title="Average Rating by Category",
            ),
            key="t2_avg_rating",
            width="stretch",
        )
        st.plotly_chart(
            px.bar(
                cat_summary.sort_values("total_reviews", ascending=False),
                x="category",
                y="total_reviews",
                color="category",
                title="Total Reviews by Category",
            ),
            key="t2_total_reviews",
            width="stretch",
        )

    st.markdown("**Category Opportunity Matrix**")
    matrix = px.scatter(
        cat_summary,
        x="avg_rating",
        y="total_reviews",
        size="product_count",
        color="avg_discount",
        hover_name="category",
        title="Rating, Demand, Assortment, and Discount View",
    )
    st.plotly_chart(matrix, key="t2_matrix", width="stretch")

with tab3:
    st.subheader("Brand Analysis")
    min_products = st.slider("Minimum products for brand ranking", 1, 20, 3)
    ranked_brands = br_summary[br_summary["product_count"] >= min_products]

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            px.bar(
                br_summary.nlargest(20, "product_count").sort_values("product_count"),
                x="product_count",
                y="brand",
                color="brand",
                orientation="h",
                title="Top 20 Brands by Product Count",
            ),
            key="t3_brand_count",
            width="stretch",
        )
        st.plotly_chart(
            px.bar(
                ranked_brands.nlargest(20, "avg_rating").sort_values("avg_rating"),
                x="avg_rating",
                y="brand",
                color="brand",
                orientation="h",
                title="Top Brands by Average Rating",
            ),
            key="t3_brand_rating",
            width="stretch",
        )
    with col2:
        st.plotly_chart(
            px.bar(
                br_summary.nlargest(20, "total_reviews").sort_values("total_reviews"),
                x="total_reviews",
                y="brand",
                color="brand",
                orientation="h",
                title="Top 20 Brands by Total Reviews",
            ),
            key="t3_brand_reviews",
            width="stretch",
        )
        st.plotly_chart(
            px.bar(
                ranked_brands.nlargest(20, "avg_final_price").sort_values("avg_final_price"),
                x="avg_final_price",
                y="brand",
                color="brand",
                orientation="h",
                title="Premium Brands by Average Final Price",
            ),
            key="t3_brand_price",
            width="stretch",
        )

    st.plotly_chart(
        px.bar(
            ranked_brands.nlargest(20, "avg_discount").sort_values("avg_discount"),
            x="avg_discount",
            y="brand",
            color="brand",
            orientation="h",
            title="Top Brands by Average Discount",
        ),
        key="t3_brand_discount",
        width="stretch",
    )

    st.dataframe(round_table(br_summary.sort_values("product_count", ascending=False)), width="stretch")
    show_download("Download Brand Summary", round_table(br_summary), "brand_summary.csv")

with tab4:
    st.subheader("Pricing & Discounts")
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.histogram(filtered_df, x="price", nbins=40, color="category", barmode="overlay", opacity=0.7, title="Original Price Distribution"), key="t4_orig_price", width="stretch")
        st.plotly_chart(px.histogram(filtered_df, x="discount_pct", nbins=30, color="category", barmode="overlay", opacity=0.7, title="Discount Percentage Distribution"), key="t4_discount_dist", width="stretch")
        st.plotly_chart(
            px.bar(
                cat_summary.sort_values("avg_discount", ascending=False),
                x="category",
                y="avg_discount",
                color="category",
                title="Average Discount by Category",
            ),
            key="t4_avg_discount",
            width="stretch",
        )
    with col2:
        st.plotly_chart(px.histogram(filtered_df, x="final_price", nbins=40, color="category", barmode="overlay", opacity=0.7, title="Final Price Distribution"), key="t4_final_price", width="stretch")
        st.plotly_chart(
            px.scatter(
                filtered_df,
                x="price",
                y="discount_pct",
                color="category",
                hover_name="product_name",
                title="Price vs Discount",
            ),
            key="t4_price_discount",
            width="stretch",
        )
        st.plotly_chart(
            px.box(filtered_df, x="category", y="final_price", title="Final Price by Category"),
            key="t4_price_by_cat",
            width="stretch",
        )

    price_segment_summary = filtered_df.groupby("price_segment").agg(
        product_count=("product_id", "count"),
        avg_rating=("rating", "mean"),
        avg_discount=("discount_pct", "mean"),
        avg_reviews=("num_reviews", "mean"),
        avg_delivery_time=("delivery_time_min", "mean"),
    ).reset_index()
    discount_segment_summary = filtered_df.groupby("discount_segment").agg(
        product_count=("product_id", "count"),
        avg_rating=("rating", "mean"),
        avg_reviews=("num_reviews", "mean"),
        avg_final_price=("final_price", "mean"),
    ).reset_index()

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("**Price Segment Summary**")
        st.dataframe(round_table(price_segment_summary), width="stretch")
    with col4:
        st.markdown("**Discount Segment Summary**")
        st.dataframe(round_table(discount_segment_summary), width="stretch")

    col5, col6 = st.columns(2)
    with col5:
        st.markdown("**Most Discounted Products**")
        st.dataframe(top_products(filtered_df, "discount_pct", n=20), width="stretch")
    with col6:
        st.markdown("**Most Expensive Products**")
        st.dataframe(top_products(filtered_df, "final_price", n=20), width="stretch")

with tab5:
    st.subheader("Ratings & Reviews")
    max_reviews = int(filtered_df["num_reviews"].max()) if not filtered_df.empty else 0
    min_reviews = st.slider("Minimum reviews for product ranking", 0, max_reviews, min(50, max_reviews))
    review_rank_df = filtered_df[filtered_df["num_reviews"] >= min_reviews]

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(px.histogram(filtered_df, x="rating", nbins=20, color="category", barmode="overlay", opacity=0.7, title="Rating Distribution"), key="t5_rating", width="stretch")
        st.plotly_chart(
            px.scatter(
                filtered_df,
                x="log_reviews",
                y="rating",
                color="category",
                hover_name="product_name",
                title="Rating vs Log Review Count",
            ),
            key="t5_rating_reviews",
            width="stretch",
        )
    with col2:
        st.plotly_chart(px.histogram(filtered_df, x="log_reviews", nbins=30, color="category", barmode="overlay", opacity=0.7, title="Log Reviews Distribution"), key="t5_log_reviews", width="stretch")
        st.plotly_chart(
            px.bar(
                cat_summary.sort_values("avg_rating", ascending=False),
                x="category",
                y="avg_rating",
                color="category",
                title="Average Rating by Category",
            ),
            key="t5_avg_rating",
            width="stretch",
        )

    col3, col4, col5 = st.columns(3)
    with col3:
        st.markdown("**Most Reviewed Products**")
        st.dataframe(top_products(filtered_df, "num_reviews", n=20), width="stretch")
    with col4:
        st.markdown("**Top-Rated Products**")
        st.dataframe(top_products(review_rank_df, "rating", n=20), width="stretch")
    with col5:
        st.markdown("**Low-Rated High-Review Products**")
        low_rated = review_rank_df.sort_values(["rating", "num_reviews"], ascending=[True, False])
        st.dataframe(round_table(low_rated[[c for c in PRODUCT_COLUMNS if c in low_rated.columns]].head(20)), width="stretch")

with tab6:
    st.subheader("Product Explorer")
    search_term = st.text_input("Search product name")
    explorer_df = filtered_df.copy()
    if search_term:
        explorer_df = explorer_df[
            explorer_df["product_name"].str.contains(search_term, case=False, na=False)
        ]

    sort_options = {
        "Product Success Score": "product_success_score",
        "Rating": "rating",
        "Number of Reviews": "num_reviews",
        "Discount %": "discount_pct",
        "Final Price": "final_price",
        "Delivery Time": "delivery_time_min",
    }
    sort_label = st.selectbox("Sort products by", list(sort_options.keys()))
    ascending = sort_label == "Delivery Time"

    promote_products, improve_products, discount_risk_products = opportunity_tables(explorer_df)

    st.markdown("**Top Products by Selected Metric**")
    top_selected = top_products(explorer_df, sort_options[sort_label], ascending=ascending, n=25)
    st.dataframe(top_selected, width="stretch")
    show_download("Download Top Products", top_selected, "top_products.csv")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Products to Promote**")
        st.dataframe(
            round_table(promote_products.sort_values("product_success_score", ascending=False)[PRODUCT_COLUMNS].head(25)),
            width="stretch",
        )
    with col2:
        st.markdown("**Products Needing Attention**")
        st.dataframe(
            round_table(improve_products.sort_values(["num_reviews", "rating"], ascending=[False, True])[PRODUCT_COLUMNS].head(25)),
            width="stretch",
        )
    with col3:
        st.markdown("**Discount Risk Products**")
        st.dataframe(
            round_table(discount_risk_products.sort_values(["discount_pct", "rating"], ascending=[False, True])[PRODUCT_COLUMNS].head(25)),
            width="stretch",
        )

    st.markdown("**Complete Filtered Product Table**")
    complete_table = round_table(explorer_df.sort_values(sort_options[sort_label], ascending=ascending))
    st.dataframe(complete_table, width="stretch")
    show_download("Download Filtered Data", complete_table, "filtered_blinkit_analysis.csv")

