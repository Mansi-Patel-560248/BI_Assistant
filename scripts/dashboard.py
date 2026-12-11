import re
from collections import Counter

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from bi_assistant import db

ACCENT = "#0F6E6E"
INK = "#1C2733"
TEXT = "#2E3B48"
LINE = "#D9DEE5"
GREY = "#8C96A3"
NEGATIVE = "#8B2E2E"
SENTIMENT_COLOURS = {"Negative": NEGATIVE, "Neutral": GREY, "Positive": ACCENT}
TREND_MONTHS = ("2017-01", "2018-08")
STOP_WORDS = ENGLISH_STOP_WORDS - {"not", "no", "never"}
FILLER = {"no", "not", "never", "did", "does", "product", "products", "came", "bad", "just"}
STATE_NAMES = {
    "AC": "Acre", "AL": "Alagoas", "AP": "Amapá", "AM": "Amazonas", "BA": "Bahia", "CE": "Ceará",
    "DF": "Distrito Federal", "ES": "Espírito Santo", "GO": "Goiás", "MA": "Maranhão", "MT": "Mato Grosso",
    "MS": "Mato Grosso do Sul", "MG": "Minas Gerais", "PA": "Pará", "PB": "Paraíba", "PR": "Paraná",
    "PE": "Pernambuco", "PI": "Piauí", "RJ": "Rio de Janeiro", "RN": "Rio Grande do Norte",
    "RS": "Rio Grande do Sul", "RO": "Rondônia", "RR": "Roraima", "SC": "Santa Catarina", "SP": "São Paulo",
    "SE": "Sergipe", "TO": "Tocantins",
}
FLAG_LABELS = {"rating_text_mismatch": "Rating contradicts the comment", "copy_paste_text": "Identical comment text",
               "praised_before_delivery": "Positive rating before delivery", "reused_review": "Review linked to several orders"}

CSS = f"""
<style>
[data-testid="stMainBlockContainer"] {{ max-width: 1240px; padding-bottom: 2rem !important; }}
.dash-lede {{ color: {TEXT}; font-size: 1.05rem; margin: 0 0 0.4rem 0; }}
.dash-chart-title {{ font-weight: 600; font-size: 1rem; color: {INK}; margin: 1rem 0 0.2rem 0; line-height: 1.35; text-align: center; }}
.dash-note {{ color: {TEXT}; font-size: 0.9rem; margin: 0.4rem 0 0.6rem 0; }}
[data-testid="stMetric"] {{ background: #FFFFFF; border: 1px solid {LINE}; border-radius: 10px; padding: 14px 16px; }}
[data-testid="stMetricLabel"] p {{ color: {TEXT}; font-size: 0.92rem; font-weight: 500; }}
[data-testid="stMetricValue"] {{ color: {INK}; font-size: 1.6rem; font-weight: 600; }}
[data-testid="stTabs"] [role="tablist"] {{ width: 100%; display: flex; }}
[data-testid="stTabs"] [role="tabpanel"] {{ padding-top: 2.75rem; }}
[data-testid="stTabs"] [data-testid="stPlotlyChart"] {{ margin-bottom: 2rem; }}
[data-testid="stTab"] {{ flex: 1 1 0; justify-content: center; text-align: center;
    border-color: transparent !important; outline-color: {ACCENT} !important; box-shadow: none !important; }}
[data-testid="stTab"] p {{ color: {TEXT}; font-size: 1rem; font-weight: 500; }}
[data-testid="stTab"][data-selected="true"], [data-testid="stTab"][data-selected="true"] p,
[data-testid="stTab"][data-hovered="true"] p {{ color: {ACCENT} !important; }}
[data-testid="stTab"] .react-aria-SelectionIndicator {{ background-color: {ACCENT} !important; }}
[data-testid="stMultiSelectTagsContainer"] span[data-tag] {{ background-color: {ACCENT} !important; }}
[data-testid="stMultiSelect"] [data-focus-within="true"], [data-testid="stSelectbox"] [data-focus-within="true"],
[data-testid="stSelectbox"] [data-focused="true"] {{ border-color: {ACCENT} !important; }}
.st-key-dash_filters {{ background: #F5F7F9; border: 1px solid {LINE}; border-radius: 10px; padding: 14px 16px 4px 16px; }}
.st-key-dash_filters label p {{ color: {INK}; font-weight: 500; }}
</style>
"""


@st.cache_data(ttl=900, show_spinner="Loading data from the database…")
def load_data():
    sales = pd.DataFrame(list(db.sales_items.find(
        {"counts_as_sale": True},
        {"_id": 0, "price": 1, "category": 1, "customer_state": 1, "purchase_month": 1})))
    orders = pd.DataFrame(list(db.orders_enriched.find({}, {
        "_id": 0, "customer_unique_id": 1, "customer_state": 1, "purchase_month": 1, "main_category": 1,
        "counts_as_sale": 1, "order_revenue": 1, "payment_types": 1, "delivery_days": 1, "is_late": 1,
        "review_score": 1})))
    reviews = pd.DataFrame(list(db.order_reviews.find({}, {
        "_id": 0, "review_score": 1, "sentiment_label_adapted": 1, "is_suspicious": 1, "fake_flags": 1,
        "customer_state": 1, "main_category": 1, "purchase_month": 1, "review_comment_message_en": 1})))
    return sales, orders, reviews


def keep(df, months, states, categories, category_field):
    mask = df["purchase_month"].between(*months)
    if states:
        mask &= df["customer_state"].isin(states)
    if categories:
        mask &= df[category_field].isin(categories)
    return df[mask]


def nice(name):
    if name == "unknown":
        return "Category not recorded"
    return str(name).replace("_", " ").capitalize()


def money(value):
    if value >= 1_000_000:
        return f"R$ {value / 1_000_000:,.2f} M"
    if value >= 10_000:
        return f"R$ {value / 1_000:,.1f} K"
    return f"R$ {value:,.2f}"


def heading(title):
    st.markdown(f'<p class="dash-chart-title">{title}</p>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<p class="dash-note">{text}</p>', unsafe_allow_html=True)


def style(fig, x_title, y_title, height=460):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=10, r=30, t=16, b=10),
                      font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=13),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    axis_font = dict(color=INK, size=12)
    fig.update_xaxes(title=dict(text=x_title, font=dict(color=INK, size=13)), tickfont=axis_font,
                     showgrid=False, linecolor=LINE, automargin=True)
    fig.update_yaxes(title=dict(text=y_title, font=dict(color=INK, size=13)), tickfont=axis_font,
                     gridcolor="#E6E9ED", zeroline=False, automargin=True)
    return fig


def show(fig, key):
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def bar(data, x, y, title, key, x_title, y_title, horizontal=False, percent=False, colour=ACCENT):
    heading(title)
    if data.empty:
        st.info("There is not enough data for this chart with the selected filters.")
        return
    fmt = ".1f" if percent else ",.0f"
    top = data[y].max() * 1.18
    if horizontal:
        fig = px.bar(data, x=y, y=x, orientation="h", text_auto=fmt)
        fig.update_yaxes(categoryorder="total ascending")
        fig.update_xaxes(range=[0, top])
    else:
        fig = px.bar(data, x=x, y=y, text_auto=fmt)
        fig.update_xaxes(type="category")
        fig.update_yaxes(range=[0, top])
    fig.update_traces(marker_color=colour, textposition="outside", cliponaxis=False,
                      textfont=dict(color=INK, size=12))
    show(style(fig, x_title, y_title), key)


def line(data, x, y, title, key, y_title, colour=ACCENT):
    heading(title)
    data = data[data[x].between(*TREND_MONTHS)]
    if data.empty:
        st.info("The selected period contains no complete months.")
        return
    data = data.assign(month=pd.to_datetime(data[x] + "-01"))
    fig = px.line(data, x="month", y=y, markers=True)
    fig.update_traces(line_color=colour, marker_color=colour, line_width=2.5, marker_size=7,
                      hovertemplate="%{x|%B %Y}: %{y:,.1f}<extra></extra>")
    fig.update_xaxes(type="date", dtick="M3", tickformat="%b %Y", tickangle=0)
    show(style(fig, "Month of purchase", y_title), key)


def complaint_phrases(texts, top=10):
    counts = Counter()
    for text in texts:
        text = re.sub(r"\b(\w+)(?:\W+\1\b)+", r"\1", text.lower().replace("n't", " not"))
        words = [w for w in re.findall(r"\b\w\w+\b", text) if w not in STOP_WORDS]
        counts.update(f"{a} {b}" for a, b in zip(words, words[1:]) if not {a, b} <= FILLER)
    return pd.DataFrame([(p, n) for p, n in counts.most_common(top) if n >= 5], columns=["phrase", "mentions"])


def sales_tab(sales, orders):
    left, right = st.columns(2)
    with left:
        monthly = sales.groupby("purchase_month", as_index=False)["price"].sum()
        line(monthly, "purchase_month", "price", "Monthly revenue", "d_rev_month", "Revenue (R$)")
    with right:
        top = sales.groupby("category", as_index=False)["price"].sum().nlargest(10, "price")
        top["category"] = top["category"].map(nice)
        bar(top, "category", "price", "Ten product categories with the highest revenue", "d_rev_cat",
            "Revenue (R$)", "Product category", horizontal=True)
    left, right = st.columns(2)
    with left:
        payments = orders.explode("payment_types").dropna(subset=["payment_types"])
        payments = payments[payments["payment_types"] != "not_defined"]
        share = (payments["payment_types"].value_counts(normalize=True) * 100).rename("share").reset_index()
        share["payment_types"] = share["payment_types"].map(nice)
        bar(share, "payment_types", "share", "Share of orders by payment method", "d_pay",
            "Payment method", "Share of orders (%)", percent=True)
    with right:
        states = orders["customer_state"].value_counts().head(10).rename("orders").reset_index()
        bar(states, "customer_state", "orders", "Ten customer states with the most orders", "d_states",
            "Customer state", "Number of orders")
    per_customer = orders.groupby("customer_unique_id").size()
    c1, c2 = st.columns(2)
    c1.metric("Number of customers", f"{len(per_customer):,}")
    c2.metric("Customers with more than one order", f"{(per_customer > 1).mean() * 100:.1f}%",
              help="Share of customers who placed two or more orders in the selected period.")


def delivery_tab(orders):
    delivered = orders.dropna(subset=["is_late"]).copy()
    if delivered.empty:
        st.info("No delivered orders match the selected filters.")
        return
    delivered["is_late"] = delivered["is_late"].astype(bool)
    monthly = delivered.groupby("purchase_month").agg(days=("delivery_days", "mean"), late=("is_late", "mean")).reset_index()
    monthly["late"] *= 100
    left, right = st.columns(2)
    with left:
        line(monthly, "purchase_month", "days", "Average delivery time by month", "d_days",
             "Average delivery time (days)")
    with right:
        line(monthly, "purchase_month", "late", "Share of late deliveries by month", "d_late",
             "Late deliveries (% of delivered orders)", colour=NEGATIVE)
    left, right = st.columns(2)
    with left:
        by_state = delivered.groupby("customer_state").agg(late=("is_late", "mean"), n=("is_late", "size"))
        by_state = by_state[by_state["n"] >= 100].nlargest(10, "late").reset_index()
        by_state["late"] *= 100
        bar(by_state, "customer_state", "late", "Ten states with the highest share of late deliveries",
            "d_late_state", "Late deliveries (% of delivered orders)", "Customer state",
            horizontal=True, percent=True, colour=NEGATIVE)
    with right:
        heading("Average rating of on-time and late deliveries")
        rating = (delivered.dropna(subset=["review_score"]).groupby("is_late")["review_score"].mean()
                  .rename(index={False: "On time", True: "Late"}).rename("rating").reset_index())
        fig = px.bar(rating, x="is_late", y="rating", text_auto=".2f", color="is_late",
                     color_discrete_map={"On time": ACCENT, "Late": NEGATIVE})
        fig.update_traces(textposition="outside", cliponaxis=False, textfont=dict(color=INK, size=12))
        fig.update_yaxes(range=[0, 5.5])
        show(style(fig, "Delivery status", "Average rating (stars out of 5)"), "d_rating_late")


def reviews_tab(reviews):
    written = reviews.dropna(subset=["sentiment_label_adapted"])
    left, right = st.columns(2)
    with left:
        stars = reviews["review_score"].value_counts().sort_index().rename("reviews").reset_index()
        bar(stars, "review_score", "reviews", "Distribution of star ratings", "d_stars",
            "Star rating (1 = lowest, 5 = highest)", "Number of reviews")
    with right:
        heading("Sentiment of written reviews")
        if written.empty:
            st.info("No written reviews match the selected filters.")
        else:
            share = written["sentiment_label_adapted"].map(nice).value_counts().reindex(list(SENTIMENT_COLOURS), fill_value=0)
            fig = px.pie(names=share.index, values=share.values, hole=0.55, color=share.index,
                         color_discrete_map=SENTIMENT_COLOURS)
            fig.update_traces(textinfo="label+percent", textfont=dict(size=13), sort=False,
                              insidetextfont=dict(color="#FFFFFF"))
            fig.update_layout(height=460, margin=dict(l=10, r=10, t=16, b=10), showlegend=False,
                              font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=13),
                              paper_bgcolor="rgba(0,0,0,0)")
            show(fig, "d_sentiment")
    if written.empty:
        return
    left, right = st.columns(2)
    with left:
        monthly = (written.groupby("purchase_month")["sentiment_label_adapted"]
                   .apply(lambda s: (s == "negative").mean() * 100).rename("negative").reset_index())
        line(monthly, "purchase_month", "negative", "Share of negative written reviews by month", "d_neg_month",
             "Negative reviews (% of written reviews)", colour=NEGATIVE)
    with right:
        by_cat = written.groupby("main_category")["sentiment_label_adapted"].agg(
            negative=lambda s: (s == "negative").mean() * 100, n="size")
        by_cat = by_cat[by_cat["n"] >= 100].nlargest(10, "negative").reset_index()
        by_cat["main_category"] = by_cat["main_category"].map(nice)
        bar(by_cat, "main_category", "negative", "Ten categories with the highest share of negative reviews",
            "d_neg_cat", "Negative reviews (% of written reviews)", "Product category",
            horizontal=True, percent=True, colour=NEGATIVE)
    left, right = st.columns(2)
    with left:
        texts = written.loc[written["sentiment_label_adapted"] == "negative", "review_comment_message_en"].dropna()
        bar(complaint_phrases(texts), "phrase", "mentions", "Most frequent phrases in negative reviews",
            "d_phrases", "Number of mentions", "Phrase", horizontal=True, colour=NEGATIVE)
    with right:
        flags = reviews["fake_flags"].dropna().explode().dropna()
        counts = flags.map(FLAG_LABELS).value_counts().rename("reviews").reset_index()
        bar(counts, "fake_flags", "reviews", "Suspicious reviews by warning sign", "d_flags",
            "Number of reviews", "Warning sign", horizontal=True, colour=GREY)


def render_dashboard():
    with st.container(key="view_dashboard"):
        dashboard_body()


def dashboard_body():
    st.markdown(CSS, unsafe_allow_html=True)
    sales, orders, reviews = load_data()
    months = sorted(orders["purchase_month"].dropna().unique())

    with st.container(key="dash_filters"):
        c1, c2, c3, c4 = st.columns([0.7, 0.7, 1, 1.2])
        start = c1.selectbox("From (month)", months, index=0, key="f_from")
        end = c2.selectbox("To (month)", months, index=len(months) - 1, key="f_to")
        period = (min(start, end), max(start, end))
        state_codes = sorted(orders["customer_state"].dropna().unique(), key=lambda c: STATE_NAMES.get(c, c))
        states = c3.multiselect("Customer state", state_codes, placeholder="All states", key="f_states",
                                format_func=lambda c: f"{STATE_NAMES.get(c, c)} ({c})")
        categories = c4.multiselect("Product category", sorted(sales["category"].dropna().unique()),
                                    placeholder="All categories", format_func=nice, key="f_categories")

    sales_f = keep(sales, period, states, categories, "category")
    orders_f = keep(orders, period, states, categories, "main_category")
    reviews_f = keep(reviews, period, states, categories, "main_category")
    if orders_f.empty:
        st.info("No orders match the selected filters.")
        return

    late = orders_f["is_late"].dropna().astype(bool)
    written = reviews_f["sentiment_label_adapted"].dropna()
    aov = orders_f.loc[orders_f["counts_as_sale"] == True, "order_revenue"].mean()
    k = st.columns(3)
    k[0].metric("Revenue", money(sales_f["price"].sum()),
                help="R$ = Brazilian real (BRL); M = million. Item prices excluding freight; cancelled and unavailable orders are excluded.")
    k[1].metric("Number of orders", f"{len(orders_f):,}", help="All orders, regardless of status.")
    k[2].metric("Average order value", money(aov) if pd.notna(aov) else "n/a")
    k = st.columns(3)
    k[0].metric("Average rating", f"{reviews_f['review_score'].mean():.2f} out of 5" if len(reviews_f) else "n/a")
    k[1].metric("On-time delivery rate", f"{(1 - late.mean()) * 100:.1f}%" if len(late) else "n/a",
                help="Share of delivered orders that arrived by the estimated delivery date.")
    k[2].metric("Share of negative reviews", f"{(written == 'negative').mean() * 100:.1f}%" if len(written) else "n/a",
                help="Share of written reviews classified as negative by the adapted sentiment model.")

    if categories:
        note("With a category filter, revenue is based on the category of each item, whereas orders, "
             "delivery and reviews are based on the category of the first item in each order.")
    tab1, tab2, tab3 = st.tabs(["Sales and customers", "Delivery performance", "Reviews and sentiment"])
    with tab1:
        sales_tab(sales_f, orders_f)
    with tab2:
        delivery_tab(orders_f)
    with tab3:
        reviews_tab(reviews_f)
