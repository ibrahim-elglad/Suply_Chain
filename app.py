%%writefile app.py
import streamlit as st, pandas as pd

st.set_page_config(page_title="Supply Chain ML", layout="wide")
st.title("Supply Chain: Price Change Model")

@st.cache_data
def load(p):
    return pd.read_parquet(p)

price = load("price_change_predictions.parquet")

st.subheader("Which products are most likely to change price?")
c1, c2, c3 = st.columns(3)
c1.metric("PR-AUC", "0.67", "chance level 0.13")
c2.metric("Group-rate baseline", "~0.5", "store x category")
c3.metric("Products with price change", f"{price['changed'].mean():.0%}")

store = st.selectbox("Store", ["All"] + sorted(price["store"].dropna().unique()))
p = price if store == "All" else price[price["store"] == store]
p = p.copy()
p["risk"] = pd.qcut(p["p_change"].rank(method="first"), 3, labels=["Low", "Medium", "High"])
risk = st.selectbox("Risk level", ["High", "Medium", "Low"])
top = p[p["risk"] == risk].sort_values("p_change", ascending=False)

n_store, ch_store = len(p), int(p["changed"].sum())
n_risk, ch_risk = len(top), int(top["changed"].sum())
d1, d2, d3 = st.columns(3)
d1.metric("Products in " + store, f"{n_store:,}", f"{ch_store / max(n_store, 1):.0%} changed price")
d2.metric(risk + " risk group", f"{n_risk:,}", f"{ch_risk / max(n_risk, 1):.0%} changed price")
d3.metric("Changed in " + store, f"{ch_store:,}")

if st.checkbox("Show only products whose price actually changed"):
    top = top[top["changed"] == 1]
st.write(f"{len(top)} products shown")
st.dataframe(top[["store", "product_id", "category", "brand", "first_price", "changed", "risk"]].head(500),
             use_container_width=True)
st.caption("Relative ranking: the High group is the third of products most likely to change price. "
           "It is not an exact probability. Predictions are out-of-fold (made by a model that did not see the product).")

g = p.groupby("category")["changed"].agg(["mean", "count"])
g = g[g["count"] >= 30].sort_values("mean", ascending=False).head(15)
st.bar_chart(g["mean"])
st.caption("Share of products whose price changed, by category (categories with 30+ products only).")
