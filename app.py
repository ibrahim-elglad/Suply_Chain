import streamlit as st, pandas as pd

st.set_page_config(page_title="Supply Chain ML", layout="wide")
st.title("Supply Chain: Price Change Model")

@st.cache_data
def load(p):
    return pd.read_parquet(p)

price = load("gold_data/price_change_predictions.parquet")
price["risk"] = pd.qcut(price["p_change"].rank(method="first"), 3,
                        labels=["Low", "Medium", "High"])

t1, t2, t3 = st.tabs(["Price change (main model)", "Demand (negative result)", "Delivery (negative result)"])

with t1:
    st.subheader("Which products are most likely to change price?")
    c1, c2, c3 = st.columns(3)
    c1.metric("PR-AUC", "0.72", "chance level 0.13")
    c2.metric("Group-rate baseline", "0.52", "store x category")
    c3.metric("Products with price change", f"{price['changed'].mean():.0%}")
    store = st.selectbox("Store", ["All"] + sorted(price["store"].dropna().unique()))
    p = price if store == "All" else price[price["store"] == store]
    risk = st.selectbox("Risk level", ["High", "Medium", "Low"])
    top = p[p["risk"] == risk].sort_values("p_change", ascending=False)
    st.write(f"{len(top)} products in the {risk} risk group")
    st.dataframe(top[["store", "product_id", "category", "brand", "first_price", "risk"]].head(500),
                 use_container_width=True)
    st.caption("Relative ranking: the High group is the third of products most likely to change price. "
               "It is not an exact probability. Predictions are out-of-fold (made by a model that did not see the product).")
    st.bar_chart(p.groupby("category")["changed"].mean().sort_values(ascending=False).head(15))
    st.caption("Share of products whose price changed, by category.")

with t2:
    st.subheader("Demand prediction")
    st.write("Direction (will demand rise): PR-AUC 0.13 vs 0.13 chance level, so no usable signal.")
    st.write("Quantity (next 7 days): MAE 1.155 vs 1.157 for a constant mean, so no gain over a constant.")
    st.write("An earlier F1 of 0.99 was an artifact of products with zero prior sales, and the check against a simple rule exposed it.")
    st.write("Reason: about 6 weeks of data and very small weekly sales per product. The horizon is a parameter, so the model can be re-run when more data exists.")

with t3:
    st.subheader("Shipment delay prediction")
    st.write("Best F1 for delay was 0.09 vs a 0.32 baseline, so delay is not predictable from the available data.")
    st.write("The last two weeks of shipments are unfinished (right-censoring) and were excluded.")