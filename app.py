import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder

# ===== 页面配置 =====
st.set_page_config(page_title="超市销售分析仪表盘", layout="wide")

# ===== 加载数据 =====
@st.cache_data
def load_data():
    df = pd.read_csv("data/supermarket_sales.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df["Time"] = pd.to_datetime(df["Time"], format="%H:%M")
    df["Hour"] = df["Time"].dt.hour
    df["DayOfWeek"] = df["Date"].dt.day_name()
    df["Month"] = df["Date"].dt.month
    df["IsWeekend"] = df["Date"].dt.dayofweek >= 5
    return df

df = load_data()

# ===== 侧边栏筛选器 =====
st.sidebar.title("筛选条件")
st.sidebar.markdown("---")

branch_filter = st.sidebar.multiselect("选择门店", df["Branch"].unique(), df["Branch"].unique())
product_filter = st.sidebar.multiselect("选择品类", df["Product line"].unique(), df["Product line"].unique())
customer_filter = st.sidebar.multiselect("客户类型", df["Customer type"].unique(), df["Customer type"].unique())
gender_filter = st.sidebar.multiselect("性别", df["Gender"].unique(), df["Gender"].unique())
payment_filter = st.sidebar.multiselect("支付方式", df["Payment"].unique(), df["Payment"].unique())

date_range = st.sidebar.date_input("日期范围", [df["Date"].min(), df["Date"].max()])

# 应用筛选
filtered = df.copy()
if branch_filter:
    filtered = filtered[filtered["Branch"].isin(branch_filter)]
if product_filter:
    filtered = filtered[filtered["Product line"].isin(product_filter)]
if customer_filter:
    filtered = filtered[filtered["Customer type"].isin(customer_filter)]
if gender_filter:
    filtered = filtered[filtered["Gender"].isin(gender_filter)]
if payment_filter:
    filtered = filtered[filtered["Payment"].isin(payment_filter)]
if len(date_range) == 2:
    filtered = filtered[(filtered["Date"] >= pd.Timestamp(date_range[0])) & 
                        (filtered["Date"] <= pd.Timestamp(date_range[1]))]

# ===== 标题 =====
st.title("超市销售数据分析仪表盘")
st.markdown("---")

# ===== 核心指标卡片 =====
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("总销售额", f"{filtered['Total'].sum():,.0f}")
with col2:
    st.metric("总毛利润", f"{filtered['gross income'].sum():,.0f}")
with col3:
    st.metric("平均客单价", f"{filtered['Total'].mean():,.1f}")
with col4:
    st.metric("平均评分", f"{filtered['Rating'].mean():.2f}")

st.markdown("---")

# ===== Tab 切换 =====
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["品类分析", "客群分析", "时间趋势", "支付方式", "门店对比", "预测模型"])

# ===== Tab1: 品类分析 =====
with tab1:
    st.subheader("品类分析")

    line_stats = filtered.groupby("Product line").agg(
        总销售额=("Total", "sum"),
        平均客单价=("Total", "mean"),
        平均评分=("Rating", "mean"),
        消费次数=("Total", "count")
    ).reset_index()

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(line_stats.sort_values("总销售额", ascending=True), 
                     x="总销售额", y="Product line", orientation="h",
                     color="总销售额", color_continuous_scale="Reds",
                     title="各品类销售额排名")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(line_stats.sort_values("平均客单价", ascending=True),
                     x="平均客单价", y="Product line", orientation="h",
                     color="平均客单价", color_continuous_scale="Blues",
                     title="各品类平均客单价")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(line_stats, x="Product line", y="平均评分",
                 color="平均评分", color_continuous_scale="Greens",
                 title="各品类平均评分")
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

# ===== Tab2: 客群分析 =====
with tab2:
    st.subheader("客群分析")

    col1, col2 = st.columns(2)

    with col1:
        cust_stats = filtered.groupby("Customer type")["Total"].agg(["sum", "mean", "count"]).reset_index()
        fig = px.pie(cust_stats, values="sum", names="Customer type",
                     title="会员 vs 普通客户 总消费占比",
                     hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        gender_stats = filtered.groupby("Gender")["Total"].agg(["sum", "mean", "count"]).reset_index()
        fig = px.pie(gender_stats, values="sum", names="Gender",
                     title="性别消费占比",
                     hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

    pivot = filtered.pivot_table(values="Total", index="Product line", columns="Gender", aggfunc="sum").reset_index()
    fig = px.bar(pivot, x="Product line", y=pivot.columns[1:],
                 barmode="group", title="性别 x 品类 消费对比")
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

# ===== Tab3: 时间趋势 =====
with tab3:
    st.subheader("时间趋势分析")

    col1, col2 = st.columns(2)

    with col1:
        hourly = filtered.groupby("Hour")["Total"].sum().reset_index()
        fig = px.line(hourly, x="Hour", y="Total", markers=True,
                      title="每小时销售趋势")
        fig.add_scatter(x=hourly.loc[hourly["Total"].idxmax(), ["Hour"]], 
                        y=hourly.loc[hourly["Total"].idxmax(), ["Total"]],
                        mode="markers", marker_size=15, marker_color="red",
                        name="高峰时段")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        daily = filtered.groupby("DayOfWeek")["Total"].sum().reindex(day_order).reset_index()
        daily.columns = ["DayOfWeek", "Total"]
        fig = px.bar(daily, x="DayOfWeek", y="Total",
                     title="每周各天销售额",
                     color="Total", color_continuous_scale="Blues")
        st.plotly_chart(fig, use_container_width=True)

    monthly = filtered.groupby("Month")["Total"].sum().reset_index()
    fig = px.bar(monthly, x="Month", y="Total",
                 title="月度销售额",
                 color="Total", color_continuous_scale="Reds")
    st.plotly_chart(fig, use_container_width=True)

# ===== Tab4: 支付方式 =====
with tab4:
    st.subheader("支付方式分析")

    pay_stats = filtered.groupby("Payment").agg(
        总消费=("Total", "sum"),
        平均消费=("Total", "mean"),
        使用次数=("Total", "count")
    ).reset_index()

    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(pay_stats, values="使用次数", names="Payment",
                     title="支付方式使用占比", hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(pay_stats, x="Payment", y="平均消费",
                     title="各支付方式平均客单价",
                     color="平均消费", color_continuous_scale="Viridis")
        st.plotly_chart(fig, use_container_width=True)

    pay_line = filtered.pivot_table(values="Total", index="Product line", columns="Payment", aggfunc="sum").reset_index()
    fig = px.bar(pay_line, x="Product line", y=pay_line.columns[1:],
                 barmode="group", title="各品类支付方式偏好")
    st.plotly_chart(fig, use_container_width=True)

# ===== Tab5: 门店对比 =====
with tab5:
    st.subheader("门店对比分析")

    branch_stats = filtered.groupby("Branch").agg(
        总销售额=("Total", "sum"),
        平均客单价=("Total", "mean"),
        平均评分=("Rating", "mean"),
        总毛利润=("gross income", "sum")
    ).reset_index()

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(branch_stats, x="Branch", y="总销售额",
                     title="各门店总销售额",
                     color="总销售额", color_continuous_scale="Reds")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(branch_stats, x="Branch", y="总毛利润",
                     title="各门店总毛利润",
                     color="总毛利润", color_continuous_scale="Greens")
        st.plotly_chart(fig, use_container_width=True)

    branch_line = filtered.pivot_table(values="Total", index="Product line", columns="Branch", aggfunc="sum").reset_index()
    fig = px.bar(branch_line, x="Product line", y=branch_line.columns[1:],
                 barmode="group", title="门店 x 品类 销售对比")
    st.plotly_chart(fig, use_container_width=True)

# ===== Tab6: 预测模型 =====
with tab6:
    st.subheader("消费额预测模型")

    # 特征工程
    le_branch = LabelEncoder()
    le_customer = LabelEncoder()
    le_gender = LabelEncoder()
    le_product = LabelEncoder()
    le_payment = LabelEncoder()

    model_df = df.copy()
    model_df["Branch_enc"] = le_branch.fit_transform(model_df["Branch"])
    model_df["Customer_enc"] = le_customer.fit_transform(model_df["Customer type"])
    model_df["Gender_enc"] = le_gender.fit_transform(model_df["Gender"])
    model_df["Product_enc"] = le_product.fit_transform(model_df["Product line"])
    model_df["Payment_enc"] = le_payment.fit_transform(model_df["Payment"])
    model_df["Hour"] = model_df["Time"].dt.hour
    model_df["DayOfWeek"] = model_df["Date"].dt.dayofweek
    model_df["Month"] = model_df["Date"].dt.month
    model_df["IsWeekend"] = (model_df["DayOfWeek"] >= 5).astype(int)

    feature_cols = ["Branch_enc", "Customer_enc", "Gender_enc", "Product_enc",
                    "Payment_enc", "Unit price", "Quantity", "Hour", "DayOfWeek", "Month", "IsWeekend"]

    X = model_df[feature_cols]
    y = model_df["Total"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    # 模型指标
    col1, col2 = st.columns(2)
    with col1:
        st.metric("模型 R2", f"{r2:.4f}")
    with col2:
        st.metric("模型 MAE", f"{mae:.2f}")

    # 特征重要性
    importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True)
    feat_cn = {
        "Unit price": "单价", "Quantity": "数量", "Product_enc": "品类",
        "Hour": "小时", "DayOfWeek": "星期", "Payment_enc": "支付方式",
        "Branch_enc": "门店", "Customer_enc": "客户类型", "Gender_enc": "性别",
        "Month": "月份", "IsWeekend": "是否周末"
    }
    importance.index = [feat_cn.get(f, f) for f in importance.index]

    fig = px.bar(importance, orientation="h", title="特征重要性排名")
    st.plotly_chart(fig, use_container_width=True)

    # 预测 vs 真实
    compare = pd.DataFrame({"真实值": y_test.values, "预测值": y_pred})
    fig = px.scatter(compare, x="真实值", y="预测值", opacity=0.5,
                     title="预测值 vs 真实值")
    fig.add_shape(type="line", x0=compare["真实值"].min(), y0=compare["真实值"].min(),
                  x1=compare["真实值"].max(), y1=compare["真实值"].max(),
                  line=dict(color="red", dash="dash"))
    st.plotly_chart(fig, use_container_width=True)

    # 交互预测
    st.markdown("---")
    st.subheader("交互式消费额预测")

    col1, col2, col3 = st.columns(3)
    with col1:
        pred_branch = st.selectbox("门店", df["Branch"].unique())
        pred_customer = st.selectbox("客户类型", df["Customer type"].unique())
        pred_gender = st.selectbox("性别", df["Gender"].unique())
    with col2:
        pred_product = st.selectbox("品类", df["Product line"].unique())
        pred_payment = st.selectbox("支付方式", df["Payment"].unique())
        pred_hour = st.slider("购物时段", 10, 20, 14)
    with col3:
        pred_price = st.slider("单价", 1.0, 100.0, 50.0, step=0.5)
        pred_qty = st.slider("数量", 1, 10, 5)
        pred_weekend = st.checkbox("是否周末")

    if st.button("预测消费额", type="primary"):
        input_data = pd.DataFrame({
            "Branch_enc": [le_branch.transform([pred_branch])[0]],
            "Customer_enc": [le_customer.transform([pred_customer])[0]],
            "Gender_enc": [le_gender.transform([pred_gender])[0]],
            "Product_enc": [le_product.transform([pred_product])[0]],
            "Payment_enc": [le_payment.transform([pred_payment])[0]],
            "Unit price": [pred_price],
            "Quantity": [pred_qty],
            "Hour": [pred_hour],
            "DayOfWeek": [5 if pred_weekend else 2],
            "Month": [1],
            "IsWeekend": [1 if pred_weekend else 0]
        })
        pred_result = model.predict(input_data)[0]
        st.success(f"预测消费额: {pred_result:,.2f}")

# ===== 页脚 =====
st.markdown("---")
st.markdown("<center>超市销售数据分析仪表盘 | 数据科学与大数据技术</center>", unsafe_allow_html=True)
