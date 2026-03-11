import streamlit as st
import pandas as pd
import seaborn as sns
import plotly.express as px
import numpy as np
from sklearn.linear_model import LinearRegression

# 1. Page Configuration
st.set_page_config(
    page_title="Smart Tip Predictor | AI Dashboard",
    page_icon="🕶️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Professional Styling (CSS)
st.markdown("""
    <style>
    /* Main Background */
    .stApp {
        background-color: #0f172a;
        color: #f1f5f9;
    }
    /* Metric Card Styling */
    div[data-testid="stMetricValue"] {
        font-size: 2.2rem;
        font-weight: 700;
        color: #38bdf8;
    }
    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #1e293b;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        background-color: #3b82f6 !important;
        color: white !important;
    }
    /* Custom Card Container */
    .prediction-card {
        background: rgba(30, 41, 59, 0.7);
        padding: 25px;
        border-radius: 15px;
        border-left: 5px solid #3b82f6;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# 3. Load Data
@st.cache_data
def load_data():
    data = sns.load_dataset('tips')
    # Standardizing for consistency
    return data

df = load_data()

# --- SIDEBAR: Professional Controls ---
with st.sidebar:
    #st.image("https://cdn-icons-png.flaticon.com/512/3143/3143560.png", width=80) # Generic AI icon
    st.title("⚙️Control Panel")
    st.markdown("Adjust parameters to see how ML predicts tipping behavior.")
    
    st.divider()
    
    st.subheader("⚙️ Model Inputs")
    bill_input = st.slider("Total Bill Amount ($)", min_value=5, max_value=100, value=25, help="Select the expected bill amount.")
    size_input = st.select_slider("Table Size (People)", options=[1, 2, 3, 4, 5, 6], value=2)
    
    st.divider()
    st.info("Model: Linear Regression\nDataset: Seaborn Tips")

# --- ML ENGINE ---
X = df[['total_bill', 'size']]
y = df['tip']
model = LinearRegression().fit(X, y)

user_data = pd.DataFrame({'total_bill': [bill_input], 'size': [size_input]})
prediction = model.predict(user_data)[0]
tip_percent = (prediction / bill_input) * 100

# --- MAIN CONTENT ---
st.markdown(f"# 🕶️ Smart Tip Analysis Dashboard")
st.markdown("#### *Leveraging Linear Regression to optimize service insights*")

# Tabs
tab1, tab2, tab3 = st.tabs(["🎯 Prediction Engine", "📈 Business Intelligence", "📋 Data Explorer"])

with tab1:
    # Prediction Header Card
    st.markdown(f"""
        <div class="prediction-card">
            <h3>Prediction for Table of {size_input}</h3>
            <p>Based on a bill of <b>${bill_input:.2f}</b>, the model estimates a tip of:</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Tip", f"${prediction:.2f}")
    col2.metric("Tip Percentage", f"{tip_percent:.1f}%")
    col3.metric("Total Bill (Incl. Tip)", f"${bill_input + prediction:.2f}")

    st.divider()
    
    st.subheader("Visual Analysis")
    fig = px.scatter(df, x="total_bill", y="tip", color="day", size="size", 
                     hover_data=['time', 'sex'], template="plotly_dark",
                     color_discrete_sequence=px.colors.qualitative.Safe)
    
    fig.add_hline(y=prediction, line_dash="dash", line_color="#fbbf24", 
                  annotation_text=f"Your Prediction: ${prediction:.2f}", 
                  annotation_position="top left")
    
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Operational Insights")
    c1, c2 = st.columns(2)
    
    with c1:
        avg_tip_day = df.groupby('day', observed=True)['tip'].mean().reset_index()
        fig_bar = px.bar(avg_tip_day, x='day', y='tip', title="Average Tip by Day of Week",
                         color_discrete_sequence=['#3b82f6'], template="plotly_dark")
        st.plotly_chart(fig_bar, use_container_width=True)
        
    with c2:
        fig_box = px.box(df, x="day", y="tip", color="smoker", title="Tipping Variance: Smokers vs Non-Smokers",
                         template="plotly_dark", color_discrete_map={"Yes": "#f87171", "No": "#4ade80"})
        st.plotly_chart(fig_box, use_container_width=True)

with tab3:
    st.subheader("Dataset Inspector")
    # Handling numeric highlight
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    st.dataframe(
        df.style.background_gradient(cmap='Blues', subset=numeric_cols),
        use_container_width=True
    )
    
    st.download_button(
        label="Download Full Dataset",
        data=df.to_csv(index=False),
        file_name="restaurant_tips.csv",
        mime="text/csv"
    )

# --- FOOTER ---
st.divider()
st.markdown(
    "<center><small>Deployed by <b>Akbar Pirzada</b> | AI & Machine Learning Developer</small></center>", 
    unsafe_allow_html=True
)