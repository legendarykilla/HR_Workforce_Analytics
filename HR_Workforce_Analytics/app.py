import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

# -------------------------------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & STYLING
# -------------------------------------------------------------------------------------------------
st.set_page_config(page_title="HR Workforce Analytics & Attrition", page_icon="👤", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { border: 1px solid #e0e0e0; border-radius: 5px; padding: 15px; background-color: #ffffff; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    .stMetric label { font-size: 14px; color: #555555; }
    .stMetric div[data-testid="stMetricValue"] { font-size: 24px; font-weight: bold; color: #2c3e50; }
    h1, h2, h3 { color: #2c3e50; }
    </style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------------------------------------------
# 2. DATA GENERATION & PIPELINE (Import, Clean, Transform)
# -------------------------------------------------------------------------------------------------
@st.cache_data(ttl=3600)
def load_and_process_hr_data():
    """
    Simulates importing HRIS data, cleaning it, and engineering features 
    like Salary Z-scores and Turnover Costs.
    """
    np.random.seed(42)
    
    # --- SIMULATE DATA IMPORT ---
    departments = ['Sales', 'Research & Development', 'Human Resources', 'Finance', 'IT']
    job_roles = ['Sales Exec', 'Research Scientist', 'HR Manager', 'Finance Analyst', 'IT Support', 'Director']
    genders = ['Male', 'Female']
    
    n_employees = 1500
    data = {
        'Employee_ID': [f'EMP-{str(i).zfill(4)}' for i in range(1, n_employees + 1)],
        'Department': np.random.choice(departments, n_employees, p=[0.3, 0.4, 0.1, 0.1, 0.1]),
        'Job_Role': np.random.choice(job_roles, n_employees),
        'Age': np.random.normal(38, 8, n_employees).clip(22, 60).astype(int),
        'Gender': np.random.choice(genders, n_employees, p=[0.55, 0.45]),
        'Distance_From_Home': np.random.choice(range(1, 30), n_employees, p=[0.3] + [0.7/28]*28),
        'Monthly_Income': np.random.lognormal(mean=8.5, sigma=0.4, size=n_employees).clip(3000, 20000).astype(int),
        'OverTime': np.random.choice(['Yes', 'No'], n_employees, p=[0.25, 0.75]),
        'Tenure_Years': np.random.gamma(shape=2, scale=3, size=n_employees).clip(0, 20).astype(int),
        'Job_Satisfaction': np.random.choice([1, 2, 3, 4], n_employees, p=[0.1, 0.2, 0.4, 0.3])
    }
    df = pd.DataFrame(data)
    
    # Inject missing values into Job_Satisfaction to demonstrate cleaning
    missing_indices = np.random.choice(df.index, size=int(n_employees * 0.05), replace=False)
    df.loc[missing_indices, 'Job_Satisfaction'] = np.nan

    # --- DATA CLEANING ---
    # 1. Impute missing Job_Satisfaction scores with the median score of their respective Department
    df['Job_Satisfaction'] = df.groupby('Department')['Job_Satisfaction'].transform(
        lambda x: x.fillna(x.median())
    )
    
    # 2. Standardize string formatting (strip whitespaces, title case)
    df['Job_Role'] = df['Job_Role'].str.strip().str.title()
    
    # --- FEATURE ENGINEERING ---
    # 1. Bin Age into generations for demographic analysis
    bins = [20, 30, 40, 50, 61]
    labels = ['20-29 (Gen Z/Mill)', '30-39 (Mill)', '40-49 (Gen X)', '50-60 (Boomer)']
    df['Age_Group'] = pd.cut(df['Age'], bins=bins, labels=labels)
    
    # 2. Calculate Salary Z-score within Job Roles to identify underpaid employees relative to peers
    df['Salary_Zscore'] = df.groupby('Job_Role')['Monthly_Income'].transform(
        lambda x: stats.zscore(x, nan_policy='omit')
    )
    
    # 3. Simulate Attrition (Target Variable) based on drivers to make the dashboard realistic
    # Base probability
    prob_churn = 0.10 
    # Drivers: Underpaid (low z-score), OverTime, Far commute, Low satisfaction
    prob_churn += np.where(df['Salary_Zscore'] < -0.5, 0.15, 0)
    prob_churn += np.where(df['OverTime'] == 'Yes', 0.15, 0)
    prob_churn += np.where(df['Distance_From_Home'] > 15, 0.10, 0)
    prob_churn += np.where(df['Job_Satisfaction'] <= 2, 0.15, 0)
    
    # Convert probabilities to binary outcome
    df['Attrition'] = np.where(np.random.rand(n_employees) < prob_churn, 'Yes', 'No')
    
    # 4. Calculate Estimated Cost of Turnover (1.5x Annual Salary for churned employees)
    df['Annual_Salary'] = df['Monthly_Income'] * 12
    df['Turnover_Cost'] = np.where(df['Attrition'] == 'Yes', df['Annual_Salary'] * 1.5, 0)
    
    return df

df = load_and_process_hr_data()

# -------------------------------------------------------------------------------------------------
# 3. SIDEBAR FILTERS (UI/UX)
# -------------------------------------------------------------------------------------------------
st.sidebar.markdown("## 🎛️ Dashboard Filters")

selected_depts = st.sidebar.multiselect(
    "Select Department(s)", 
    options=df['Department'].unique(), 
    default=df['Department'].unique()
)

selected_roles = st.sidebar.multiselect(
    "Select Job Role(s)", 
    options=df['Job_Role'].unique(), 
    default=df['Job_Role'].unique()
)

status_filter = st.sidebar.radio(
    "View Employee Segment:",
    options=["All Employees", "Active Employees", "Churned Employees"]
)

# Apply filters
filtered_df = df[df['Department'].isin(selected_depts) & df['Job_Role'].isin(selected_roles)]

if status_filter == "Active Employees":
    filtered_df = filtered_df[filtered_df['Attrition'] == 'No']
elif status_filter == "Churned Employees":
    filtered_df = filtered_df[filtered_df['Attrition'] == 'Yes']

st.sidebar.markdown("---")
st.sidebar.markdown("ℹ️ **Data Note:** Missing satisfaction scores imputed via department median.")

# -------------------------------------------------------------------------------------------------
# 4. MAIN DASHBOARD BODY
# -------------------------------------------------------------------------------------------------
st.title("👤 HR Workforce Analytics & Attrition Predictor")
st.markdown("Analyzing workforce demographics, compensation equity, and attrition drivers to retain top talent.")

# --- TOP KPI ROW ---
st.markdown("### 📊 Workforce KPIs")
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

total_employees = len(filtered_df)
overall_attrition_rate = (len(filtered_df[filtered_df['Attrition'] == 'Yes']) / total_employees * 100) if total_employees > 0 else 0
avg_tenure = filtered_df['Tenure_Years'].mean()
total_turnover_cost = filtered_df['Turnover_Cost'].sum()

with kpi1:
    st.metric(label="Total Headcount (Filtered)", value=f"{total_employees:,}")
with kpi2:
    st.metric(label="Attrition Rate", value=f"{overall_attrition_rate:.1f}%", delta="Target: < 10%", delta_color="inverse")
with kpi3:
    st.metric(label="Average Tenure", value=f"{avg_tenure:.1f} Years")
with kpi4:
    st.metric(label="Est. Cost of Turnover (Annual)", value=f"${total_turnover_cost:,.0f}", delta="Critical Risk", delta_color="inverse")

st.markdown("---")

# --- TABS LAYOUT ---
tab1, tab2, tab3 = st.tabs(["📈 Attrition Overview", "🧬 Demographic Drivers", "💰 Compensation Analysis"])

# --- TAB 1: Attrition Overview ---
with tab1:
    col1, col2 = st.columns([1.0, 1.2])
    
    with col1:
        st.markdown("#### Attrition by Department")
        dept_attrition = filtered_df.groupby('Department')['Attrition'].agg(
            Total='count', Churned=lambda x: (x == 'Yes').sum()
        ).reset_index()
        dept_attrition['Attrition_Rate_%'] = (dept_attrition['Churned'] / dept_attrition['Total']) * 100
        
        fig_dept = px.bar(
            dept_attrition,
            x='Department',
            y='Attrition_Rate_%',
            color='Attrition_Rate_%',
            color_continuous_scale='Reds',
            text='Attrition_Rate_%',
            template="plotly_white",
            title="Turnover % by Department"
        )
        fig_dept.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_dept.update_layout(coloraxis_showscale=False, yaxis_title="Attrition Rate (%)", xaxis_title="")
        st.plotly_chart(fig_dept, use_container_width=True)
        
    with col2:
        st.markdown("#### Attrition by Age Group & Gender")
        demographic_attrition = filtered_df.groupby(['Age_Group', 'Gender'])['Attrition'].agg(
            Total='count', Churned=lambda x: (x == 'Yes').sum()
        ).reset_index()
        demographic_attrition['Attrition_Rate_%'] = (demographic_attrition['Churned'] / demographic_attrition['Total']) * 100
        
        fig_demo = px.bar(
            demographic_attrition,
            x='Age_Group',
            y='Attrition_Rate_%',
            color='Gender',
            barmode='group',
            template="plotly_white",
            title="Turnover % by Demographic",
            color_discrete_map={'Male': '#3498db', 'Female': '#e74c3c'}
        )
        fig_demo.update_layout(yaxis_title="Attrition Rate (%)", xaxis_title="Age Group")
        st.plotly_chart(fig_demo, use_container_width=True)

# --- TAB 2: Demographic Drivers ---
with tab2:
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("#### Impact of OverTime on Attrition")
        overtime_impact = filtered_df.groupby('OverTime')['Attrition'].agg(
            Total='count', Churned=lambda x: (x == 'Yes').sum()
        ).reset_index()
        overtime_impact['Retention_%'] = ((overtime_impact['Total'] - overtime_impact['Churned']) / overtime_impact['Total']) * 100
        overtime_impact['Attrition_%'] = (overtime_impact['Churned'] / overtime_impact['Total']) * 100
        
        fig_ot = go.Figure(data=[
            go.Bar(name='Retained', x=overtime_impact['OverTime'], y=overtime_impact['Retention_%'], marker_color='#2ecc71'),
            go.Bar(name='Churned', x=overtime_impact['OverTime'], y=overtime_impact['Attrition_%'], marker_color='#e74c3c')
        ])
        fig_ot.update_layout(barmode='stack', title="Retention vs. Churn by Overtime Status", template="plotly_white", yaxis_title="% of Employees")
        st.plotly_chart(fig_ot, use_container_width=True)
        
    with col4:
        st.markdown("#### Distance From Home vs. Attrition")
        fig_dist = px.histogram(
            filtered_df,
            x="Distance_From_Home",
            color="Attrition",
            marginal="box",
            nbins=15,
            color_discrete_map={'Yes': '#e74c3c', 'No': '#2ecc71'},
            template="plotly_white",
            title="Distribution of Commute Distance (Churned vs Retained)"
        )
        fig_dist.update_layout(xaxis_title="Distance From Home (Miles)", yaxis_title="Employee Count")
        st.plotly_chart(fig_dist, use_container_width=True)

# --- TAB 3: Compensation Analysis ---
with tab3:
    st.markdown("#### Compensation Equity (Salary Z-Score by Job Role)")
    st.write("A Z-score < 0 means the employee is paid below the average for their specific role. This is a leading indicator for attrition.")
    
    fig_comp = px.box(
        filtered_df,
        x="Job_Role",
        y="Salary_Zscore",
        color="Attrition",
        color_discrete_map={'Yes': '#e74c3c', 'No': '#2ecc71'},
        template="plotly_white",
        title="Salary Z-Score Distribution by Job Role & Attrition Status"
    )
    fig_comp.add_hline(y=0, line_dash="dash", line_color="gray", annotation_text="Role Average Salary")
    fig_comp.update_layout(xaxis_title="Job Role", yaxis_title="Salary Z-Score (Relative to Peers)")
    st.plotly_chart(fig_comp, use_container_width=True)

# --- DECISION MAKING FOOTER ---
st.markdown("---")
with st.expander("💡 Strategic Decision Making Summary (Auto-Generated)"):
    # Dynamic calculations for insights
    ot_churn = filtered_df[(filtered_df['OverTime'] == 'Yes') & (filtered_df['Attrition'] == 'Yes')]
    ot_churn_rate = (len(ot_churn) / len(filtered_df[filtered_df['OverTime'] == 'Yes']) * 100) if len(filtered_df[filtered_df['OverTime'] == 'Yes']) > 0 else 0
    
    far_churn = filtered_df[(filtered_df['Distance_From_Home'] > 15) & (filtered_df['Attrition'] == 'Yes')]
    far_churn_rate = (len(far_churn) / len(filtered_df[filtered_df['Distance_From_Home'] > 15]) * 100) if len(filtered_df[filtered_df['Distance_From_Home'] > 15]) > 0 else 0
    
    underpaid_churn = filtered_df[(filtered_df['Salary_Zscore'] < -0.5) & (filtered_df['Attrition'] == 'Yes')]
    
    st.markdown(f"""
    **Based on the current data filters, HR Leadership should take the following actions:**
    
    1. **Overtime Policy Review:** Employees working overtime are churning at a rate of **{ot_churn_rate:.1f}%**. 
       *Decision:* HR must audit departments with high overtime usage. Implement strict caps on mandatory overtime and hire contract workers to handle peak loads instead of burning out full-time staff.
       
    2. **Remote Work / Hybrid Flexibility:** Employees commuting more than 15 miles are churning at a rate of **{far_churn_rate:.1f}%**. 
       *Decision:* Introduce a hybrid work model (e.g., 3 days in-office) for employees living >15 miles away. This is a zero-cost benefit that directly targets a high-risk group.
       
    3. **Compensation Adjustments:** There are currently **{len(underpaid_churn)}** churned employees who were being paid significantly below their role's market rate (Z-score < -0.5). 
       *Decision:* Finance and HR must immediately audit the salaries of active employees who fall into the Z-score < -0.5 bracket. Budget for immediate market-correction raises to prevent further turnover.
    """)