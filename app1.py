import streamlit as st
import pandas as pd
import pickle
import numpy as np
import os
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 2rem;
    }
    .risk-high {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a52 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    .risk-low {
        background: linear-gradient(135deg, #51cf66 0%, #40c057 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #4ECDC4, #44A08D);
    }
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem;
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'history' not in st.session_state:
    st.session_state.history = []

# Paths - Update this to your actual path
BASE_PATH = r"C:\Users\USER\OneDrive\Desktop\Employee Attrition Prediction"

# Load models
@st.cache_resource
def load_models():
    try:
        with open(os.path.join(BASE_PATH, "scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
        with open(os.path.join(BASE_PATH, "log_model.pkl"), "rb") as f:
            model = pickle.load(f)
        with open(os.path.join(BASE_PATH, "threshold.pkl"), "rb") as f:
            threshold = pickle.load(f)
        
        # Get the expected feature names from the scaler
        if hasattr(scaler, 'feature_names_in_'):
            expected_features = list(scaler.feature_names_in_)
        else:
            # If not available, use the original features from your first code
            expected_features = [
                "Age", "OverTime", "MonthlyIncome", "JobSatisfaction",
                "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
                "YearsSinceLastPromotion", "TotalWorkingYears"
            ]
        
        return scaler, model, threshold, expected_features
    except Exception as e:
        st.error(f"Error loading models: {e}")
        # Return dummy models for demo
        return None, None, 0.5, []

scaler, model, threshold, expected_features = load_models()

# Header
st.markdown("""
<div class="main-header">
    <h1 style="text-align: center; margin: 0;">🧠 Employee Attrition Intelligence</h1>
    <p style="text-align: center; margin: 0.5rem 0 0 0; font-size: 1.2rem;">Predict • Explain • Act • Retain</p>
</div>
""", unsafe_allow_html=True)

# Main layout with tabs
tab1, tab2, tab3 = st.tabs([
    "🎯 Individual Assessment", 
    "📊 Team Analytics", 
    "📋 History & Reports"
])

# Tab 1: Individual Assessment
with tab1:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("👤 Employee Profile")
        
        # Create two columns within col1 for better organization
        c1, c2 = st.columns(2)
        
        with c1:
            Age = st.slider("Age", 18, 65, 30, help="Employee's current age")
            MonthlyIncome = st.slider("Monthly Income ($)", 1000, 20000, 5000, step=500,
                                    help="Monthly salary before taxes")
            TotalWorkingYears = st.slider("Total Working Years", 0, 45, 10,
                                        help="Total years of professional experience")
            OverTime = st.radio("Works Overtime?", ["No", "Yes"], 
                              help="Regularly works overtime hours")
        
        with c2:
            JobSatisfaction = st.select_slider("Job Satisfaction", 
                                             options=[1, 2, 3, 4], 
                                             value=3,
                                             help="1 = Low, 4 = High")
            WorkLifeBalance = st.select_slider("Work-Life Balance", 
                                             options=[1, 2, 3, 4], 
                                             value=3,
                                             help="1 = Poor, 4 = Excellent")
            YearsAtCompany = st.slider("Years at Company", 0, 40, 5,
                                     help="Tenure at current organization")
            YearsSinceLastPromotion = st.slider("Years Since Last Promotion", 0, 15, 1,
                                              help="Time since last promotion")
        
        # Calculate YearsInCurrentRole (simplified logic)
        YearsInCurrentRole = min(YearsAtCompany, 3)
        
        analyze = st.button("🔍 Analyze Attrition Risk", use_container_width=True)
    
    with col2:
        st.subheader("📈 Risk Visualization")
        
        if analyze and scaler is not None and model is not None:
            try:
                # Prepare input data - ONLY with features the model was trained on
                input_data = {
                    "Age": Age,
                    "OverTime": 1 if OverTime == "Yes" else 0,
                    "MonthlyIncome": MonthlyIncome,
                    "JobSatisfaction": JobSatisfaction,
                    "WorkLifeBalance": WorkLifeBalance,
                    "YearsAtCompany": YearsAtCompany,
                    "YearsInCurrentRole": YearsInCurrentRole,
                    "YearsSinceLastPromotion": YearsSinceLastPromotion,
                    "TotalWorkingYears": TotalWorkingYears
                }
                
                # Create DataFrame with the exact features in the correct order
                input_df = pd.DataFrame([input_data])
                
                # Ensure the columns are in the same order as during training
                if len(expected_features) > 0:
                    # Reorder columns to match training data
                    missing_cols = set(expected_features) - set(input_df.columns)
                    extra_cols = set(input_df.columns) - set(expected_features)
                    
                    if missing_cols:
                        st.warning(f"⚠️ Adding missing features with default values: {missing_cols}")
                        for col in missing_cols:
                            input_df[col] = 0  # Default value
                    
                    if extra_cols:
                        st.warning(f"⚠️ Removing extra features: {extra_cols}")
                        input_df = input_df.drop(columns=list(extra_cols))
                    
                    # Reorder columns
                    input_df = input_df[expected_features]
                
                # Make prediction
                scaled = scaler.transform(input_df)
                score = model.decision_function(scaled)
                prob = 1 / (1 + np.exp(-score))
                prob = float(prob[0])
                decision = int(prob >= threshold)
                
                # Risk Gauge
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=prob * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Attrition Risk Score", 'font': {'size': 24}},
                    delta={'reference': threshold * 100, 'font': {'size': 16}},
                    number={'font': {'size': 40}, 'suffix': '%'},
                    gauge={
                        'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                        'bar': {'color': "darkblue"},
                        'bgcolor': "white",
                        'borderwidth': 2,
                        'bordercolor': "gray",
                        'steps': [
                            {'range': [0, 30], 'color': '#51cf66'},
                            {'range': [30, 70], 'color': '#ffd43b'},
                            {'range': [70, 100], 'color': '#ff6b6b'}
                        ],
                        'threshold': {
                            'line': {'color': "black", 'width': 4},
                            'thickness': 0.75,
                            'value': threshold * 100
                        }
                    }
                ))
                fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
                st.plotly_chart(fig_gauge, use_container_width=True)
                
                # Risk Level Display
                if decision == 1:
                    st.markdown(f"""
                    <div class="risk-high">
                        <h3 style="margin: 0;">⚠️ HIGH ATTRITION RISK DETECTED</h3>
                        <p style="margin: 0.5rem 0 0 0;">Probability: <strong>{prob:.1%}</strong></p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="risk-low">
                        <h3 style="margin: 0;">✅ LOW ATTRITION RISK</h3>
                        <p style="margin: 0.5rem 0 0 0;">Probability: <strong>{prob:.1%}</strong></p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Feature Impact Visualization (Simplified)
                st.subheader("📊 What's Driving This Risk")
                
                # Create a simple feature impact based on your features
                feature_impact_data = {
                    "Feature": ["Monthly Income", "Job Satisfaction", "Overtime", 
                               "Work-Life Balance", "Years at Company", 
                               "Years Since Promotion", "Age", "Total Experience"],
                    "Impact Score": [
                        max(0, (8500 - MonthlyIncome) / 8500 * 0.3),  # Lower income = higher risk
                        max(0, (4 - JobSatisfaction) / 4 * 0.25),     # Lower satisfaction = higher risk
                        0.15 if OverTime == "Yes" else -0.05,         # Overtime increases risk
                        max(0, (4 - WorkLifeBalance) / 4 * 0.2),      # Poor balance = higher risk
                        max(0, (5 - YearsAtCompany) / 5 * 0.15),      # Shorter tenure = higher risk
                        min(0.25, YearsSinceLastPromotion * 0.05),    # Longer since promo = higher risk
                        max(0, (35 - Age) / 35 * 0.1),                # Younger = slightly higher risk
                        max(0, (10 - TotalWorkingYears) / 10 * 0.1)   # Less experience = higher risk
                    ],
                    "Current Value": [
                        f"${MonthlyIncome:,}",
                        f"{JobSatisfaction}/4",
                        OverTime,
                        f"{WorkLifeBalance}/4",
                        f"{YearsAtCompany} years",
                        f"{YearsSinceLastPromotion} years",
                        f"{Age} years",
                        f"{TotalWorkingYears} years"
                    ]
                }
                
                impact_df = pd.DataFrame(feature_impact_data)
                impact_df["Positive Impact"] = impact_df["Impact Score"] > 0
                
                fig_impact = px.bar(impact_df, 
                                   x='Impact Score', 
                                   y='Feature',
                                   orientation='h',
                                   color='Positive Impact',
                                   color_discrete_map={True: '#FF6B6B', False: '#4ECDC4'},
                                   hover_data={'Current Value': True},
                                   title="Feature Impact on Attrition Risk")
                fig_impact.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig_impact, use_container_width=True)
                
                # Recommendations
                st.subheader("🚀 Recommended Actions")
                
                if decision == 1:
                    cols = st.columns(3)
                    with cols[0]:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h4>💰 Compensation</h4>
                            <p>Current: ${MonthlyIncome:,}</p>
                            <p><strong>Recommendation:</strong> +${MonthlyIncome * 0.15:,.0f}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    with cols[1]:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h4>📅 Career Growth</h4>
                            <p>Last promotion: {YearsSinceLastPromotion} years ago</p>
                            <p><strong>Action:</strong> Plan promotion within 3 months</p>
                        </div>
                        """, unsafe_allow_html=True)
                    with cols[2]:
                        overtime_action = "Reduce overtime" if OverTime == "Yes" else "Maintain balance"
                        st.markdown(f"""
                        <div class="metric-card">
                            <h4>⚖️ Work-Life</h4>
                            <p>Balance: {WorkLifeBalance}/4</p>
                            <p><strong>Action:</strong> {overtime_action}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.info(f"""
                    **Immediate Action Plan:**
                    1. 📅 Schedule 1:1 meeting within 48 hours
                    2. 💬 Conduct stay interview to understand concerns
                    3. 💰 Review total compensation package (target: ${MonthlyIncome * 1.15:,.0f})
                    4. 🎯 Discuss clear career progression path
                    5. 👥 Assign a mentor from leadership team
                    6. 📊 Set up monthly check-ins for next 3 months
                    """)
                else:
                    st.success(f"""
                    **Retention Enhancement Strategies:**
                    
                    **Maintain & Strengthen:**
                    ✅ Continue current engagement practices
                    ✅ Regular positive feedback and recognition
                    
                    **Growth Opportunities:**
                    🎯 Discuss next promotion timeline (6-12 months)
                    📚 Consider specialized training/certifications
                    🔄 Explore cross-functional projects
                    
                    **Development:**
                    👥 Include in high-potential employee program
                    🌱 Assign stretch assignments for skill development
                    💼 Discuss long-term career aspirations
                    
                    **Monitoring:**
                    📅 Schedule quarterly career development discussions
                    📊 Track engagement and satisfaction metrics
                    """)
                
                # Save to history
                st.session_state.history.append({
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'probability': prob,
                    'risk_level': 'High' if decision == 1 else 'Low',
                    'age': Age,
                    'income': MonthlyIncome,
                    'satisfaction': JobSatisfaction,
                    'overtime': OverTime,
                    'work_life_balance': WorkLifeBalance
                })
                
                # Success message
                st.success("✅ Assessment completed successfully!")
                
            except Exception as e:
                st.error(f"❌ Error during prediction: {str(e)}")
                st.info("💡 Tip: Make sure your input features match what the model was trained on.")
        
        elif analyze:
            st.warning("⚠️ Models not loaded properly. Please check your model files.")

# Tab 2: Team Analytics
with tab2:
    st.subheader("👥 Department Analytics")
    
    # Mock team data for demonstration
    departments = ['Engineering', 'Marketing', 'Sales', 'HR', 'Finance', 'Operations']
    avg_risk = [0.35, 0.42, 0.55, 0.28, 0.31, 0.38]
    high_risk_count = [5, 3, 8, 1, 2, 4]
    total_employees = [45, 28, 35, 20, 25, 32]
    
    team_df = pd.DataFrame({
        'Department': departments,
        'Avg Risk %': [r * 100 for r in avg_risk],
        'High Risk Employees': high_risk_count,
        'Total Employees': total_employees,
        'High Risk %': [(h/t)*100 for h, t in zip(high_risk_count, total_employees)]
    })
    
    # Team overview metrics
    cols = st.columns(4)
    with cols[0]:
        st.metric("Total Departments", len(departments))
    with cols[1]:
        st.metric("Highest Risk Dept", "Sales", "55%")
    with cols[2]:
        st.metric("Total High-Risk", sum(high_risk_count))
    with cols[3]:
        st.metric("Company Avg Risk", "38%")
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        fig1 = px.bar(team_df, 
                     x='Department', 
                     y='Avg Risk %',
                     color='High Risk %',
                     color_continuous_scale='RdYlGn_r',
                     title="Department-wise Attrition Risk",
                     hover_data=['Total Employees', 'High Risk Employees'])
        fig1.update_layout(height=400)
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        fig2 = px.scatter(team_df,
                         x='Total Employees',
                         y='Avg Risk %',
                         size='High Risk Employees',
                         color='Department',
                         hover_name='Department',
                         title="Risk vs Department Size",
                         size_max=60)
        fig2.update_layout(height=400)
        st.plotly_chart(fig2, use_container_width=True)
    
    # Risk factors analysis
    st.subheader("🔍 Key Risk Factors by Department")
    
    risk_factors_data = {
        'Department': departments * 4,
        'Risk Factor': ['Low Compensation']*6 + ['Poor Work-Life Balance']*6 + 
                      ['Lack of Growth']*6 + ['Job Dissatisfaction']*6,
        'Prevalence %': [45, 30, 60, 20, 25, 35] +  # Low Compensation
                       [35, 40, 55, 15, 20, 30] +   # Work-Life Balance
                       [40, 35, 65, 25, 30, 40] +   # Lack of Growth
                       [30, 45, 70, 20, 25, 35]     # Job Dissatisfaction
    }
    
    factors_df = pd.DataFrame(risk_factors_data)
    
    fig_factors = px.bar(factors_df,
                        x='Department',
                        y='Prevalence %',
                        color='Risk Factor',
                        barmode='group',
                        title="Top Risk Factors Prevalence by Department",
                        color_discrete_sequence=px.colors.qualitative.Set3)
    fig_factors.update_layout(height=400)
    st.plotly_chart(fig_factors, use_container_width=True)

# Tab 3: History & Reports
with tab3:
    st.subheader("📋 Assessment History")
    
    if st.session_state.history:
        # Convert history to DataFrame
        history_df = pd.DataFrame(st.session_state.history)
        
        # Display metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Assessments", len(history_df))
        with col2:
            high_risk_count = len(history_df[history_df['risk_level'] == 'High'])
            st.metric("High Risk Cases", high_risk_count)
        with col3:
            avg_prob = history_df['probability'].mean()
            st.metric("Average Risk", f"{avg_prob:.1%}")
        with col4:
            recent_high = len(history_df[history_df['risk_level'] == 'High'].tail(5))
            st.metric("Recent High Risk (Last 5)", recent_high)
        
        # Display as interactive table
        st.dataframe(
            history_df.sort_values('timestamp', ascending=False),
            use_container_width=True
        )
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            if len(history_df) > 1:
                fig_history = px.line(history_df, 
                                     x='timestamp', 
                                     y='probability',
                                     title="Risk Assessment Trend Over Time",
                                     markers=True,
                                     line_shape='spline')
                fig_history.update_traces(line=dict(width=3))
                fig_history.update_layout(height=400)
                st.plotly_chart(fig_history, use_container_width=True)
        
        with col2:
            # Risk distribution pie chart
            if 'risk_level' in history_df.columns:
                risk_counts = history_df['risk_level'].value_counts()
                fig_pie = px.pie(values=risk_counts.values, 
                                names=risk_counts.index,
                                title="Risk Level Distribution",
                                color_discrete_sequence=['#51cf66', '#ff6b6b'],
                                hole=0.4)
                fig_pie.update_traces(textposition='inside', textinfo='percent+label')
                fig_pie.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig_pie, use_container_width=True)
        
        # Export options
        st.subheader("📤 Export Data")
        
        col_exp1, col_exp2, col_exp3 = st.columns(3)
        
        with col_exp1:
            # Generate comprehensive report
            report_date = datetime.now().strftime('%Y-%m-%d')
            report_content = f"""
            EMPLOYEE ATTRITION INTELLIGENCE - ANALYTICS REPORT
            {'='*60}
            Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
            
            EXECUTIVE SUMMARY:
            {'-'*60}
            • Total assessments performed: {len(history_df)}
            • High-risk cases identified: {high_risk_count} ({high_risk_count/len(history_df)*100:.1f}%)
            • Average attrition risk probability: {avg_prob:.1%}
            • Most recent high-risk case: {history_df.iloc[-1]['timestamp'] if len(history_df) > 0 else 'N/A'}
            
            KEY INSIGHTS:
            {'-'*60}
            1. Risk Distribution: {risk_counts.get('High', 0)} High, {risk_counts.get('Low', 0)} Low
            2. Average Age of High-Risk: {history_df[history_df['risk_level']=='High']['age'].mean():.1f} years
            3. Average Income of High-Risk: ${history_df[history_df['risk_level']=='High']['income'].mean():,.0f}
            4. Satisfaction Score (High-Risk): {history_df[history_df['risk_level']=='High']['satisfaction'].mean():.1f}/4
            
            RECOMMENDATIONS:
            {'-'*60}
            1. Focus retention efforts on {high_risk_count} high-risk profiles
            2. Review compensation strategy for high-risk employees
            3. Implement proactive engagement programs
            4. Schedule regular risk assessment reviews
            
            DETAILED HISTORY:
            {'-'*60}
            {history_df.to_string()}
            
            {'='*60}
            End of Report
            """
            
            st.download_button(
                "📥 Download Full Report",
                report_content,
                f"attrition_report_{report_date}.txt",
                "text/plain",
                use_container_width=True
            )
        
        with col_exp2:
            # Export as CSV
            csv = history_df.to_csv(index=False)
            st.download_button(
                "📊 Export as CSV",
                csv,
                f"attrition_history_{report_date}.csv",
                "text/csv",
                use_container_width=True
            )
        
        with col_exp3:
            # Clear history button
            if st.button("🗑️ Clear All History", use_container_width=True):
                st.session_state.history = []
                st.rerun()
                
    else:
        st.info("📭 No assessment history yet. Perform assessments in the Individual Assessment tab to see data here.")

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    
    st.divider()
    
    # Display model info
    st.markdown("### ℹ️ Model Information")
    
    if scaler is not None:
        st.success("✅ Models loaded successfully")
        st.caption(f"Features expected: {len(expected_features)}")
        st.caption(f"Risk threshold: {threshold:.2f}")
    else:
        st.error("❌ Models not loaded")
    
    st.divider()
    
    # Risk threshold adjustment
    st.markdown("### 🎚️ Risk Sensitivity")
    if scaler is not None:
        new_threshold = st.slider(
            "Adjust Threshold",
            0.0, 1.0, 
            float(threshold), 
            0.05,
            help="Higher = Fewer alerts (more conservative)\nLower = More alerts (more sensitive)"
        )
        
        if abs(new_threshold - threshold) > 0.01:
            threshold = new_threshold
            st.info(f"Threshold updated to: {threshold:.2f}")
    
    st.divider()
    
    # Quick presets
    st.markdown("### 🚀 Quick Profiles")
    preset = st.selectbox(
        "Load Sample Profile",
        ["Select a profile...", "⭐ High Performer", "⚠️ At Risk", 
         "👶 New Hire", "👑 Leadership", "🔄 Career Changer"]
    )
    
    if preset != "Select a profile...":
        presets = {
            "⭐ High Performer": {
                "Age": 35, "MonthlyIncome": 8500, "JobSatisfaction": 4,
                "WorkLifeBalance": 3, "YearsAtCompany": 8, "OverTime": "No",
                "YearsSinceLastPromotion": 1, "TotalWorkingYears": 12
            },
            "⚠️ At Risk": {
                "Age": 28, "MonthlyIncome": 4500, "JobSatisfaction": 2,
                "WorkLifeBalance": 2, "YearsAtCompany": 3, "OverTime": "Yes",
                "YearsSinceLastPromotion": 2, "TotalWorkingYears": 5
            },
            "👶 New Hire": {
                "Age": 25, "MonthlyIncome": 4000, "JobSatisfaction": 3,
                "WorkLifeBalance": 4, "YearsAtCompany": 1, "OverTime": "No",
                "YearsSinceLastPromotion": 0, "TotalWorkingYears": 1
            },
            "👑 Leadership": {
                "Age": 45, "MonthlyIncome": 15000, "JobSatisfaction": 4,
                "WorkLifeBalance": 2, "YearsAtCompany": 15, "OverTime": "Yes",
                "YearsSinceLastPromotion": 3, "TotalWorkingYears": 20
            },
            "🔄 Career Changer": {
                "Age": 32, "MonthlyIncome": 6000, "JobSatisfaction": 3,
                "WorkLifeBalance": 3, "YearsAtCompany": 2, "OverTime": "No",
                "YearsSinceLastPromotion": 1, "TotalWorkingYears": 10
            }
        }
        
        selected = presets[preset]
        
        # Use session state to update values
        for key, value in selected.items():
            st.session_state[key] = value
        
        st.success(f"✅ {preset} profile loaded!")
        st.info("Click 'Analyze Attrition Risk' to see results")
    
    st.divider()
    
    # Help & Documentation
    with st.expander("📖 Help & Documentation"):
        st.markdown("""
        **How to Use:**
        
        1. **Individual Assessment Tab:**
           - Fill in employee details
           - Click "Analyze Attrition Risk"
           - View risk score and recommendations
        
        2. **Team Analytics Tab:**
           - View department-level insights
           - Analyze risk factors
           - See cost-benefit analysis
        
        3. **History & Reports Tab:**
           - View past assessments
           - Export data
           - Analyze trends
        
        **Understanding Risk Score:**
        - 🔴 70-100%: High Risk - Immediate action needed
        - 🟡 30-70%: Medium Risk - Monitor closely
        - 🟢 0-30%: Low Risk - Continue good practices
        """)

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: gray; font-size: 0.9rem;">
    <p>🧠 <b>Employee Attrition Intelligence v2.0</b> | Powered by Machine Learning | 
    For HR Decision Support</p>
</div>
""", unsafe_allow_html=True)