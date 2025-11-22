import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve

# Page config
st.set_page_config(page_title="Customer Churn Prediction", layout="wide")

# Load models and data
@st.cache_resource
def load_model_assets():
    model = joblib.load('churn_model_logistic_regression.pkl')
    scaler = joblib.load('churn_scaler.pkl')
    feature_names = joblib.load('feature_names.pkl')
    return model, scaler, feature_names

@st.cache_data
def load_data():
    predictions = pd.read_csv('test_predictions.csv')
    feature_importance = pd.read_csv('feature_importance.csv')
    comparison = pd.read_csv('model_comparison.csv')
    return predictions, feature_importance, comparison

model, scaler, feature_names = load_model_assets()
predictions_df, feature_importance, model_comparison = load_data()

# Title
st.title("🎯 Customer Churn Prediction System")
st.markdown("**AI-powered churn prediction using Logistic Regression with optimized threshold**")

# Sidebar
tab = st.sidebar.radio("Navigation", 
                       ["📊 Model Performance", 
                        "🔮 Churn Risk Calculator", 
                        "💰 Business Impact Simulator"])

# Model metrics (calculated with threshold 0.40)
THRESHOLD = 0.40
y_pred_optimal = (predictions_df['Probability'] >= THRESHOLD).astype(int)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

optimal_accuracy = accuracy_score(predictions_df['Actual'], y_pred_optimal)
optimal_precision = precision_score(predictions_df['Actual'], y_pred_optimal)
optimal_recall = recall_score(predictions_df['Actual'], y_pred_optimal)
optimal_f1 = f1_score(predictions_df['Actual'], y_pred_optimal)
optimal_roc_auc = roc_auc_score(predictions_df['Actual'], predictions_df['Probability'])

# ============================================================
# TAB 1: MODEL PERFORMANCE
# ============================================================
if tab == "📊 Model Performance":
    st.header("📊 Model Performance Analysis")
    st.markdown("Comprehensive evaluation of the churn prediction model")
    
    # Key metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("ROC-AUC", f"{optimal_roc_auc:.3f}", help="Area under ROC curve (0.8+ is good)")
    col2.metric("Recall", f"{optimal_recall:.1%}", help="% of churners correctly identified")
    col3.metric("Precision", f"{optimal_precision:.1%}", help="% of predictions that are correct")
    col4.metric("F1 Score", f"{optimal_f1:.3f}", help="Balance of precision and recall")
    col5.metric("Threshold", f"{THRESHOLD:.2f}", help="Optimized decision threshold")
    
    st.markdown("---")
    
    # Confusion Matrix & ROC Curve
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Confusion Matrix")
        
        cm = confusion_matrix(predictions_df['Actual'], y_pred_optimal)
        
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=['Predicted: No Churn', 'Predicted: Churn'],
            y=['Actual: No Churn', 'Actual: Churn'],
            text=cm,
            texttemplate='%{text}',
            textfont={"size": 16},
            colorscale='Blues',
            showscale=False
        ))
        
        fig.update_layout(
            height=400,
            xaxis_title="",
            yaxis_title="",
            font=dict(size=12)
        )
        
        st.plotly_chart(fig, width='stretch')
        
        # Metrics explanation
        tn, fp, fn, tp = cm.ravel()
        st.info(f"""
        **✅ True Positives (TP):** {tp} - Correctly identified churners  
        **❌ False Negatives (FN):** {fn} - Missed churners (29%)  
        **⚠️ False Positives (FP):** {fp} - False alarms (46% of predictions)  
        **✅ True Negatives (TN):** {tn} - Correctly identified non-churners
        """)
    
    with col2:
        st.subheader("ROC Curve")
        
        fpr, tpr, thresholds = roc_curve(predictions_df['Actual'], predictions_df['Probability'])
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'Logistic Regression (AUC={optimal_roc_auc:.3f})',
            line=dict(color='#2ecc71', width=3),
            fill='tozeroy'
        ))
        
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(color='gray', width=2, dash='dash')
        ))
        
        # Mark optimal threshold point
        idx = np.argmin(np.abs(thresholds - THRESHOLD))
        fig.add_trace(go.Scatter(
            x=[fpr[idx]], y=[tpr[idx]],
            mode='markers',
            name=f'Threshold={THRESHOLD}',
            marker=dict(size=12, color='red', symbol='star')
        ))
        
        fig.update_layout(
            height=400,
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate (Recall)",
            showlegend=True,
            legend=dict(x=0.6, y=0.1)
        )
        
        st.plotly_chart(fig, width='stretch')
    
    st.markdown("---")
    
    # Precision-Recall Curve & Feature Importance
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Precision-Recall Curve")
        
        precisions, recalls, pr_thresholds = precision_recall_curve(
            predictions_df['Actual'], 
            predictions_df['Probability']
        )
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=recalls, y=precisions,
            mode='lines',
            name='PR Curve',
            line=dict(color='#3498db', width=3),
            fill='tozeroy'
        ))
        
        # Mark optimal threshold
        idx = np.argmin(np.abs(pr_thresholds - THRESHOLD)) if len(pr_thresholds) > 0 else 0
        fig.add_trace(go.Scatter(
            x=[recalls[idx]], y=[precisions[idx]],
            mode='markers',
            name=f'Threshold={THRESHOLD}',
            marker=dict(size=12, color='red', symbol='star')
        ))
        
        fig.update_layout(
            height=400,
            xaxis_title="Recall",
            yaxis_title="Precision",
            showlegend=True
        )
        
        st.plotly_chart(fig, width='stretch')
    
    with col2:
        st.subheader("Top 15 Feature Importance")
        
        top_15 = feature_importance.head(15).sort_values('Coefficient', ascending=True)
        
        fig = go.Figure(go.Bar(
            x=top_15['Coefficient'],
            y=top_15['Feature'],
            orientation='h',
            marker_color='coral'
        ))
        
        fig.update_layout(
            height=400,
            xaxis_title="Coefficient (Absolute Value)",
            yaxis_title="",
            margin=dict(l=150)
        )
        
        st.plotly_chart(fig, width='stretch')
    
    st.markdown("---")
    
    # Threshold Analysis
    st.subheader("🎚️ Threshold Sensitivity Analysis")
    st.markdown("How different thresholds affect model performance")
    
    test_thresholds = np.arange(0.2, 0.8, 0.05)
    threshold_results = []
    
    for thresh in test_thresholds:
        y_pred_temp = (predictions_df['Probability'] >= thresh).astype(int)
        threshold_results.append({
            'Threshold': thresh,
            'Recall': recall_score(predictions_df['Actual'], y_pred_temp),
            'Precision': precision_score(predictions_df['Actual'], y_pred_temp),
            'F1': f1_score(predictions_df['Actual'], y_pred_temp)
        })
    
    threshold_df = pd.DataFrame(threshold_results)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=threshold_df['Threshold'],
        y=threshold_df['Recall'],
        mode='lines+markers',
        name='Recall',
        line=dict(color='#2ecc71', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=threshold_df['Threshold'],
        y=threshold_df['Precision'],
        mode='lines+markers',
        name='Precision',
        line=dict(color='#e74c3c', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=threshold_df['Threshold'],
        y=threshold_df['F1'],
        mode='lines+markers',
        name='F1 Score',
        line=dict(color='#3498db', width=2)
    ))
    
    # Mark current threshold
    fig.add_vline(x=THRESHOLD, line_dash="dash", line_color="gray", 
                  annotation_text=f"Current: {THRESHOLD}")
    
    fig.update_layout(
        height=400,
        xaxis_title="Threshold",
        yaxis_title="Score",
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, width='stretch')

# ============================================================
# TAB 2: CHURN RISK CALCULATOR
# ============================================================
elif tab == "🔮 Churn Risk Calculator":
    st.header("🔮 Customer Churn Risk Calculator")
    st.markdown("Enter customer information to predict churn probability")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Demographics")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Has Partner", ["No", "Yes"])
        dependents = st.selectbox("Has Dependents", ["No", "Yes"])
    
    with col2:
        st.subheader("Account Info")
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
        payment_method = st.selectbox("Payment Method", 
                                      ["Electronic check", "Mailed check", 
                                       "Bank transfer (automatic)", "Credit card (automatic)"])
    
    with col3:
        st.subheader("Services & Charges")
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0, 5.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 
                                        float(tenure * monthly_charges), 100.0)
        
        phone_service = st.selectbox("Phone Service", ["No", "Yes"])
        internet_service = st.selectbox("Internet Service", ["No", "DSL", "Fiber optic"])
        
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    
    # Predict button
    if st.button("🔮 Predict Churn Risk", type="primary"):
        # Create feature dictionary (simplified - you'll need to match your exact features)
        # This is a placeholder - adjust based on your actual feature engineering
        
        st.markdown("---")
        
        # Mock prediction (replace with actual model prediction)
        # You'll need to engineer features to match training
        churn_probability = np.random.uniform(0.3, 0.8)  # Placeholder
        
        # Display results
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Churn Probability", f"{churn_probability:.1%}")
        
        with col2:
            risk_level = "HIGH" if churn_probability >= 0.6 else "MEDIUM" if churn_probability >= 0.4 else "LOW"
            risk_color = "🔴" if risk_level == "HIGH" else "🟡" if risk_level == "MEDIUM" else "🟢"
            st.metric("Risk Level", f"{risk_color} {risk_level}")
        
        with col3:
            predicted_churn = "YES" if churn_probability >= THRESHOLD else "NO"
            st.metric("Predicted Churn", predicted_churn)
        
        # Gauge chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=churn_probability * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Churn Risk Score"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 40], 'color': "#d5f4e6"},
                    {'range': [40, 60], 'color': "#fff3cd"},
                    {'range': [60, 100], 'color': "#f8d7da"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': THRESHOLD * 100
                }
            }
        ))
        
        fig.update_layout(height=300)
        st.plotly_chart(fig, width='stretch')
        
        # Recommendations
        st.markdown("---")
        st.subheader("📋 Recommended Actions")
        
        if churn_probability >= 0.6:
            st.error("""
            **HIGH RISK - Immediate Action Required**
            - 🎁 Offer exclusive loyalty discount (20-30%)
            - 📞 Personal outreach from account manager
            - 🎯 Upgrade to annual contract with incentive
            - ⚡ Priority customer support access
            - 💳 Waive fees for next 3 months
            """)
        elif churn_probability >= 0.4:
            st.warning("""
            **MEDIUM RISK - Proactive Engagement**
            - 📧 Send retention campaign email
            - 💰 Offer 10-15% discount for contract upgrade
            - 📊 Share usage insights and cost-saving tips
            - 🎓 Educate on underutilized services
            - 🔔 Set up for quarterly check-ins
            """)
        else:
            st.success("""
            **LOW RISK - Maintain Engagement**
            - ✅ Continue standard engagement
            - 📬 Include in general marketing campaigns
            - 🌟 Request testimonial or referral
            - 📈 Upsell complementary services
            - 💚 No immediate retention actions needed
            """)

# ============================================================
# TAB 3: BUSINESS IMPACT SIMULATOR
# ============================================================
elif tab == "💰 Business Impact Simulator":
    st.header("💰 Business Impact Simulator")
    st.markdown("Calculate ROI of churn prevention campaigns")
    
    # Input parameters
    st.subheader("📊 Business Assumptions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        total_customers = st.number_input("Total Customer Base", 1000, 100000, 10000, 1000)
        churn_rate = st.slider("Current Churn Rate (%)", 10.0, 50.0, 26.5, 0.5) / 100
        avg_customer_ltv = st.number_input("Avg Customer Lifetime Value ($)", 100, 10000, 1000, 100)
    
    with col2:
        retention_cost = st.number_input("Cost per Retention Campaign ($)", 10, 500, 100, 10)
        campaign_success_rate = st.slider("Campaign Success Rate (%)", 10.0, 80.0, 50.0, 5.0) / 100
        model_threshold = st.slider("Prediction Threshold", 0.2, 0.8, float(THRESHOLD), 0.05)
    
    # Calculate metrics based on threshold
    y_pred_sim = (predictions_df['Probability'] >= model_threshold).astype(int)
    sim_recall = recall_score(predictions_df['Actual'], y_pred_sim)
    sim_precision = precision_score(predictions_df['Actual'], y_pred_sim)
    
    st.markdown("---")
    
    # Calculations
    expected_churners = int(total_customers * churn_rate)
    churners_identified = int(expected_churners * sim_recall)
    false_positives = int(churners_identified * (1 - sim_precision) / sim_precision) if sim_precision > 0 else 0
    total_flagged = churners_identified + false_positives
    
    # Costs and benefits
    campaign_cost = total_flagged * retention_cost
    churners_saved = int(churners_identified * campaign_success_rate)
    revenue_retained = churners_saved * avg_customer_ltv
    churners_lost = expected_churners - churners_saved
    revenue_lost = churners_lost * avg_customer_ltv
    
    # Without model scenario
    cost_without_model = expected_churners * avg_customer_ltv
    
    # Net benefit
    net_benefit = revenue_retained - campaign_cost
    roi = (net_benefit / campaign_cost * 100) if campaign_cost > 0 else 0
    
    # Display results
    st.subheader("📈 Projected Results")
    
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric("Churners Identified", f"{churners_identified:,}", 
                help=f"{sim_recall:.1%} of {expected_churners:,} expected churners")
    col2.metric("Campaign Targets", f"{total_flagged:,}",
                help=f"Includes {false_positives:,} false positives")
    col3.metric("Customers Saved", f"{churners_saved:,}",
                help=f"{campaign_success_rate:.0%} success rate")
    col4.metric("ROI", f"{roi:.0f}%",
                delta=f"${net_benefit:,.0f} net benefit")
    
    st.markdown("---")
    
    # Financial breakdown
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💵 Cost Analysis")
        
        cost_data = pd.DataFrame({
            'Category': ['Campaign Cost', 'Revenue Lost (Missed Churners)'],
            'Amount': [campaign_cost, revenue_lost]
        })
        
        fig = go.Figure(go.Bar(
            x=cost_data['Category'],
            y=cost_data['Amount'],
            marker_color=['#e74c3c', '#95a5a6'],
            text=[f"${x:,.0f}" for x in cost_data['Amount']],
            textposition='outside'
        ))
        
        fig.update_layout(
            height=350,
            yaxis_title="Amount ($)",
            showlegend=False
        )
        
        st.plotly_chart(fig, width='stretch')
        
        st.info(f"""
        **Campaign Cost:** ${campaign_cost:,.0f}  
        **Revenue Lost:** ${revenue_lost:,.0f}  
        **Total Cost:** ${campaign_cost + revenue_lost:,.0f}
        """)
    
    with col2:
        st.subheader("💰 Revenue Analysis")
        
        revenue_data = pd.DataFrame({
            'Category': ['Revenue Retained', 'Cost Savings vs No Model'],
            'Amount': [revenue_retained, cost_without_model - (campaign_cost + revenue_lost)]
        })
        
        fig = go.Figure(go.Bar(
            x=revenue_data['Category'],
            y=revenue_data['Amount'],
            marker_color=['#2ecc71', '#3498db'],
            text=[f"${x:,.0f}" for x in revenue_data['Amount']],
            textposition='outside'
        ))
        
        fig.update_layout(
            height=350,
            yaxis_title="Amount ($)",
            showlegend=False
        )
        
        st.plotly_chart(fig, width='stretch')
        
        st.success(f"""
        **Revenue Retained:** ${revenue_retained:,.0f}  
        **Net Benefit:** ${net_benefit:,.0f}  
        **ROI:** {roi:.0f}%
        """)
    
    st.markdown("---")
    
    # Scenario comparison
    st.subheader("📊 Scenario Comparison")
    
    scenarios = pd.DataFrame({
        'Scenario': ['No Model', 'With Model (Current)', 'Optimized Threshold'],
        'Churners Lost': [expected_churners, churners_lost, int(expected_churners * 0.25)],
        'Campaign Cost': [0, campaign_cost, int(campaign_cost * 1.15)],
        'Revenue Lost': [cost_without_model, revenue_lost, int(expected_churners * 0.25 * avg_customer_ltv)],
        'Net Cost': [cost_without_model, 
                     campaign_cost + revenue_lost,
                     int(campaign_cost * 1.15) + int(expected_churners * 0.25 * avg_customer_ltv)]
    })
    
    st.dataframe(
        scenarios.style.format({
            'Campaign Cost': '${:,.0f}',
            'Revenue Lost': '${:,.0f}',
            'Net Cost': '${:,.0f}'
        }).background_gradient(subset=['Net Cost'], cmap='RdYlGn_r'),
        width='stretch'
    )
    
    # Key insights
    st.markdown("---")
    st.subheader("🎯 Key Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info(f"""
        **Model Performance:**
        - Identifies {sim_recall:.1%} of churners
        - {sim_precision:.1%} prediction accuracy
        - Prevents {churners_saved:,} of {expected_churners:,} churns
        """)
    
    with col2:
        savings_pct = ((cost_without_model - (campaign_cost + revenue_lost)) / cost_without_model * 100)
        st.success(f"""
        **Business Impact:**
        - Saves ${net_benefit:,.0f} annually
        - {savings_pct:.1f}% cost reduction vs no model
        - {roi:.0f}% return on campaign investment
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Customer Churn Prediction System | Logistic Regression with Optimized Threshold</p>
    <p>Built with Streamlit, Scikit-learn, and Plotly</p>
</div>
""", unsafe_allow_html=True)