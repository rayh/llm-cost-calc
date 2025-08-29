import streamlit as st
import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import re

# Configure page to use wide layout
st.set_page_config(layout="wide", page_title="LLM Cost Analysis")

# Establish an in-memory DuckDB connection
# Or use a file-based connection: duckdb.connect('my_database.duckdb')
conn = duckdb.connect(database=":memory:", read_only=False)

# Load from CSV file
conn.execute("CREATE TABLE my_data AS SELECT * FROM 'llm_cost.csv'")

# Modern models to include in "Reset to Modern" selection
MODERN_MODELS = [
    # OpenAI/Azure - Latest GPT models
    'gpt-4o', 'gpt-4o-mini', 'gpt-4o-2024-11-20', 'gpt-4o-mini-2024-07-18',
    'gpt-4.1', 'gpt-4.1-mini', 'gpt-4.1-nano',
    'gpt-5', 'gpt-5-mini', 'gpt-5-nano',
    'o1', 'o1-mini', 'o3-mini', 'o3-2025-04-16',
    'chatgpt-4o-latest',
    
    # Anthropic - Claude 3.5, 3.7, and 4 series
    'claude-3-5-haiku-20241022', 'claude-3-5-sonnet-20241022', 'claude-3-5-sonnet-20240620',
    'claude-3-7-sonnet-20250219', 'claude-3-opus-20240229',
    'claude-opus-4-1-20250805', 'claude-opus-4-20250514', 'claude-sonnet-4-20250514',
    
    # Google - Gemini 2.0+ and latest 1.5
    'gemini-2.0-flash', 'gemini-2.5-flash', 'gemini-2.5-pro',
    'gemini-1.5-flash', 'gemini-1.5-pro',
    
    # Meta - Llama 3.1+ and 4 series
    'llama-3.1-405b-instruct', 'llama-3.1-70b-instruct', 'llama-3.1-8b-instruct',
    'llama-3.3-70b-instruct', 'llama-3.3-8b-instruct',
    'llama-4-maverick', 'llama-4-scout',
    
    # Mistral - Latest models
    'mistral-large', 'mistral-medium-3', 'mistral-small-3.2',
    'codestral-2501', 'devstral-medium', 'magistral-medium',
    'mixtral-8x22b-instruct',
    
    # DeepSeek - R1 series
    'deepseek-r1', 'deepseek-chat', 'deepseek-v3',
    
    # AWS Nova
    'nova-pro-v1', 'nova-lite-v1', 'nova-micro-v1'
]

def is_modern_model(model_name):
    """Check if a model is in our modern models list."""
    model_lower = model_name.lower()
    return any(modern.lower() in model_lower for modern in MODERN_MODELS)

# Legacy model patterns to exclude
LEGACY_PATTERNS = [
    'davinci', 'curie', 'babbage', 'ada',  # Old OpenAI models
    'claude-v1', 'claude-instant', 'claude-2',  # Old Anthropic models
    'text-', 'code-', 'gpt-3.5-turbo', 'gpt-4-0314', 'gpt-4-0613'  # Other legacy patterns
]

def is_legacy_model(model_name):
    """Check if a model should be excluded as legacy."""
    model_lower = model_name.lower()
    return any(pattern in model_lower for pattern in LEGACY_PATTERNS)

# Create a providers table with aggregated data
conn.execute("""
    CREATE TABLE providers AS 
    SELECT 
        provider,
        COUNT(*) as model_count,
        AVG(input_cost_per_1m) as avg_input_cost,
        AVG(output_cost_per_1m) as avg_output_cost,
        MIN(input_cost_per_1m) as min_input_cost,
        MAX(input_cost_per_1m) as max_input_cost,
        MIN(output_cost_per_1m) as min_output_cost,
        MAX(output_cost_per_1m) as max_output_cost
    FROM my_data 
    WHERE input_cost_per_1m > 0 AND output_cost_per_1m > 0
    GROUP BY provider
    ORDER BY provider
""")

st.title("LLM Cost Analysis Dashboard")

# Initialize session state for model selections
if 'selected_models' not in st.session_state:
    # Get all available provider-model combinations
    all_models_df = conn.execute("""
        SELECT DISTINCT provider, model
        FROM my_data 
        WHERE input_cost_per_1m > 0 AND output_cost_per_1m > 0
        ORDER BY provider, model
    """).fetchdf()
    
    # Filter out legacy models and create provider-model keys
    available_models = []
    modern_selection = []
    
    for _, row in all_models_df.iterrows():
        if not is_legacy_model(row['model']):
            model_key = f"{row['provider']} - {row['model']}"
            available_models.append(model_key)
            
            # Add to modern selection if it matches our modern models list
            if is_modern_model(row['model']):
                modern_selection.append(model_key)
    
    # Default to modern models, fallback to top 20 if none found
    default_selection = modern_selection if modern_selection else available_models[:20]
    st.session_state.selected_models = set(default_selection)
    st.session_state.all_available_models = available_models

# Initialize modal state
if 'show_model_modal' not in st.session_state:
    st.session_state.show_model_modal = False

# Model selection button in sidebar
st.sidebar.header("Model Selection")
selected_models = st.session_state.selected_models
st.sidebar.write(f"**Selected: {len(selected_models)} models**")

if st.sidebar.button("🔧 Configure Models"):
    st.session_state.show_model_modal = True

# Model selection modal
if st.session_state.show_model_modal:
    with st.container():
        st.markdown("---")
        st.subheader("🔧 Model Selection")
        
        col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
        with col1:
            if st.button("Select All"):
                st.session_state.selected_models = set(st.session_state.all_available_models)
                st.rerun()
        with col2:
            if st.button("Clear All"):
                st.session_state.selected_models = set()
                st.rerun()
        with col3:
            if st.button("🔄 Reset to Modern"):
                # Get modern models from available models
                modern_selection = []
                for model_key in st.session_state.all_available_models:
                    provider, model = model_key.split(' - ', 1)
                    if is_modern_model(model):
                        modern_selection.append(model_key)
                st.session_state.selected_models = set(modern_selection)
                st.rerun()
        with col4:
            if st.button("✅ Done"):
                st.session_state.show_model_modal = False
                st.rerun()
        
        # Sort models: selected ones first, then unselected
        all_models = st.session_state.all_available_models
        selected_list = sorted([m for m in all_models if m in selected_models])
        unselected_list = sorted([m for m in all_models if m not in selected_models])
        sorted_models = selected_list + unselected_list
        
        # Create checkboxes in columns for better layout
        num_cols = 3
        cols = st.columns(num_cols)
        
        for i, model_key in enumerate(sorted_models):
            col_idx = i % num_cols
            with cols[col_idx]:
                is_selected = model_key in selected_models
                checkbox_key = f"modal_model_{hash(model_key)}"
                
                if st.checkbox(
                    model_key, 
                    value=is_selected, 
                    key=checkbox_key
                ):
                    if model_key not in selected_models:
                        st.session_state.selected_models.add(model_key)
                else:
                    if model_key in selected_models:
                        st.session_state.selected_models.discard(model_key)
        
        st.markdown("---")

st.sidebar.header("Cost Calculation Settings")
tokens_per_month = st.sidebar.slider(
    "Tokens per month (millions)",
    min_value=0.1,
    max_value=100000.0,
    value=10.0,
    step=0.1,
    help="Estimate your monthly token usage in millions (up to 100B tokens)"
)

# Input/Output ratio slider
input_output_ratio = st.sidebar.slider(
    "Input/Output token ratio",
    min_value=0.1,
    max_value=10.0,
    value=1.0,
    step=0.1,
    help="Ratio of input tokens to output tokens (1.0 = equal split)"
)

# Max cost filter
max_cost_per_1m = st.sidebar.slider(
    "Max cost per 1M tokens ($)",
    min_value=1.0,
    max_value=100.0,
    value=50.0,
    step=1.0,
    help="Filter out models with input or output costs above this threshold"
)

# Calculate input and output tokens based on ratio
input_tokens = tokens_per_month / (1 + (1/input_output_ratio))
output_tokens = tokens_per_month - input_tokens

st.sidebar.write(f"Input tokens: {input_tokens:.2f}M")
st.sidebar.write(f"Output tokens: {output_tokens:.2f}M")

# Cost per month graphs
st.header("Monthly Cost by Model")

try:
    # Filter for only selected models
    if not selected_models:
        st.warning("No models selected. Please select models from the sidebar.")
    else:
        # Create filter condition for selected models
        selected_conditions = []
        for model_key in selected_models:
            provider, model = model_key.split(' - ', 1)
            selected_conditions.append(f"(provider = '{provider}' AND model = '{model}')")
        
        filter_condition = " OR ".join(selected_conditions)
        
        # Get top 50 most expensive models
        top_50_costs = conn.execute(f"""
            SELECT 
                provider,
                model,
                input_cost_per_1m,
                output_cost_per_1m,
                ({input_tokens} * input_cost_per_1m + {output_tokens} * output_cost_per_1m) as monthly_cost,
                CONCAT(provider, ' - ', model) as provider_model
            FROM my_data
            WHERE input_cost_per_1m > 0 AND output_cost_per_1m > 0
              AND input_cost_per_1m <= {max_cost_per_1m}
              AND output_cost_per_1m <= {max_cost_per_1m}
              AND ({filter_condition})
            ORDER BY monthly_cost DESC
            LIMIT 50
        """).fetchdf()
        
        # Get bottom 50 least expensive models
        bottom_50_costs = conn.execute(f"""
            SELECT 
                provider,
                model,
                input_cost_per_1m,
                output_cost_per_1m,
                ({input_tokens} * input_cost_per_1m + {output_tokens} * output_cost_per_1m) as monthly_cost,
                CONCAT(provider, ' - ', model) as provider_model
            FROM my_data
            WHERE input_cost_per_1m > 0 AND output_cost_per_1m > 0
              AND input_cost_per_1m <= {max_cost_per_1m}
              AND output_cost_per_1m <= {max_cost_per_1m}
              AND ({filter_condition})
            ORDER BY monthly_cost ASC
            LIMIT 50
        """).fetchdf()
        
        # Create side-by-side columns for the two graphs
        col1, col2 = st.columns(2)
        
        # Color by provider function
        def get_provider_colors(df):
            colors = px.colors.qualitative.Set3
            provider_colors = {}
            unique_providers = df['provider'].unique()
            for i, provider in enumerate(unique_providers):
                provider_colors[provider] = colors[i % len(colors)]
            return provider_colors
        
        # Top 50 graph
        with col1:
            if not top_50_costs.empty:
                # Sort by monthly cost descending, then by model name for consistent ordering
                top_50_sorted = top_50_costs.sort_values(['monthly_cost', 'provider_model'], ascending=[False, True]).reset_index(drop=True)
                
                # Use plotly express instead of go.Figure for proper ordering
                fig_top = px.bar(
                    top_50_sorted,
                    x='provider_model',
                    y='monthly_cost',
                    color='provider',
                    title='Most Expensive - Top 50',
                    labels={'monthly_cost': 'Monthly Cost ($)', 'provider_model': 'Model'},
                    text='monthly_cost'
                )
                
                fig_top.update_traces(
                    texttemplate='$%{text:.2f}',
                    textposition='outside',
                    hovertemplate='<b>%{x}</b><br>Monthly Cost: $%{y:.2f}<extra></extra>'
                )
                
                fig_top.update_layout(
                    xaxis_tickangle=-45,
                    height=600,
                    showlegend=False,
                    xaxis_title='Model',
                    yaxis_title='Monthly Cost ($)'
                )
                
                st.plotly_chart(fig_top, use_container_width=True)
        
        # Bottom 50 graph
        with col2:
            if not bottom_50_costs.empty:
                # Sort by monthly cost ascending, then by model name for consistent ordering
                bottom_50_sorted = bottom_50_costs.sort_values(['monthly_cost', 'provider_model'], ascending=[True, True]).reset_index(drop=True)
                
                # Use plotly express instead of go.Figure for proper ordering
                fig_bottom = px.bar(
                    bottom_50_sorted,
                    x='provider_model',
                    y='monthly_cost',
                    color='provider',
                    title='Least Expensive - Bottom 50',
                    labels={'monthly_cost': 'Monthly Cost ($)', 'provider_model': 'Model'},
                    text='monthly_cost'
                )
                
                fig_bottom.update_traces(
                    texttemplate='$%{text:.2f}',
                    textposition='outside',
                    hovertemplate='<b>%{x}</b><br>Monthly Cost: $%{y:.2f}<extra></extra>'
                )
                
                fig_bottom.update_layout(
                    xaxis_tickangle=-45,
                    height=600,
                    showlegend=False,
                    xaxis_title='Model',
                    yaxis_title='Monthly Cost ($)'
                )
                
                st.plotly_chart(fig_bottom, use_container_width=True)
        
except Exception as e:
    st.error(f"Error generating cost analysis: {e}")

# Close the connection when the app is done (optional, for explicit cleanup)
# conn.close()
