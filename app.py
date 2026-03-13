import io
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from analyzer import ask_dataset_insights, ask_dataset_question

st.set_page_config(page_title="AI Data Analyst Agent", layout="wide")
st.title("AI Data Analyst Agent")
st.write("Upload a CSV file to analyze data, generate charts, and get AI-powered insights.")


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning for display and analysis."""
    df = df.copy()
    return df


def get_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    missing = df.isnull().sum().reset_index()
    missing.columns = ["Column", "Missing Values"]
    return missing.sort_values(by="Missing Values", ascending=False)


def get_numeric_columns(df: pd.DataFrame):
    return df.select_dtypes(include=["number"]).columns.tolist()


def get_categorical_columns(df: pd.DataFrame):
    return df.select_dtypes(include=["object", "category"]).columns.tolist()


uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        df = clean_dataframe(df)

        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Missing Values", int(df.isnull().sum().sum()))

        st.subheader("Column Information")
        info_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": [str(dtype) for dtype in df.dtypes],
            "Non-Null Count": df.notnull().sum().values,
        })
        st.dataframe(info_df, use_container_width=True)

        st.subheader("Missing Values Summary")
        missing_df = get_missing_values(df)
        st.dataframe(missing_df, use_container_width=True)

        numeric_cols = get_numeric_columns(df)
        categorical_cols = get_categorical_columns(df)

        if numeric_cols:
            st.subheader("Descriptive Statistics")
            st.dataframe(df[numeric_cols].describe(), use_container_width=True)

        st.subheader("Charts")

        if numeric_cols:
            selected_numeric = st.selectbox(
                "Select a numeric column for histogram",
                options=numeric_cols,
                key="hist_col"
            )

            fig1, ax1 = plt.subplots(figsize=(8, 4))
            ax1.hist(df[selected_numeric].dropna(), bins=20)
            ax1.set_title(f"Distribution of {selected_numeric}")
            ax1.set_xlabel(selected_numeric)
            ax1.set_ylabel("Frequency")
            st.pyplot(fig1)

        if categorical_cols:
            selected_categorical = st.selectbox(
                "Select a categorical column for bar chart",
                options=categorical_cols,
                key="cat_col"
            )

            top_counts = df[selected_categorical].astype(str).value_counts().head(10)

            fig2, ax2 = plt.subplots(figsize=(8, 4))
            ax2.bar(top_counts.index, top_counts.values)
            ax2.set_title(f"Top Categories in {selected_categorical}")
            ax2.set_xlabel(selected_categorical)
            ax2.set_ylabel("Count")
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig2)

        if len(numeric_cols) >= 2:
            st.subheader("Scatter Plot")
            x_axis = st.selectbox("Select X-axis", options=numeric_cols, key="x_axis")
            y_axis = st.selectbox("Select Y-axis", options=numeric_cols, key="y_axis")

            fig3, ax3 = plt.subplots(figsize=(8, 4))
            ax3.scatter(df[x_axis], df[y_axis])
            ax3.set_title(f"{x_axis} vs {y_axis}")
            ax3.set_xlabel(x_axis)
            ax3.set_ylabel(y_axis)
            st.pyplot(fig3)

        st.subheader("AI-Generated Dataset Insights")
        if st.button("Generate Insights"):
            with st.spinner("Analyzing dataset with Groq..."):
                insights = ask_dataset_insights(df)
            st.write(insights)

        st.subheader("Ask Questions About Your Data")
        user_question = st.text_input("Example: What trends stand out in this dataset?")

        if st.button("Ask AI"):
            if not user_question.strip():
                st.warning("Please enter a question.")
            else:
                with st.spinner("Generating answer..."):
                    answer = ask_dataset_question(df, user_question)
                st.write(answer)

    except Exception as e:
        st.error(f"Error reading file: {e}")

else:
    st.info("Upload a CSV file to get started.")