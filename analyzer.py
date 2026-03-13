import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def get_dataset_context(df, max_rows: int = 10) -> str:
    """Create a compact dataset summary for the LLM."""
    shape_info = f"Rows: {df.shape[0]}, Columns: {df.shape[1]}"
    columns_info = "\n".join([f"- {col}: {str(dtype)}" for col, dtype in df.dtypes.items()])

    missing_info = df.isnull().sum()
    missing_text = "\n".join([f"- {col}: {count}" for col, count in missing_info.items()])

    numeric_summary = ""
    numeric_df = df.select_dtypes(include=["number"])
    if not numeric_df.empty:
        numeric_summary = numeric_df.describe().to_string()

    sample_rows = df.head(max_rows).to_csv(index=False)

    context = f"""
Dataset Overview
{shape_info}

Columns and Data Types
{columns_info}

Missing Values
{missing_text}

Numeric Summary
{numeric_summary}

Sample Rows
{sample_rows}
"""
    return context.strip()


def ask_dataset_insights(df) -> str:
    """Generate high-level insights about the dataset."""
    context = get_dataset_context(df)

    prompt = f"""
You are an AI data analyst.

Analyze the dataset summary below and provide:
1. A short overview of the dataset
2. Important patterns or trends
3. Data quality concerns
4. Two or three actionable insights

Keep the answer clear, structured, and practical.

Dataset Context:
{context}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": "You are a precise data analyst. Be factual and concise."
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content.strip()


def ask_dataset_question(df, user_question: str) -> str:
    """Answer user questions about the uploaded dataset."""
    context = get_dataset_context(df)

    prompt = f"""
You are an AI data analyst.

Answer the user's question based only on the dataset context below.
If the answer cannot be determined confidently from the provided context, say that clearly.

Dataset Context:
{context}

User Question:
{user_question}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": "You are a careful data analyst. Do not invent facts."
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content.strip()