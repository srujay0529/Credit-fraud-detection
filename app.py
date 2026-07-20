"""
app.py
Streamlit demo: upload a CSV of transactions (same schema as
creditcard.csv, minus the Class column) and flag likely fraud.
Results can be downloaded as CSV, PDF, or Word (.docx).

Run from wherever this file lives:
    streamlit run app.py
"""

import io
import os

import joblib
import pandas as pd
import streamlit as st
from docx import Document
from docx.shared import Pt, RGBColor
from fpdf import FPDF

# Paths are built relative to THIS file's location, not the current working
# directory — this way it works whether app.py sits in an app/ subfolder or
# directly in the project root, and regardless of which folder you run
# `streamlit run` from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "fraud_model.pkl")
SCALERS_PATH = os.path.join(BASE_DIR, "models", "scalers.pkl")

# PDF/DOCX reports show a condensed summary table (not all 30 V1-V28 features,
# which don't fit readably on a page) capped at this many rows, sorted by
# fraud probability, so the report stays fast and readable even for large
# uploads. The CSV download always has the full, untruncated data.
REPORT_MAX_ROWS = 500
REPORT_COLUMNS = ["Time", "Amount", "Fraud_Prediction", "Fraud_Probability"]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_scalers():
    return joblib.load(SCALERS_PATH)


def preprocess(df, scalers):
    """
    Match the scaling done in data_loader.py at training time.
    Reuses the SAME fitted scalers from training (via .transform(), not
    .fit_transform()) — fitting a fresh scaler on the uploaded batch would
    silently break single-row predictions, since a StandardScaler fit on
    one value always maps it to 0.0, discarding the real Amount/Time signal.
    """
    df = df.copy()
    if "Amount" in df.columns:
        df["scaled_amount"] = scalers["amount_scaler"].transform(df[["Amount"]])
        df = df.drop("Amount", axis=1)
    if "Time" in df.columns:
        df["scaled_time"] = scalers["time_scaler"].transform(df[["Time"]])
        df = df.drop("Time", axis=1)
    if "Class" in df.columns:
        df = df.drop("Class", axis=1)
    return df


def _report_table(result_df):
    """Condensed, human-readable subset of columns for the PDF/DOCX reports,
    sorted by fraud probability (most suspicious first), capped at
    REPORT_MAX_ROWS so very large uploads stay fast to render."""
    cols = [c for c in REPORT_COLUMNS if c in result_df.columns]
    table = result_df[cols].sort_values("Fraud_Probability", ascending=False)
    truncated = len(table) > REPORT_MAX_ROWS
    return table.head(REPORT_MAX_ROWS), truncated


def generate_pdf_report(result_df, fraud_count, total_count):
    """Build a one-page-per-N-rows PDF summary of the fraud predictions."""
    table, truncated = _report_table(result_df)

    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Credit Card Fraud Detection Report", ln=True)

    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Transactions flagged as fraud: {fraud_count} / {total_count}", ln=True)
    if truncated:
        pdf.cell(
            0, 8,
            f"Showing top {REPORT_MAX_ROWS} rows by fraud probability "
            f"(full data available in the CSV download).",
            ln=True,
        )
    pdf.ln(4)

    col_widths = [30, 30, 40, 45]
    headers = ["Time", "Amount", "Prediction", "Fraud Probability"]

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_fill_color(230, 230, 230)
    for w, h in zip(col_widths, headers):
        pdf.cell(w, 8, h, border=1, fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 10)
    for _, row in table.iterrows():
        is_fraud = int(row["Fraud_Prediction"]) == 1
        if is_fraud:
            pdf.set_text_color(180, 0, 0)
        else:
            pdf.set_text_color(0, 0, 0)
        pdf.cell(col_widths[0], 7, str(row["Time"]), border=1)
        pdf.cell(col_widths[1], 7, f'{row["Amount"]:.2f}', border=1)
        pdf.cell(col_widths[2], 7, "FRAUD" if is_fraud else "Legit", border=1)
        pdf.cell(col_widths[3], 7, f'{row["Fraud_Probability"]:.4f}', border=1)
        pdf.ln()

    return bytes(pdf.output())


def generate_docx_report(result_df, fraud_count, total_count):
    """Build a Word document summary of the fraud predictions."""
    table_data, truncated = _report_table(result_df)

    doc = Document()
    doc.add_heading("Credit Card Fraud Detection Report", level=1)

    summary = doc.add_paragraph()
    summary.add_run(f"Transactions flagged as fraud: {fraud_count} / {total_count}").bold = True
    if truncated:
        doc.add_paragraph(
            f"Showing top {REPORT_MAX_ROWS} rows by fraud probability "
            f"(full data available in the CSV download)."
        )

    doc.add_paragraph()  # spacer

    table = doc.add_table(rows=1, cols=4)
    table.style = "Light Grid Accent 1"
    headers = ["Time", "Amount", "Prediction", "Fraud Probability"]
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = header
        cell.paragraphs[0].runs[0].bold = True

    for _, row in table_data.iterrows():
        is_fraud = int(row["Fraud_Prediction"]) == 1
        cells = table.add_row().cells
        cells[0].text = str(row["Time"])
        cells[1].text = f'{row["Amount"]:.2f}'
        cells[2].text = "FRAUD" if is_fraud else "Legit"
        cells[3].text = f'{row["Fraud_Probability"]:.4f}'
        if is_fraud:
            for cell in cells:
                run = cell.paragraphs[0].runs[0] if cell.paragraphs[0].runs else cell.paragraphs[0].add_run(cell.text)
                run.font.color.rgb = RGBColor(0xB4, 0x00, 0x00)

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def main():
    st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳")
    st.title("Credit Card Fraud Detector")
    st.write(
        "Upload a CSV of transactions (same columns as the training data: "
        "Time, V1-V28, Amount) to flag likely fraudulent transactions."
    )

    model = load_model()
    scalers = load_scalers()

    uploaded_file = st.file_uploader("Upload transaction CSV", type=["csv"])

    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        processed_df = preprocess(raw_df, scalers)

        # align column order with what the model was trained on
        processed_df = processed_df[model.feature_names_in_]

        preds = model.predict(processed_df)
        probs = model.predict_proba(processed_df)[:, 1]

        result_df = raw_df.copy()
        result_df["Fraud_Prediction"] = preds
        result_df["Fraud_Probability"] = probs.round(4)

        st.subheader("Results")
        st.dataframe(result_df)

        fraud_count = int(preds.sum())
        st.metric("Transactions flagged as fraud", f"{fraud_count} / {len(preds)}")

        st.caption(
            "CSV download includes all columns (Time, V1-V28, Amount, predictions). "
            "PDF/Word downloads include a condensed summary table "
            f"(Time, Amount, Prediction, Fraud Probability) capped at {REPORT_MAX_ROWS} rows, "
            "sorted by fraud probability."
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.download_button(
                "⬇️ Download as CSV",
                result_df.to_csv(index=False).encode("utf-8"),
                "fraud_predictions.csv",
                "text/csv",
                use_container_width=True,
            )

        with col2:
            pdf_bytes = generate_pdf_report(result_df, fraud_count, len(preds))
            st.download_button(
                "⬇️ Download as PDF",
                pdf_bytes,
                "fraud_predictions.pdf",
                "application/pdf",
                use_container_width=True,
            )

        with col3:
            docx_bytes = generate_docx_report(result_df, fraud_count, len(preds))
            st.download_button(
                "⬇️ Download as Word",
                docx_bytes,
                "fraud_predictions.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
