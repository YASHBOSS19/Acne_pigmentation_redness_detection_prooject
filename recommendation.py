import pandas as pd
import os

# ---------------- LOAD EXCEL ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 🔥 Make sure this filename matches EXACTLY your Excel file
EXCEL_PATH = os.path.join(BASE_DIR, "Medicated_Redness_Pigmentation_Product_list.xlsx")

try:
    df = pd.read_excel(EXCEL_PATH)
except Exception as e:
    print("Error loading Excel file:", e)
    df = pd.DataFrame()

# Clean column names (remove hidden spaces)
df.columns = df.columns.map(lambda col: str(col).strip())


# ---------------- SEVERITY LOGIC ----------------
def get_severity(percent):

    if percent <= 20:
        return "No Significant Issue"
    elif percent <= 40:
        return "Mild"
    elif percent <= 70:
        return "Moderate"
    else:
        return "Severe"


# ---------------- RECOMMENDATION FUNCTION ----------------
def recommend_product(issue, percent):

    severity = get_severity(percent)

    if df.empty:
        return None, severity

    if issue.lower() == "normal" or severity == "No Significant Issue":
        return None, severity

    # -------- Detect Required Columns Dynamically --------
    primary_col = None
    severity_col = None
    url_col = None

    for col in df.columns:
        col_lower = col.lower()

        if "primary" in col_lower or "concern" in col_lower:
            primary_col = col

        if "severity" in col_lower:
            severity_col = col

        if "url" in col_lower:
            url_col = col

    if primary_col is None:
        return None, severity

    # -------- Filter by Issue --------
    filtered = df[
        df[primary_col].astype(str).str.contains(issue, case=False, na=False)
    ]

    if filtered.empty:
        return None, severity

    # -------- Filter by Severity (if column exists) --------
    if severity_col is not None:
        filtered = filtered[
            filtered[severity_col].astype(str).str.contains(severity, case=False, na=False)
        ]

        if filtered.empty:
            return None, severity

    product = filtered.iloc[0]

    return {
        "Product Name": product.get("Product Name", "N/A"),
        "Company": product.get("Company", "N/A"),
        "Medication Type": product.get("Medication Type", "N/A"),
        "URL": product.get(url_col, "#") if url_col else "#"
    }, severity
