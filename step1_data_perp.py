import os
import re
import pandas as pd

# =========================
# 1) الإعدادات الأساسية
# =========================

DATA_PATH = "data/projects_dataset_3000_structured_best.csv"
PROCESSED_PATH = "data/processed_projects.pkl"

TEXT_COLS = [
    "title",
    "problem",
    "solution",
    "functions",
    "objectives",
    "tags",
    "technologies_used",
]

REQUIRED_PROJECT_COLUMNS = ["project_id", "domain"] + TEXT_COLS


# =========================
# 2) الأدوات المساعدة
# =========================

def safe_text(value):
    """
    يحول القيمة إلى نص نظيف:
    - لو None أو NaN -> ""
    - يزيل المسافات الزائدة
    """
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() == "nan":
        return ""
    return text


def normalize_whitespace(text):
    """
    يوحد المسافات داخل النص
    """
    return re.sub(r"\s+", " ", safe_text(text)).strip()


def validate_required_columns(df, required_columns):
    """
    يتأكد أن كل الأعمدة المطلوبة موجودة
    """
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def build_project_text_from_row(row):
    """
    يبني النص الموحد النهائي لكل مشروع
    """
    parts = [
        f"Title: {normalize_whitespace(row.get('title', ''))}",
        f"Problem: {normalize_whitespace(row.get('problem', ''))}",
        f"Solution: {normalize_whitespace(row.get('solution', ''))}",
        f"Functions: {normalize_whitespace(row.get('functions', ''))}",
        f"Objectives: {normalize_whitespace(row.get('objectives', ''))}",
        f"Tags: {normalize_whitespace(row.get('tags', ''))}",
        f"Technologies: {normalize_whitespace(row.get('technologies_used', ''))}",
    ]
    return " | ".join(parts)


# =========================
# 3) الدالة الرئيسية
# =========================

def main():
    # التأكد من وجود الملف
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    # قراءة الداتا
    df = pd.read_csv(DATA_PATH)

    # التأكد من الأعمدة المطلوبة
    validate_required_columns(df, REQUIRED_PROJECT_COLUMNS)

    # تنظيف الأعمدة الأساسية
    for col in ["project_id", "domain"] + TEXT_COLS:
        df[col] = df[col].apply(safe_text)

    # حذف الصفوف التي لا تحتوي على project_id أو domain
    df = df[(df["project_id"] != "") & (df["domain"] != "")].copy()

    # حذف التكرار حسب project_id
    df = df.drop_duplicates(subset=["project_id"], keep="first").reset_index(drop=True)

    # بناء النص الموحد
    df["project_text"] = df.apply(build_project_text_from_row, axis=1)

    # إنشاء المجلد إذا لم يكن موجودًا
    os.makedirs("data", exist_ok=True)

    # حفظ النسخة الجاهزة
    df.to_pickle(PROCESSED_PATH)

    # طباعة معلومات سريعة
    print("Data preparation complete.")
    print(f"Saved: {PROCESSED_PATH}")
    print(f"Projects: {len(df)}")
    print(f"Domains: {df['domain'].value_counts().to_dict()}")

    # اختياري: عرض مثال من النص النهائي
    if len(df) > 0:
        print("\nSample project_text:")
        print(df["project_text"].iloc[0][:500])


if __name__ == "__main__":
    main()