# استيراد FastAPI لإنشاء الـ API
from fastapi import FastAPI

# استيراد HTTPException للتعامل مع الأخطاء وإرجاع رسائل مناسبة
from fastapi import HTTPException

# استيراد BaseModel من Pydantic لتعريف شكل البيانات (Schema)
from pydantic import BaseModel

# استيراد محرك البحث الخاص بتحليل التشابه بين المشاريع
from step5_search_engine import ProjectSimilarityEngine


# إنشاء كائن من FastAPI (هذا هو التطبيق)
app = FastAPI()

# إنشاء كائن من محرك البحث
engine = ProjectSimilarityEngine()


# =========================
# Endpoint (الرابط الرئيسي)
# =========================
@app.get("/")  # لما المستخدم يفتح الرابط الرئيسي
def read_root():
    # يرجع رسالة ترحيب
    return {"message": "Welcome to the Similarity Search API!"}


# =========================
# تعريف شكل البيانات القادمة من المستخدم
# =========================
class ProposalInput(BaseModel):
    # عنوان المشروع
    title: str = "Smart Clinic System"

    # المشكلة اللي يحلها المشروع
    problem: str = "Manual clinic queue handling causes delays and poor patient flow."

    # الحل المقترح
    solution: str = "A web application that manages appointments, doctor queues, and notifications."

    # الوظائف الموجودة في النظام
    functions: str = "booking, queue management, notifications, patient registration"

    # أهداف المشروع
    objectives: str = "reduce waiting time, improve clinic workflow, organize appointments"

    # كلمات مفتاحية
    tags: str = "health, web, clinic, queue"

    # التقنيات المستخدمة
    technologies_used: str = "python, django, postgresql"

    # القسم (مثلاً برمجة)
    department: str = "Programming"


# =========================
# Endpoint لإرجاع نتيجة التشابه
# =========================
@app.post("/result")  # هذا endpoint يستقبل POST
def get_result(data: ProposalInput):  # يستقبل البيانات حسب الكلاس اللي فوق
    try:
        # استدعاء محرك البحث وتحليل التشابه
        results = engine.search(
            title=data.title,  # تمرير العنوان
            problem=data.problem,  # المشكلة
            solution=data.solution,  # الحل
            functions=data.functions,  # الوظائف
            objectives=data.objectives,  # الأهداف
            tags=data.tags,  # الكلمات المفتاحية
            technologies_used=data.technologies_used,  # التقنيات
            department=data.department,  # القسم
            top_k_final=3,  # عدد أفضل نتائج نبيها (Top 3)
        )

    # لو في خطأ من نوع ValueError (مثلاً بيانات غلط)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # لو في أي خطأ ثاني
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Step5 error: {exc}") from exc


    # =========================
    # إرجاع النتيجة
    # =========================
    return {
        # البيانات اللي دخلها المستخدم
        "query": {
            "title": data.title,
            "problem": data.problem,
            "solution": data.solution,
            "functions": data.functions,
            "objectives": data.objectives,
            "tags": data.tags,
            "technologies_used": data.technologies_used,
            "department": data.department,
        },

        # النتائج بعد التحليل
        "results": [
            {
                "project_id": r.project_id,  # رقم المشروع
                "title": r.title,  # عنوان المشروع
                "domain": r.domain,  # المجال
                "semantic_score": r.semantic_score,  # نسبة التشابه الدلالي
                "final_score": r.final_score,  # النتيجة النهائية
                "verdict": r.verdict,  # الحكم (مثلاً مشابه أو لا)
                "explanation": r.explanation,  # شرح النتيجة
            }
            for r in results  # لف على كل نتيجة
        ],
    }