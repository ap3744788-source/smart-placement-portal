from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import io
import re

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = SentenceTransformer('all-MiniLM-L6-v2')

@app.post("/shortlist")
async def process_resume(
    resume: UploadFile = File(...),
    job_description: str = Form(...),
    required_skills: str = Form(...),
    min_cgpa: float = Form(...),
    student_cgpa: float = Form(...)
):
    if student_cgpa < min_cgpa:
        return {"eligible": False, "final_score": 0, "reason": "CGPA cut-off not met"}

    # Extract text from PDF
    try:
        pdf_bytes = await resume.read()
        reader = PdfReader(io.BytesIO(pdf_bytes))
        resume_text = " ".join([page.extract_text() or "" for page in reader.pages])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read PDF: {str(e)}")
    
    if not resume_text.strip():
        raise HTTPException(status_code=400, detail="Resume text could not be extracted")

    # Semantic Vector Similarity
    embeddings = model.encode([resume_text, job_description])
    similarity_score = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    semantic_score = float(similarity_score) * 100

    # Skill Matching
    skills_list = [s.strip().lower() for s in required_skills.split(",") if s.strip()]
    
    if not skills_list:
        matched_skills = []
        skill_score = 100
    else:
        matched_skills = [s for s in skills_list if re.search(r'\b' + re.escape(s) + r'\b', resume_text.lower())]
        skill_score = (len(matched_skills) / len(skills_list)) * 100

    final_score = round((semantic_score * 0.5) + (skill_score * 0.5), 2)

    return {
        "eligible": True,
        "final_score": final_score,
        "matched_skills": matched_skills,
        "missing_skills": list(set(skills_list) - set(matched_skills))
    }