import os
import json

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pypdf import PdfReader

# ---------- Setup ----------
load_dotenv()  # reads GEMINI_API_KEY from the .env file

MODEL_NAME = "gemini-3.8-flash"


def get_api_key():
    """Get the key from .env / environment, or from Streamlit secrets (for cloud hosting)."""
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None


def extract_text_from_pdf(uploaded_file):
    """Read all pages of the PDF and return the text."""
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    return text.strip()


def analyze_resume(resume_text, job_description, api_key):
    """Send resume + job description to Gemini and get a JSON result back."""
    client = genai.Client(api_key=api_key)

    prompt = f"""
You are an expert ATS (Applicant Tracking System) and career coach.
Compare the RESUME with the JOB DESCRIPTION and respond ONLY with JSON in exactly this format:

{{
  "match_score": <integer from 0 to 100>,
  "matching_skills": ["skill1", "skill2"],
  "missing_skills": ["skill or keyword 1", "skill or keyword 2"],
  "suggestions": ["suggestion 1", "suggestion 2", "suggestion 3", "suggestion 4", "suggestion 5"]
}}

Rules:
- "matching_skills": skills/keywords present in BOTH the resume and the job description.
- "missing_skills": important skills/keywords in the job description that are NOT in the resume.
- "suggestions": exactly 5 specific, actionable tips to improve this resume for this job.

RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )
    return json.loads(response.text)


# ---------- UI ----------
st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="centered")

st.title("📄 AI Resume Analyzer & ATS Score Checker")
st.write(
    "Upload your resume and paste the job description. "
    "The AI will tell you how well they match and what to improve."
)

api_key = get_api_key()
if not api_key:
    st.error("Gemini API key not found. Add GEMINI_API_KEY to your .env file.")
    st.stop()

uploaded_resume = st.file_uploader("Upload your resume (PDF)", type=["pdf"])
job_description = st.text_area("Paste the job description here", height=200)

if st.button("Analyze Resume", type="primary"):
    if uploaded_resume is None or not job_description.strip():
        st.warning("Please upload a resume AND paste a job description.")
    else:
        with st.spinner("Analyzing your resume..."):
            try:
                resume_text = extract_text_from_pdf(uploaded_resume)
                if not resume_text:
                    st.error("Could not read text from this PDF (it may be a scanned image).")
                    st.stop()

                result = analyze_resume(resume_text, job_description, api_key)

                # ----- Output -----
                st.divider()
                score = int(result["match_score"])
                st.subheader("Match Score")
                st.metric(label="ATS Match", value=f"{score} / 100")
                st.progress(min(max(score, 0), 100) / 100)

                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("✅ Matching Skills")
                    for skill in result["matching_skills"]:
                        st.write(f"- {skill}")
                with col2:
                    st.subheader("❌ Missing Skills")
                    for skill in result["missing_skills"]:
                        st.write(f"- {skill}")

                st.subheader("💡 5 Suggestions to Improve")
                for i, tip in enumerate(result["suggestions"], start=1):
                    st.write(f"**{i}.** {tip}")

            except json.JSONDecodeError:
                st.error("The AI returned an unexpected format. Please click Analyze again.")
            except Exception as e:
                st.error(f"Something went wrong: {e}")
