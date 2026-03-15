import streamlit as st
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("AI Resume Analyzer")

uploaded_file = st.file_uploader("Upload your resume (PDF)", type="pdf")
job_description = st.text_area("Paste Job Description")


def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text


if uploaded_file is not None and job_description.strip() != "":

    resume_text = extract_text_from_pdf(uploaded_file)

    if resume_text.strip() == "":
        st.error("Could not extract text from PDF.")

    else:
        documents = [resume_text, job_description]

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(documents)

        similarity_score = cosine_similarity(
            tfidf_matrix[0:1], tfidf_matrix[1:2]
        )[0][0]

        score = round(similarity_score * 100, 2)

        st.subheader("ATS Match Score")
        st.write(f"{score}%")

        if score > 70:
            st.success("Good match for the job description")

        elif score > 40:
            st.warning("Moderate match. Improve your resume.")

        else:
            st.error("Low match. Add more relevant skills.")