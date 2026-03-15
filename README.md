# AI Resume Analyzer (NLP)

## Project Overview

The AI Resume Analyzer is a web application that evaluates how well a resume matches a given job description.
It uses Natural Language Processing (NLP) techniques to compare resume content with job requirements and calculate an ATS-style match score.

The application allows users to upload a resume in PDF format and paste a job description. The system then analyzes the similarity between the two texts and provides a match percentage.

---

## Features

* Upload resume in PDF format
* Enter job description
* Extract text from resume
* Analyze similarity using NLP
* Generate ATS match score
* Provide feedback on resume-job fit

---

## Technologies Used

* Python
* Streamlit
* Scikit-learn
* PDFPlumber
* Natural Language Processing (NLP)

---

## NLP Techniques Used

The system uses the following NLP techniques:

TF-IDF Vectorization
Converts text into numerical vectors representing word importance.

Cosine Similarity
Measures similarity between the resume and job description vectors.

---

## Project Structure

resume-analyzer

app.py → Streamlit application
requirements.txt → Required libraries
README.md → Project documentation

---

## How to Run the Project

### 1. Clone the repository

git clone https://github.com/VishishtaPanuganti/resume-analyzer.git

### 2. Navigate to project folder

cd resume-analyzer

### 3. Install dependencies

pip install -r requirements.txt

### 4. Run the Streamlit application

streamlit run app.py

---

## How the Application Works

1. User uploads a resume (PDF)
2. User enters a job description
3. The application extracts text from the resume
4. TF-IDF vectorization converts both texts into numerical vectors
5. Cosine similarity calculates how similar the texts are
6. The application displays an ATS match score

---

## Example Output

ATS Match Score: 78%

Feedback:

* Good match for the job description
* Resume contains relevant skills and keywords

---

## Future Improvements

Possible improvements include:

* Skill extraction from resume
* Highlight missing skills
* Job recommendation system
* Resume improvement suggestions
* Multiple job description comparison

---

## Author

This project demonstrates skills in:

* Natural Language Processing
* Text similarity analysis
* Streamlit application development
* Python-based machine learning workflows
