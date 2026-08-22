````markdown
# 📄 AI Resume Analyzer

An AI-powered resume analysis and job-matching application that evaluates how well a resume aligns with a given job description using **NLP, semantic similarity, skill extraction, weighted skill matching, and resume section analysis**.

The application helps users identify their strengths, missing skills, and areas where their resume can be improved for a specific job.

---

## 🚀 Project Overview

The **AI Resume Analyzer** is a Streamlit-based web application designed to provide an ATS-style analysis of a resume against a job description.

Users can upload their resume as a PDF and paste a job description. The system extracts the resume content, identifies relevant skills, compares them with the skills required by the job, analyzes semantic similarity, and generates an overall resume-job match score.

Instead of relying only on keyword matching, the system combines multiple signals to provide a more meaningful evaluation.

---

## ✨ Key Features

### 📄 Resume Processing
- Upload resumes in PDF format
- Extract text automatically from resumes
- Detect important resume sections
- Analyze Skills, Education, Experience, Projects, Achievements, and Certifications

### 🧑‍💻 Intelligent Skill Extraction
- Extract technical skills from resumes and job descriptions
- Categorize skills into different domains
- Supports programming, AI/ML, databases, web development, cloud, software engineering, and computer science fundamentals
- Uses a structured `skills.json` skill database
- Handles short/ambiguous skill names with boundary-aware matching

### 🎯 Job Requirement Analysis
Classifies job skills into:

- 🔴 **Required**
- 🟠 **Preferred**
- 🟢 **Nice-to-have**

Different priorities receive different weights so that optional technologies do not have the same impact as critical requirements.

### 🔍 Resume–Job Matching

The analyzer combines multiple signals:

| Component | Weight |
|-----------|--------|
| Weighted Skill Match | **45%** |
| Semantic Similarity | **30%** |
| Section Relevance | **15%** |
| TF-IDF Similarity | **10%** |

### 🧠 NLP & Semantic Analysis
- TF-IDF vectorization
- Cosine similarity
- Sentence embeddings
- Semantic similarity between resume and job description
- Section-level semantic relevance

### 📊 Skill Gap Analysis
The system identifies:

- ✅ Matched skills
- ❌ Missing skills
- 📂 Skill category coverage
- 💪 Resume strengths
- ⚠️ Areas requiring improvement

### 💡 Personalized Recommendations
Generates recommendations based on:

- Missing required skills
- Missing preferred skills
- Low semantic alignment
- Weak section relevance
- Keyword alignment

The system also avoids recommending that users claim skills they do not genuinely possess.

---

## 🏗️ How It Works

```text
                 Resume PDF
                     │
                     ▼
              Text Extraction
                     │
                     ▼
             Resume Section Detection
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
    Skill Extraction       Section Analysis
          │                     │
          ▼                     ▼
   Skill Categorization    Semantic Analysis
          │
          ▼
       Job Description
          │
          ▼
    Job Skill Extraction
          │
          ▼
 Requirement Classification
          │
     ┌────┼─────────┐
     ▼    ▼         ▼
 Required Preferred Nice-to-have
     │    │         │
     └────┼─────────┘
          ▼
      Skill Matching
          │
     ┌────┼──────────┐
     ▼    ▼          ▼
  Skills Semantic   TF-IDF
          │
          ▼
      Final Score
          │
     ┌────┼──────────────┐
     ▼    ▼              ▼
 Strengths Missing   Recommendations
````

---

## 🧠 NLP Techniques

### 1. TF-IDF

**Term Frequency–Inverse Document Frequency (TF-IDF)** converts resume and job-description text into numerical representations based on the importance of words and phrases.

It is used to measure lexical similarity between the resume and job description.

---

### 2. Cosine Similarity

Cosine similarity measures the similarity between two vector representations.

It is used for:

* TF-IDF similarity
* Semantic embedding comparison

---

### 3. Sentence Embeddings

The application uses sentence embeddings to capture the **semantic meaning** of resume and job-description text.

This allows the system to identify meaningful relationships even when the exact same keywords are not present.

---

### 4. Weighted Skill Matching

Skills are assigned different priorities:

```text
Required      → 1.00
Preferred     → 0.60
Nice-to-have  → 0.30
```

This makes the final skill score more realistic.

Missing a required skill has a greater impact than missing an optional skill.

---

## 📊 Analysis Dashboard

The application provides:

### Overall Resume–Job Match

Displays the final weighted match score along with its major components.

### Requirement Priority Analysis

Shows the match percentage for:

* Required skills
* Preferred skills
* Nice-to-have skills

### Skills Found in Resume

Displays detected skills grouped by category.

### Skills Required by Job

Displays job-specific skills and their priority.

### Matched Skills

Shows skills that appear in both the resume and job description.

### Missing Skills

Shows skills required by the job that were not detected in the resume.

### Skill Category Analysis

Provides category-level coverage such as:

* Programming Languages
* Data Structures and Algorithms
* Computer Science Fundamentals
* Databases
* Web Development
* AI, Machine Learning and Data Science
* Generative AI and NLP
* Cloud and DevOps
* Data Engineering
* Software Engineering
* Tools and Platforms

### Section-wise Semantic Analysis

Analyzes the relevance of individual resume sections to the job description.

---

## 🛠️ Tech Stack

### Programming

* Python

### Machine Learning & NLP

* Scikit-learn
* Sentence Transformers
* PyTorch
* NLP
* TF-IDF
* Cosine Similarity
* Semantic Embeddings

### Data Processing

* Python
* Regular Expressions
* JSON

### PDF Processing

* PDFPlumber

### Application

* Streamlit

### Development Tools

* Git
* GitHub
* VS Code

---

## 📁 Project Structure

```text
AI-Resume-Analyzer/
│
├── app.py
├── skills.json
├── requirements.txt
├── README.md
└── .gitignore
```

### `app.py`

Main Streamlit application containing:

* PDF processing
* Skill extraction
* Job analysis
* NLP similarity
* Semantic analysis
* Scoring
* Recommendations
* Dashboard UI

### `skills.json`

Structured skill database containing categorized technical skills and their aliases.

### `requirements.txt`

Contains the Python dependencies required to run the application.

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/VishishtaPanuganti/resume-analyzer.git
```

### 2. Navigate to the Project

```bash
cd resume-analyzer
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

---

## 📝 How to Use

### Step 1

Upload your resume in PDF format.

### Step 2

Paste the complete job description into the text area.

### Step 3

Click/run the analysis.

### Step 4

Review:

* Overall match score
* Skill match
* Semantic similarity
* TF-IDF similarity
* Section relevance
* Matched skills
* Missing skills
* Skill categories
* Resume strengths
* Areas to improve
* Personalized recommendations

---

## 📌 Example Analysis

Example:

```text
Overall Resume–Job Match
72.40%

Weighted Skills
81.25%

Semantic Similarity
68.42%

TF-IDF Similarity
54.17%

Section Relevance
71.36%
```

### Matched Skills

```text
Python
Machine Learning
Scikit-learn
Pandas
NumPy
SQL
```

### Missing Skills

```text
TensorFlow
AWS
Docker
```

### Recommendation

```text
Strengthen cloud-related experience if applicable
and highlight relevant technologies in project descriptions.
```

---

## 🎯 Why This Project?

Traditional keyword-based resume screening can be too simplistic because resumes and job descriptions may describe similar concepts using different terminology.

This project combines:

```text
Keyword Similarity
        +
Skill Matching
        +
Skill Priority
        +
Semantic Similarity
        +
Section Analysis
        =
More Comprehensive Resume Analysis
```

The goal is to provide users with actionable information instead of only producing a single ATS score.

---

## 🔮 Future Improvements

Potential future enhancements include:

* Resume improvement suggestions
* Multiple job description comparison
* Job recommendation system
* Resume keyword highlighting
* Resume scoring history
* Interactive skill-gap visualization
* LLM-powered resume feedback
* Resume bullet-point optimization
* Job-specific resume recommendations
* Deployment with a public web interface

---

## 👨‍💻 Author

**Vishishta Panuganti**

B.Tech — Data Science & Artificial Intelligence
Indian Institute of Technology Bhilai

### Areas Demonstrated

* Python
* Machine Learning
* Natural Language Processing
* Data Science
* Semantic Search
* Text Similarity
* Streamlit
* Software Development
* AI/ML Application Development

---

## ⭐ Project Highlights

This project demonstrates practical experience in:

**NLP → Information Retrieval → Semantic Similarity → Machine Learning → Skill Extraction → Software Development → Streamlit Deployment**

If you find this project useful, consider giving the repository a ⭐.

```


