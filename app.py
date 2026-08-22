import json
import re
from pathlib import Path

import streamlit as st
import pdfplumber

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from sentence_transformers import SentenceTransformer


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main {
        padding-top: 1rem;
    }

    .hero {
        padding: 1.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(128,128,128,0.25);
    }

    .hero h1 {
        margin-bottom: 0.3rem;
    }

    .hero p {
        margin-bottom: 0;
        opacity: 0.8;
    }

    .score-card {
        padding: 1.2rem;
        border-radius: 14px;
        border: 1px solid rgba(128,128,128,0.25);
        text-align: center;
        min-height: 125px;
    }

    .score-number {
        font-size: 2rem;
        font-weight: 700;
    }

    .score-label {
        font-size: 0.9rem;
        opacity: 0.75;
    }

    .strength {
        padding: 0.7rem 1rem;
        border-radius: 10px;
        margin: 0.4rem 0;
        border: 1px solid rgba(128,128,128,0.2);
    }

    .weakness {
        padding: 0.7rem 1rem;
        border-radius: 10px;
        margin: 0.4rem 0;
        border: 1px solid rgba(128,128,128,0.2);
    }

    .recommendation {
        padding: 0.8rem 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border: 1px solid rgba(128,128,128,0.2);
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1>📄 AI Resume Analyzer</h1>
        <p>
        Analyze your resume against a job description using
        skill matching, NLP, semantic similarity, ATS scoring,
        section analysis, and actionable recommendations.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD SEMANTIC MODEL
# ============================================================

@st.cache_resource
def load_semantic_model():

    try:

        return SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    except Exception as error:

        st.error(
            f"Could not load semantic model: {error}"
        )

        return None


semantic_model = load_semantic_model()


# ============================================================
# SKILL CONFIGURATION
# ============================================================

STRICT_ABBREVIATIONS = {
    "c",
    "r",
    "go",
    "os",
    "cn",
    "ds",
    "dsa",
    "dbms",
    "oop",
    "ml",
    "dl",
    "ai",
    "nlp",
    "cv",
    "rl",
    "dp",
    "sql",
    "aws",
    "gcp",
    "k8s",
    "etl",
    "elt",
    "tdd",
    "hld",
    "lld",
    "mst",
    "pca",
    "eda",
    "llm",
    "llms",
    "rag"
}


# ============================================================
# PRIMARY CATEGORIES
# ============================================================

PRIMARY_CATEGORY = {

    "C": "Programming Languages",
    "C++": "Programming Languages",
    "C#": "Programming Languages",
    "Java": "Programming Languages",
    "Python": "Programming Languages",
    "JavaScript": "Programming Languages",
    "TypeScript": "Programming Languages",
    "R": "Programming Languages",
    "Go": "Programming Languages",
    "MATLAB": "Programming Languages",

    "SQL": "Databases",
    "MySQL": "Databases",
    "PostgreSQL": "Databases",
    "MongoDB": "Databases",
    "NoSQL": "Databases",

    "Machine Learning":
        "AI, Machine Learning and Data Science",

    "Deep Learning":
        "AI, Machine Learning and Data Science",

    "Natural Language Processing":
        "AI, Machine Learning and Data Science",

    "Computer Vision":
        "AI, Machine Learning and Data Science",

    "Generative AI":
        "AI, Machine Learning and Data Science",

    "Large Language Models":
        "AI, Machine Learning and Data Science",

    "Transformers":
        "AI, Machine Learning and Data Science",

    "PyTorch":
        "AI, Machine Learning and Data Science",

    "TensorFlow":
        "AI, Machine Learning and Data Science",

    "Data Structures":
        "Data Structures and Algorithms",

    "Algorithms":
        "Data Structures and Algorithms",

    "Data Structures and Algorithms":
        "Data Structures and Algorithms",

    "Operating Systems":
        "Computer Science Fundamentals",

    "Computer Networks":
        "Computer Science Fundamentals",

    "Database Management Systems":
        "Computer Science Fundamentals",

    "Object-Oriented Programming":
        "Computer Science Fundamentals",

    "Git": "Cloud and DevOps",
    "GitHub": "Cloud and DevOps",
    "Docker": "Cloud and DevOps",
    "Kubernetes": "Cloud and DevOps",
    "AWS": "Cloud and DevOps",
    "Microsoft Azure": "Cloud and DevOps",
    "Google Cloud": "Cloud and DevOps",
    "CI/CD": "Cloud and DevOps",

    "React": "Web Development",
    "Node.js": "Web Development",
    "Express.js": "Web Development",
    "Flask": "Web Development",
    "FastAPI": "Web Development",
    "Django": "Web Development",
    "REST API": "Web Development",

    "Software Development":
        "Software Engineering",

    "Software Engineering":
        "Software Engineering",

    "Agile":
        "Software Engineering",

    "Scrum":
        "Software Engineering",

    "Debugging":
        "Software Engineering",

    "Code Review":
        "Software Engineering",

    "Microservices":
        "Software Engineering",

    "System Design":
        "Software Engineering",

    "Distributed Systems":
        "Software Engineering"
}


# ============================================================
# COMPOSITE SKILLS
# ============================================================

COMPOSITE_SKILLS = {

    "Data Structures and Algorithms": [
        "Data Structures",
        "Algorithms"
    ],

    "Object-Oriented Programming": [
        "OOP"
    ],

    "Operating Systems": [
        "OS"
    ],

    "Computer Networks": [
        "CN"
    ],

    "Database Management Systems": [
        "DBMS"
    ],

    "Machine Learning": [
        "ML"
    ],

    "Deep Learning": [
        "DL"
    ],

    "Natural Language Processing": [
        "NLP"
    ],

    "Computer Vision": [
        "CV"
    ],

    "Large Language Models": [
        "LLM",
        "LLMs"
    ],

    "Retrieval Augmented Generation": [
        "RAG"
    ]
}


# ============================================================
# LOAD SKILLS.JSON
# ============================================================

@st.cache_data
def load_skills():

    skills_path = (
        Path(__file__).resolve().parent
        / "skills.json"
    )

    if not skills_path.exists():

        st.error(
            f"skills.json was not found at:\n{skills_path}"
        )

        return {}

    try:

        with open(
            skills_path,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if not isinstance(data, dict):

            st.error(
                "skills.json must contain a JSON object."
            )

            return {}

        return data

    except Exception as error:

        st.error(
            f"Could not load skills.json: {error}"
        )

        return {}


skills_database = load_skills()


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    text = text.lower()

    text = text.replace(
        "–",
        "-"
    )

    text = text.replace(
        "—",
        "-"
    )

    text = text.replace(
        "_",
        " "
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def normalize_skill(skill):

    skill = skill.lower().strip()

    skill = skill.replace(
        "–",
        "-"
    )

    skill = skill.replace(
        "—",
        "-"
    )

    skill = re.sub(
        r"\s+",
        " ",
        skill
    )

    return skill


# ============================================================
# SKILL DETECTION
# ============================================================

def skill_exists(text, skill):

    text = normalize_text(text)
    skill = normalize_skill(skill)

    if skill in STRICT_ABBREVIATIONS:

        pattern = (
            rf"(?<![a-zA-Z0-9])"
            rf"{re.escape(skill)}"
            rf"(?![a-zA-Z0-9])"
        )

        return bool(
            re.search(
                pattern,
                text,
                flags=re.IGNORECASE
            )
        )

    escaped = re.escape(skill)

    escaped = escaped.replace(
        r"\ ",
        r"\s+"
    )

    pattern = (
        rf"(?<![a-zA-Z0-9])"
        rf"{escaped}"
        rf"(?![a-zA-Z0-9])"
    )

    return bool(
        re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )
    )


# ============================================================
# EXTRACT SKILLS
# ============================================================

def extract_skills(
    text,
    database
):

    detected = {}

    for category, skills in database.items():

        if not isinstance(
            skills,
            dict
        ):
            continue

        for canonical_skill, aliases in skills.items():

            candidates = [
                canonical_skill
            ]

            if isinstance(
                aliases,
                list
            ):

                candidates.extend(
                    aliases
                )

            found = False

            for candidate in candidates:

                if isinstance(
                    candidate,
                    str
                ) and skill_exists(
                    text,
                    candidate
                ):

                    found = True
                    break

            if found:

                final_category = (
                    PRIMARY_CATEGORY.get(
                        canonical_skill,
                        category
                    )
                )

                if canonical_skill not in detected:

                    detected[
                        canonical_skill
                    ] = {
                        "category":
                            final_category
                    }

    return detected


# ============================================================
# PDF EXTRACTION
# ============================================================

def extract_pdf_text(
    uploaded_file
):

    text = ""

    try:

        with pdfplumber.open(
            uploaded_file
        ) as pdf:

            for page in pdf.pages:

                page_text = (
                    page.extract_text()
                )

                if page_text:

                    text += (
                        page_text
                        + "\n"
                    )

    except Exception as error:

        st.error(
            f"Could not read PDF: {error}"
        )

        return ""

    return text


# ============================================================
# TF-IDF
# ============================================================

def tfidf_similarity(
    resume_text,
    job_description
):

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english"
        )

        matrix = vectorizer.fit_transform(
            [
                resume_text,
                job_description
            ]
        )

        score = cosine_similarity(
            matrix[0:1],
            matrix[1:2]
        )[0][0]

        return round(
            score * 100,
            2
        )

    except Exception:

        return 0.0


# ============================================================
# SEMANTIC SIMILARITY
# ============================================================

def semantic_similarity(
    resume_text,
    job_description
):

    if semantic_model is None:

        return 0.0

    try:

        embeddings = semantic_model.encode(
            [
                resume_text,
                job_description
            ]
        )

        score = cosine_similarity(
            [embeddings[0]],
            [embeddings[1]]
        )[0][0]

        return round(
            score * 100,
            2
        )

    except Exception:

        return 0.0


# ============================================================
# RESUME SECTION DETECTION
# ============================================================

SECTION_ALIASES = {

    "Skills": [
        "skills",
        "technical skills",
        "technical expertise",
        "technical proficiency",
        "skills and technologies",
        "skills & technologies"
    ],

    "Education": [
        "education",
        "academic background",
        "academic qualifications",
        "qualifications"
    ],

    "Experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "internship",
        "internships"
    ],

    "Projects": [
        "projects",
        "academic projects",
        "personal projects",
        "key projects",
        "project experience"
    ],

    "Certifications": [
        "certifications",
        "certificates",
        "licenses",
        "certification"
    ],

    "Achievements": [
        "achievements",
        "awards",
        "honors",
        "accomplishments"
    ]
}


def detect_section(
    line
):

    line = line.strip()

    line = re.sub(
        r"^[•●▪◦\-\d\.\)]+\s*",
        "",
        line
    )

    line = line.rstrip(
        ":"
    )

    normalized = normalize_text(
        line
    )

    for section, aliases in (
        SECTION_ALIASES.items()
    ):

        for alias in aliases:

            if normalized == normalize_text(
                alias
            ):

                return section

    return None


def extract_sections(
    text
):

    sections = {
        "Skills": "",
        "Education": "",
        "Experience": "",
        "Projects": "",
        "Certifications": "",
        "Achievements": ""
    }

    current = None

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        detected = detect_section(
            line
        )

        if detected:

            current = detected

            continue

        if current:

            sections[
                current
            ] += line + "\n"

    return sections


# ============================================================
# SKILL MATCHING
# ============================================================

def skill_is_matched(
    required_skill,
    resume_skills
):

    if required_skill in resume_skills:

        return True

    related = COMPOSITE_SKILLS.get(
        required_skill,
        []
    )

    for skill in related:

        if skill in resume_skills:

            return True

    return False


# ============================================================
# SENTENCE EXTRACTION
# ============================================================

def find_skill_context(
    skill,
    job_description
):

    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        job_description
    )

    contexts = []

    for sentence in sentences:

        if skill_exists(
            sentence,
            skill
        ):

            contexts.append(
                sentence.lower()
            )

    return " ".join(
        contexts
    )


# ============================================================
# REQUIREMENT CLASSIFICATION
# ============================================================

def classify_requirement(
    skill,
    job_description
):

    context = find_skill_context(
        skill,
        job_description
    )

    # Strong required language
    required_patterns = [
        r"\brequired\b",
        r"\bmust have\b",
        r"\bmust\b",
        r"\bmandatory\b",
        r"\bessential\b",
        r"\bstrong knowledge\b",
        r"\bproficiency\b",
        r"\bminimum\b",
        r"\bneed\b",
        r"\bneeds\b"
    ]

    # Nice-to-have language
    nice_patterns = [
        r"\bnice to have\b",
        r"\nnice-to-have\b",
        r"\nplus\b",
        r"\nbonus\b",
        r"\bbonus skill\b",
        r"\badditional\b",
        r"\boptional\b"
    ]

    preferred_patterns = [
        r"\bpreferred\b",
        r"\bpreferably\b",
        r"\bpreferred qualification\b",
        r"\bdesired\b",
        r"\bfamiliarity\b",
        r"\bexperience with\b"
    ]

    for pattern in required_patterns:

        if re.search(
            pattern,
            context
        ):

            return "Required"

    for pattern in nice_patterns:

        if re.search(
            pattern,
            context
        ):

            return "Nice-to-have"

    for pattern in preferred_patterns:

        if re.search(
            pattern,
            context
        ):

            return "Preferred"

    # Default assumption
    return "Preferred"


# ============================================================
# REQUIREMENT WEIGHTS
# ============================================================

REQUIREMENT_WEIGHTS = {

    "Required": 1.0,
    "Preferred": 0.65,
    "Nice-to-have": 0.35
}


# ============================================================
# WEIGHTED SKILL SCORE
# ============================================================

def calculate_weighted_skill_score(
    resume_skills,
    job_skills,
    job_description
):

    results = []

    total_weight = 0
    achieved_weight = 0

    for skill, info in job_skills.items():

        priority = classify_requirement(
            skill,
            job_description
        )

        weight = REQUIREMENT_WEIGHTS[
            priority
        ]

        matched = skill_is_matched(
            skill,
            resume_skills
        )

        total_weight += weight

        if matched:

            achieved_weight += weight

        results.append(
            {
                "skill": skill,
                "category":
                    info["category"],
                "priority":
                    priority,
                "weight":
                    weight,
                "matched":
                    matched
            }
        )

    if total_weight == 0:

        overall = 0.0

    else:

        overall = (
            achieved_weight
            / total_weight
            * 100
        )

    return (
        round(overall, 2),
        results
    )


# ============================================================
# PRIORITY SCORE
# ============================================================

def priority_score(
    results,
    priority
):

    relevant = [
        item
        for item in results
        if item["priority"] == priority
    ]

    if not relevant:

        return 0.0

    matched = [
        item
        for item in relevant
        if item["matched"]
    ]

    return round(
        len(matched)
        / len(relevant)
        * 100,
        2
    )


# ============================================================
# CATEGORY ANALYSIS
# ============================================================

def category_analysis(
    resume_skills,
    job_skills
):

    categories = {}

    for skill, info in job_skills.items():

        category = info[
            "category"
        ]

        if category not in categories:

            categories[
                category
            ] = {
                "required": [],
                "matched": [],
                "missing": []
            }

        categories[
            category
        ][
            "required"
        ].append(
            skill
        )

        if skill_is_matched(
            skill,
            resume_skills
        ):

            categories[
                category
            ][
                "matched"
            ].append(
                skill
            )

        else:

            categories[
                category
            ][
                "missing"
            ].append(
                skill
            )

    return categories


# ============================================================
# GROUP RESUME SKILLS
# ============================================================

def group_skills(
    skills
):

    grouped = {}

    for skill, info in skills.items():

        category = info[
            "category"
        ]

        grouped.setdefault(
            category,
            []
        ).append(
            skill
        )

    return grouped


# ============================================================
# SECTION SCORES
# ============================================================

def section_scores(
    sections,
    job_description
):

    scores = {}

    for section, content in sections.items():

        if content.strip():

            scores[
                section
            ] = semantic_similarity(
                content,
                job_description
            )

        else:

            scores[
                section
            ] = None

    return scores


# ============================================================
# SECTION RELEVANCE
# ============================================================

def calculate_section_relevance(
    scores
):

    valid_scores = [
        value
        for value in scores.values()
        if value is not None
    ]

    if not valid_scores:

        return 0.0

    return round(
        sum(valid_scores)
        / len(valid_scores),
        2
    )


# ============================================================
# OVERALL SCORE
# ============================================================

def calculate_overall_score(
    weighted_skill,
    semantic,
    tfidf,
    section_relevance
):

    score = (
        weighted_skill * 0.40
        + semantic * 0.25
        + tfidf * 0.15
        + section_relevance * 0.20
    )

    return round(
        score,
        2
    )


# ============================================================
# SCORE LABEL
# ============================================================

def score_label(
    score
):

    if score >= 85:

        return (
            "Excellent Match",
            "success"
        )

    if score >= 70:

        return (
            "Strong Match",
            "success"
        )

    if score >= 55:

        return (
            "Moderate Match",
            "warning"
        )

    return (
        "Needs Improvement",
        "error"
    )


# ============================================================
# STRENGTHS
# ============================================================

def generate_strengths(
    weighted_results,
    category_results,
    section_scores
):

    strengths = []

    required_matched = [
        item
        for item in weighted_results
        if (
            item["priority"] == "Required"
            and item["matched"]
        )
    ]

    if required_matched:

        strengths.append(
            f"You match {len(required_matched)} "
            f"important required skill(s)."
        )

    strong_categories = []

    for category, data in category_results.items():

        if not data["required"]:
            continue

        score = (
            len(data["matched"])
            / len(data["required"])
            * 100
        )

        if score >= 70:

            strong_categories.append(
                category
            )

    if strong_categories:

        strengths.append(
            "Strong coverage in: "
            + ", ".join(
                strong_categories[:3]
            )
        )

    project_score = section_scores.get(
        "Projects"
    )

    if (
        project_score is not None
        and project_score >= 60
    ):

        strengths.append(
            "Your projects are semantically "
            "relevant to this job."
        )

    experience_score = section_scores.get(
        "Experience"
    )

    if (
        experience_score is not None
        and experience_score >= 60
    ):

        strengths.append(
            "Your experience section shows "
            "good relevance to the role."
        )

    if not strengths:

        strengths.append(
            "Your resume contains several "
            "technical skills relevant to the role."
        )

    return strengths


# ============================================================
# WEAKNESSES
# ============================================================

def generate_weaknesses(
    weighted_results,
    category_results
):

    weaknesses = []

    required_missing = [
        item["skill"]
        for item in weighted_results
        if (
            item["priority"] == "Required"
            and not item["matched"]
        )
    ]

    if required_missing:

        weaknesses.append(
            "Missing required skills: "
            + ", ".join(
                required_missing[:6]
            )
        )

    weak_categories = []

    for category, data in category_results.items():

        if not data["required"]:
            continue

        score = (
            len(data["matched"])
            / len(data["required"])
            * 100
        )

        if score < 40:

            weak_categories.append(
                category
            )

    if weak_categories:

        weaknesses.append(
            "Low coverage in: "
            + ", ".join(
                weak_categories[:4]
            )
        )

    nice_missing = [
        item["skill"]
        for item in weighted_results
        if (
            item["priority"]
            == "Nice-to-have"
            and not item["matched"]
        )
    ]

    if nice_missing:

        weaknesses.append(
            "Some optional skills are missing, "
            "including "
            + ", ".join(
                nice_missing[:4]
            )
        )

    return weaknesses


# ============================================================
# RECOMMENDATIONS
# ============================================================

def generate_recommendations(
    weighted_results,
    category_results,
    section_scores
):

    recommendations = []

    required_missing = [
        item["skill"]
        for item in weighted_results
        if (
            item["priority"] == "Required"
            and not item["matched"]
        )
    ]

    preferred_missing = [
        item["skill"]
        for item in weighted_results
        if (
            item["priority"] == "Preferred"
            and not item["matched"]
        )
    ]

    if required_missing:

        recommendations.append(
            "Prioritize the missing required skills: "
            + ", ".join(
                required_missing[:6]
            )
            + "."
        )

    if preferred_missing:

        recommendations.append(
            "Consider adding relevant preferred "
            "skills such as "
            + ", ".join(
                preferred_missing[:5]
            )
            + " if you genuinely have experience "
            "with them."
        )

    projects_score = section_scores.get(
        "Projects"
    )

    if (
        projects_score is not None
        and projects_score < 50
    ):

        recommendations.append(
            "Strengthen your project descriptions "
            "by highlighting technologies, measurable "
            "results, and responsibilities relevant "
            "to this job."
        )

    experience_score = section_scores.get(
        "Experience"
    )

    if (
        experience_score is not None
        and experience_score < 50
    ):

        recommendations.append(
            "Rewrite experience bullets using "
            "job-relevant technologies and measurable "
            "achievements."
        )

    if not recommendations:

        recommendations.append(
            "Your resume is reasonably aligned with "
            "this job. Focus on quantifying achievements "
            "and keeping the most relevant technologies "
            "prominent."
        )

    return recommendations


# ============================================================
# INPUT UI
# ============================================================

st.sidebar.header(
    "⚙️ Analyzer"
)

st.sidebar.write(
    "Upload a resume and provide the "
    "target job description."
)

uploaded_file = st.file_uploader(
    "📥 Upload Resume (PDF)",
    type=["pdf"]
)

job_description = st.text_area(
    "💼 Paste Job Description",
    height=260,
    placeholder=(
        "Paste the complete job description here..."
    )
)


# ============================================================
# RUN ANALYSIS
# ============================================================

if (
    uploaded_file is not None
    and job_description.strip()
):

    resume_text = extract_pdf_text(
        uploaded_file
    )

    if not resume_text.strip():

        st.error(
            "No readable text could be extracted "
            "from this PDF."
        )

        st.stop()


    # --------------------------------------------------------
    # Resume sections
    # --------------------------------------------------------

    sections = extract_sections(
        resume_text
    )


    # --------------------------------------------------------
    # Skills
    # --------------------------------------------------------

    resume_skills = extract_skills(
        resume_text,
        skills_database
    )

    job_skills = extract_skills(
        job_description,
        skills_database
    )


    # --------------------------------------------------------
    # Weighted skill scoring
    # --------------------------------------------------------

    weighted_skill_score, weighted_results = (
        calculate_weighted_skill_score(
            resume_skills,
            job_skills,
            job_description
        )
    )


    # --------------------------------------------------------
    # Matched / missing
    # --------------------------------------------------------

    matched_skills = [
        item["skill"]
        for item in weighted_results
        if item["matched"]
    ]

    missing_skills = [
        item["skill"]
        for item in weighted_results
        if not item["matched"]
    ]


    # --------------------------------------------------------
    # Priority scores
    # --------------------------------------------------------

    required_score = priority_score(
        weighted_results,
        "Required"
    )

    preferred_score = priority_score(
        weighted_results,
        "Preferred"
    )

    nice_score = priority_score(
        weighted_results,
        "Nice-to-have"
    )


    # --------------------------------------------------------
    # TF-IDF
    # --------------------------------------------------------

    tfidf_score = tfidf_similarity(
        resume_text,
        job_description
    )


    # --------------------------------------------------------
    # Semantic similarity
    # --------------------------------------------------------

    semantic_score = semantic_similarity(
        resume_text,
        job_description
    )


    # --------------------------------------------------------
    # Section scores
    # --------------------------------------------------------

    section_score_data = section_scores(
        sections,
        job_description
    )

    section_relevance = (
        calculate_section_relevance(
            section_score_data
        )
    )


    # --------------------------------------------------------
    # Overall score
    # --------------------------------------------------------

    overall_score = calculate_overall_score(
        weighted_skill_score,
        semantic_score,
        tfidf_score,
        section_relevance
    )


    # --------------------------------------------------------
    # Categories
    # --------------------------------------------------------

    categories = category_analysis(
        resume_skills,
        job_skills
    )


    # --------------------------------------------------------
    # Strengths
    # --------------------------------------------------------

    strengths = generate_strengths(
        weighted_results,
        categories,
        section_score_data
    )


    # --------------------------------------------------------
    # Weaknesses
    # --------------------------------------------------------

    weaknesses = generate_weaknesses(
        weighted_results,
        categories
    )


    # --------------------------------------------------------
    # Recommendations
    # --------------------------------------------------------

    recommendations = generate_recommendations(
        weighted_results,
        categories,
        section_score_data
    )


    # ========================================================
    # OVERALL RESULT
    # ========================================================

    st.divider()

    st.subheader(
        "🎯 Overall Resume–Job Match"
    )

    label, status = score_label(
        overall_score
    )

    if status == "success":

        st.success(
            f"**{label} — {overall_score:.2f}%**"
        )

    elif status == "warning":

        st.warning(
            f"**{label} — {overall_score:.2f}%**"
        )

    else:

        st.error(
            f"**{label} — {overall_score:.2f}%**"
        )


    st.progress(
        overall_score / 100
    )


    # ========================================================
    # SCORE CARDS
    # ========================================================

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.metric(
            "Weighted Skills",
            f"{weighted_skill_score:.1f}%"
        )

    with c2:

        st.metric(
            "Semantic",
            f"{semantic_score:.1f}%"
        )

    with c3:

        st.metric(
            "TF-IDF",
            f"{tfidf_score:.1f}%"
        )

    with c4:

        st.metric(
            "Section Relevance",
            f"{section_relevance:.1f}%"
        )


    # ========================================================
    # REQUIREMENT PRIORITIES
    # ========================================================

    st.subheader(
        "🎯 Requirement Priority Analysis"
    )

    p1, p2, p3 = st.columns(3)

    with p1:

        st.metric(
            "Required Skills",
            f"{required_score:.1f}%"
        )

    with p2:

        st.metric(
            "Preferred Skills",
            f"{preferred_score:.1f}%"
        )

    with p3:

        st.metric(
            "Nice-to-have",
            f"{nice_score:.1f}%"
        )


    st.caption(
        "Required skills have the highest weight, "
        "followed by preferred and nice-to-have skills."
    )


    # ========================================================
    # SKILLS FOUND
    # ========================================================

    st.subheader(
        "🧑‍💻 Skills Found in Resume"
    )

    grouped_resume = group_skills(
        resume_skills
    )

    for category, skills in grouped_resume.items():

        with st.expander(
            f"📂 {category} ({len(skills)})"
        ):

            st.write(
                ", ".join(
                    sorted(
                        skills,
                        key=str.lower
                    )
                )
            )


    # ========================================================
    # REQUIRED SKILLS
    # ========================================================

    st.subheader(
        "💼 Skills Required by Job"
    )

    grouped_job = group_skills(
        job_skills
    )

    for category, skills in grouped_job.items():

        with st.expander(
            f"📂 {category} ({len(skills)})"
        ):

            st.write(
                ", ".join(
                    sorted(
                        skills,
                        key=str.lower
                    )
                )
            )


    # ========================================================
    # MATCHED SKILLS
    # ========================================================

    st.subheader(
        "✅ Matched Skills"
    )

    if matched_skills:

        for item in weighted_results:

            if item["matched"]:

                st.success(
                    f"{item['skill']}  •  "
                    f"{item['category']}  •  "
                    f"{item['priority']}"
                )

    else:

        st.warning(
            "No matching skills were detected."
        )


    # ========================================================
    # MISSING SKILLS
    # ========================================================

    st.subheader(
        "❌ Missing Skills"
    )

    if missing_skills:

        for item in weighted_results:

            if not item["matched"]:

                if item["priority"] == "Required":

                    st.error(
                        f"{item['skill']}  •  "
                        f"{item['category']}  •  "
                        f"🔴 Required"
                    )

                elif item["priority"] == "Preferred":

                    st.warning(
                        f"{item['skill']}  •  "
                        f"{item['category']}  •  "
                        f"🟠 Preferred"
                    )

                else:

                    st.info(
                        f"{item['skill']}  •  "
                        f"{item['category']}  •  "
                        f"🟢 Nice-to-have"
                    )

    else:

        st.success(
            "No missing skills detected."
        )


    # ========================================================
    # CATEGORY ANALYSIS
    # ========================================================

    st.divider()

    st.subheader(
        "📂 Skill Category Analysis"
    )

    for category, data in categories.items():

        required = len(
            data["required"]
        )

        matched = len(
            data["matched"]
        )

        score = (
            matched / required * 100
            if required
            else 0
        )

        score = round(
            score,
            2
        )

        st.write(
            f"**{category}**"
        )

        st.progress(
            score / 100
        )

        st.caption(
            f"{matched}/{required} skills matched "
            f"({score:.2f}%)"
        )

        if data["missing"]:

            st.write(
                "Missing: "
                + ", ".join(
                    data["missing"]
                )
            )


    # ========================================================
    # STRENGTHS
    # ========================================================

    st.divider()

    st.subheader(
        "💪 Resume Strengths"
    )

    for strength in strengths:

        st.markdown(
            f"""
            <div class="strength">
            ✅ {strength}
            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # WEAKNESSES
    # ========================================================

    st.subheader(
        "⚠️ Areas to Improve"
    )

    for weakness in weaknesses:

        st.markdown(
            f"""
            <div class="weakness">
            ⚠️ {weakness}
            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # RECOMMENDATIONS
    # ========================================================

    st.subheader(
        "💡 Personalized Recommendations"
    )

    for recommendation in recommendations:

        st.markdown(
            f"""
            <div class="recommendation">
            💡 {recommendation}
            </div>
            """,
            unsafe_allow_html=True
        )


    # ========================================================
    # SECTION SEMANTIC ANALYSIS
    # ========================================================

    st.divider()

    st.subheader(
        "🧠 Section-wise Semantic Analysis"
    )

    section_cols = st.columns(2)

    for index, (
        section,
        score
    ) in enumerate(
        section_score_data.items()
    ):

        with section_cols[
            index % 2
        ]:

            if score is not None:

                st.metric(
                    f"{section} Relevance",
                    f"{score:.2f}%"
                )

            else:

                st.info(
                    f"{section}: Section not detected"
                )


    # ========================================================
    # DETECTED SECTIONS
    # ========================================================

    st.subheader(
        "📑 Detected Resume Sections"
    )

    for section, content in sections.items():

        if content.strip():

            with st.expander(
                f"View {section}"
            ):

                st.text(
                    content.strip()
                )


    # ========================================================
    # SCORE INTERPRETATION
    # ========================================================

    st.subheader(
        "📌 How the Score Works"
    )

    st.markdown(
        f"""
### 🎯 Overall Score: {overall_score:.2f}%

The final score combines multiple signals:

| Component | Weight |
|---|---:|
| Weighted Skill Match | **40%** |
| Semantic Similarity | **25%** |
| TF-IDF Similarity | **15%** |
| Section Relevance | **20%** |

### Skill Priority

**Required → 1.00 weight**

These have the biggest impact on the skill score.

**Preferred → 0.65 weight**

Useful skills that improve the candidate's alignment.

**Nice-to-have → 0.35 weight**

Optional technologies that have a smaller impact.

This prevents a candidate from being heavily penalized
just because a job description contains many optional
technologies.
"""
    )


    # ========================================================
    # DEVELOPER INFORMATION
    # ========================================================

    with st.expander(
        "🔧 Developer Information"
    ):

        st.write(
            f"Resume characters: "
            f"{len(resume_text):,}"
        )

        st.write(
            f"Resume skills detected: "
            f"{len(resume_skills)}"
        )

        st.write(
            f"Job skills detected: "
            f"{len(job_skills)}"
        )

        st.write(
            f"Matched skills: "
            f"{len(matched_skills)}"
        )

        st.write(
            f"Missing skills: "
            f"{len(missing_skills)}"
        )

        st.write(
            f"Weighted skill score: "
            f"{weighted_skill_score:.2f}%"
        )

        st.write(
            f"Overall score: "
            f"{overall_score:.2f}%"
        )