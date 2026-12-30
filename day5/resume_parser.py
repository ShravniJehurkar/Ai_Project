
import os
import time
import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from groq import Groq
from groq.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, Field
from pypdf import PdfReader
from docx import Document


# -------------------------------
# GROQ SETUP
# -------------------------------

load_dotenv()

my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key kaha hai bhai!")

client = Groq(api_key=my_api_key)
model = "openai/gpt-oss-120b"


def get_response_content(response) -> str:
    content = response.choices[0].message.content

    if content is None:
        raise ValueError("The model returned an empty response.")

    return content


# -------------------------------
# JOB DESCRIPTION
# -------------------------------

job_description = """
# Job Title: Full Stack Developer

**Experience:** 0–2 years  
**Employment Type:** Full-time  
**Education:** Bachelor's degree in Computer Science, Information Technology, or a related field.

## Job Description

We are looking for a motivated Full Stack Developer to design, develop, and maintain scalable web applications. The ideal candidate should have a strong understanding of frontend and backend development, database management, API integration, and software development principles.

Candidates should have experience with at least one backend programming language, preferably Python or C++, and be comfortable building responsive user interfaces and reliable backend services.

## Key Responsibilities

- Develop responsive and user-friendly web applications.
- Build backend services and REST APIs using Python or C++.
- Develop frontend interfaces using HTML, CSS, JavaScript, and React.
- Design, manage, and optimize relational and NoSQL databases.
- Integrate frontend applications with backend APIs.
- Write clean, reusable, and maintainable code.
- Identify, debug, and resolve application issues.
- Implement authentication and authorization mechanisms.
- Collaborate with designers, developers, and other stakeholders.
- Participate in code reviews, testing, and deployment.
- Maintain application performance, scalability, and security.

## Required Skills

- Strong programming knowledge in Python or C++.
- Understanding of Data Structures and Algorithms.
- Knowledge of HTML, CSS, and JavaScript.
- Experience with React or another frontend framework.
- Understanding of backend development and REST APIs.
- Knowledge of SQL databases such as MySQL or PostgreSQL.
- Understanding of Git and GitHub.
- Knowledge of Object-Oriented Programming.
- Understanding of software development and debugging.

## Preferred Skills

- Experience with FastAPI, Django, or Flask.
- Familiarity with Node.js and Express.
- Knowledge of MongoDB or other NoSQL databases.
- Familiarity with AWS or other cloud platforms.
- Understanding of Docker and CI/CD.
- Experience with automated testing.
- Knowledge of authentication protocols and web security.
- Previous internship or project experience in full stack development.

## Qualifications

- Bachelor's degree in Computer Science, IT, or a related discipline.
- 0–2 years of relevant experience.
- Strong analytical and problem-solving abilities.
- Good communication and teamwork skills.
- Ability to learn new technologies and work independently.
"""


# -------------------------------
# JOB DESCRIPTION SCHEMA
# -------------------------------

class JobD(BaseModel):
    role: str
    required_skills: list[str]
    preferred_skills: list[str]
    minimum_experience: float | None
    education_requirements: list[str]
    responsibilities: list[str]


jobd_schema = JobD.model_json_schema()


system_prompt = f"""
You are an expert HR assistant.

Extract structured information from the job description.

Return ONLY valid JSON matching this schema:

{jobd_schema}

IMPORTANT:
- Do not return the schema itself.
- Extract actual information from the job description.
- If minimum experience is not mentioned, return null.
- If list information is missing, return an empty list.
- Do not invent information.
"""


user_prompt = f"""
Analyze the following job description:

{job_description}
"""


messages: list[ChatCompletionMessageParam] = [
    {
        "role": "system",
        "content": system_prompt
    },
    {
        "role": "user",
        "content": user_prompt
    }
]


response = client.chat.completions.create(
    model=model,
    messages=messages,
    response_format={"type": "json_object"}
)

raw_json = get_response_content(response)

job_data = json.loads(raw_json)
job = JobD.model_validate(job_data)

print("Minimum experience:", job.minimum_experience)
print("Education requirements:", job.education_requirements)


# -------------------------------
# RESUME SCHEMAS
# -------------------------------

class MatchResult(BaseModel):
    score: float
    details: dict[str, Any]


class Experience(BaseModel):
    company: str | None = None
    role: str | None = None
    duration: str | None = None
    description: str | None = None
    skills_used: list[str] = Field(default_factory=list)


class Resume(BaseModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None

    total_experience_years: float | None = None

    skills: list[str] = Field(default_factory=list)
    experiences: list[Experience] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)


resume_schema = Resume.model_json_schema()


# -------------------------------
# RESUME SCORING
# -------------------------------

def final_score(job: JobD, resume: Resume) -> MatchResult:

    match_schema = MatchResult.model_json_schema()

    prompt = f"""
You are an HR recruiter.

Compare the candidate's resume with the job description.

JOB DESCRIPTION:

{job.model_dump_json(indent=2)}

CANDIDATE RESUME:

{resume.model_dump_json(indent=2)}

Return JSON matching this schema:

{match_schema}

Evaluate the candidate and provide:

1. Candidate name.
2. Matching skills.
3. Missing important skills.
4. Whether experience requirements are met.
5. Overall match percentage from 0 to 100.
6. A short final verdict.

Put the evaluation details inside the "details" field.

Keep the response concise and do not invent information.
"""

    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"}
    )

    raw_output = get_response_content(response)

    return MatchResult.model_validate_json(raw_output)


# -------------------------------
# RESUME PARSER
# -------------------------------

def parse_resume(resume_text: str) -> Resume:

    system_prompt = f"""
You are an expert resume parser.

Extract information from the resume based on its meaning,
not only exact section headings.

Different headings may contain relevant experience:

- Experience
- Professional Experience
- Work History
- Employment
- Internships

Skills may appear in skills sections, work experience,
internships or projects.

Return ONLY valid JSON matching this schema:

{resume_schema}

IMPORTANT RULES:

1. Do not invent information.
2. If a value is unavailable, return null.
3. If a list has no information, return an empty list.
4. Include internships inside experiences.
5. Extract skills mentioned across the entire resume.
"""

    user_prompt = f"""
Parse the following resume:

{resume_text}
"""

    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_object"}
    )

    raw_output = get_response_content(response)

    return Resume.model_validate_json(raw_output)


# -------------------------------
# PDF READER
# -------------------------------

def read_pdf(file_path: Path) -> str:

    reader = PdfReader(str(file_path))
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


# -------------------------------
# DOCX READER
# -------------------------------

def read_docx(file_path: Path) -> str:

    document = Document(str(file_path))
    text = ""

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            text += paragraph.text + "\n"

    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    text += cell.text + "\n"

    return text


# -------------------------------
# READ RESUME
# -------------------------------

def read_resume(file_path: Path) -> str:

    if file_path.suffix.lower() == ".pdf":
        return read_pdf(file_path)

    elif file_path.suffix.lower() == ".docx":
        return read_docx(file_path)

    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")


# -------------------------------
# PROCESS ALL RESUMES
# -------------------------------

resume_folder = Path("resumes")

if not resume_folder.exists():
    raise FileNotFoundError("The resumes folder was not found.")

all_results = []

for file_path in resume_folder.iterdir():

    if file_path.suffix.lower() not in [".pdf", ".docx"]:
        continue

    print("\nProcessing:", file_path.name)

    resume_text = read_resume(file_path)

    if not resume_text.strip():
        print("Skipping: No readable text found.")
        continue

    # API call 1: Parse resume
    parsed_resume = parse_resume(resume_text)

    time.sleep(5)

    # API call 2: Score resume
    result = final_score(job, parsed_resume)

    print("Score:", result.score)

    all_results.append({
        "name": parsed_resume.name or file_path.stem,
        "score": result.score,
        "details": result.details
    })

    time.sleep(5)


# -------------------------------
# RANK CANDIDATES
# -------------------------------

all_results.sort(
    key=lambda candidate: candidate["score"],
    reverse=True
)

top_2 = all_results[:2]
worst_2 = all_results[-2:]


print("\nTOP 2 CANDIDATES")

for candidate in top_2:

    print(
        candidate["name"],
        "-",
        candidate["score"],
        "%"
    )

    print(candidate["details"])


print("\nLOWEST 2 CANDIDATES")

for candidate in worst_2:

    print(
        candidate["name"],
        "-",
        candidate["score"],
        "%"
    )

    print(candidate["details"])
