import streamlit as st
import os
import requests
from groq import Groq
from dotenv import load_dotenv
import json
import PyPDF2
from bs4 import BeautifulSoup
from datetime import datetime
import re

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4

# Load environment variables
load_dotenv()

# Initialize Groq client
try:
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
except Exception as e:
    st.error(f"Error initializing Groq client: {e}")
    st.stop()


# ---------------------------
# Utility Functions
# ---------------------------

def extract_text_from_pdf(pdf_file):
    """Extract text from uploaded PDF file"""
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return ""


def scrape_job_data(url):
    """Scrape job description from URL"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, 'html.parser')

        for script in soup(["script", "style"]):
            script.decompose()

        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)

        return text[:4000]
    except Exception as e:
        st.error(f"Error scraping URL: {e}")
        return ""


def format_with_groq(text, text_type):
    """Format resume or job description using Groq (cheap model)"""
    try:
        prompt = f"""
        Please format and extract key information from this {text_type}:

        {text[:2500]}

        For resume, extract:
        - Skills
        - Experience
        - Education
        - Projects

        For job description, extract:
        - Required skills
        - Responsibilities
        - Qualifications
        - Tools/Technologies

        Keep it concise and structured.
        """

        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.1-8b-instant",
            max_tokens=700
        )
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error formatting with Groq: {e}")
        return text


def extract_keywords(text):
    """Simple keyword extraction for ATS scoring"""
    words = re.findall(r'\b[a-zA-Z][a-zA-Z0-9+#.-]{2,}\b', text.lower())
    stopwords = {
        "the","and","for","with","from","that","this","have","will","your","you",
        "are","was","were","has","had","but","not","all","any","our","their",
        "about","into","using","used","job","role","work","team","years","year",
        "experience","candidate","skills","responsibilities","qualification"
    }
    return set([w for w in words if w not in stopwords])


def compute_ats_score(resume, jd):
    """Compute ATS match score based on keyword overlap"""
    resume_words = extract_keywords(resume)
    jd_words = extract_keywords(jd)

    if not jd_words:
        return 0, [], []

    common = sorted(list(resume_words.intersection(jd_words)))
    missing = sorted(list(jd_words - resume_words))

    score = int((len(common) / len(jd_words)) * 100)
    score = min(score, 100)

    return score, common[:20], missing[:20]


def clean_text_for_pdf(text):
    """Clean markdown / symbols / weird formatting for PDF"""
    if not text:
        return ""

    text = str(text)

    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"#+\s*", "", text)
    text = re.sub(r"`+", "", text)

    text = text.replace("•", "-")
    text = text.replace("–", "-")
    text = text.replace("—", "-")

    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


# ---------------------------
# MCQ Generation
# ---------------------------

def generate_complex_mcq_questions(job_data, resume):
    prompt = f"""
You are generating a technical online assessment for a candidate.

Your job is to create 10 HIGHLY RELEVANT technical MCQs based STRICTLY on:
1. the JOB DESCRIPTION
2. the candidate RESUME

IMPORTANT RULES:
- Questions MUST be specific to the technologies, tools, frameworks, and responsibilities mentioned in the job description.
- Prioritize skills explicitly mentioned in the job description.
- If the job description mentions Python, SQL, APIs, React, Java, cloud, data analysis, machine learning, etc., questions must be about those.
- Avoid generic repeated questions like caching, load balancer, recommendation systems, or vague architecture questions unless they are clearly relevant to the job description.
- Questions should feel like they were written for THIS exact role, not a generic software role.
- At least:
  - 4 questions should come directly from the JOB DESCRIPTION skills
  - 3 questions should be based on overlap between resume and job description
  - 3 questions can test adjacent concepts needed for the role
- Mix question types:
  - conceptual
  - debugging
  - scenario-based
  - code/output reasoning
  - best-practice questions

JOB DESCRIPTION:
{str(job_data)[:1800]}

CANDIDATE RESUME:
{str(resume)[:1200]}

Return ONLY valid JSON in this format:
{{
    "questions": [
        {{
            "id": 1,
            "question": "string",
            "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
            "correct_answer": "A",
            "explanation": "string"
        }}
    ]
}}

Generate exactly 10 UNIQUE questions.
Do not repeat concepts.
No markdown.
No extra text.
"""

    try:
        response = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert technical interviewer. Generate role-specific technical MCQs only. Return ONLY valid JSON."
                },
                {"role": "user", "content": prompt}
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.8,
            max_tokens=3200
        )

        result = response.choices[0].message.content.strip()

        result = re.sub(r"^```json\s*", "", result)
        result = re.sub(r"^```\s*", "", result)
        result = re.sub(r"\s*```$", "", result)
        result = result.strip()

        try:
            return json.loads(result)

        except json.JSONDecodeError as e:
            st.error(f"MCQ JSON error: {e}")

            start = result.find("{")
            end = result.rfind("}") + 1

            if start != -1 and end > start:
                try:
                    return json.loads(result[start:end])
                except:
                    pass

            return {"error": "MCQ parsing failed", "raw_response": result[:1000]}

    except Exception as e:
        st.error(f"Error generating MCQs: {str(e)}")
        return {"error": str(e)}


def parse_mcqs(mcq_data):
    questions = []

    if isinstance(mcq_data, dict):
        if "error" in mcq_data:
            st.error(f"Error in MCQ generation: {mcq_data['error']}")
            if "raw_response" in mcq_data:
                st.text("Raw response preview:")
                st.text(str(mcq_data['raw_response'])[:500])
            return []

        if "questions" in mcq_data:
            for q_data in mcq_data["questions"]:
                question = {
                    'question': q_data.get('question', ''),
                    'options': q_data.get('options', []),
                    'correct': q_data.get('correct_answer', '').replace(')', '').strip(),
                    'explanation': q_data.get('explanation', '')
                }
                if question['question']:
                    questions.append(question)

        return questions

    return []


# ---------------------------
# DSA Generation
# ---------------------------

def generate_complex_dsa_problems(job_data):
    prompt = f"""
    Based on the job description, generate 1 MEDIUM level DSA coding problem.

    Job Description:
    {str(job_data)[:500]}

    Requirements:
    - Medium difficulty
    - Real-world scenario if possible
    - Clear input/output
    - Practical coding interview style

    Return ONLY valid JSON:

    {{
        "problems": [
            {{
                "id": 1,
                "title": "Problem Title",
                "difficulty": "Medium",
                "description": "Problem description",
                "input_format": "Input format",
                "output_format": "Output format",
                "constraints": "Constraints",
                "sample_input": "Example input",
                "sample_output": "Example output",
                "test_cases": [
                    {{
                        "input": "input1",
                        "expected_output": "output1"
                    }},
                    {{
                        "input": "input2",
                        "expected_output": "output2"
                    }},
                    {{
                        "input": "input3",
                        "expected_output": "output3"
                    }}
                ]
            }}
        ]
    }}

    No markdown. No explanation. Only JSON.
    """

    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "Return ONLY valid JSON."},
                {"role": "user", "content": prompt}
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.3,
            max_tokens=2200
        )

        result = response.choices[0].message.content.strip()

        result = re.sub(r"^```json\s*", "", result)
        result = re.sub(r"^```\s*", "", result)
        result = re.sub(r"\s*```$", "", result)
        result = result.strip()

        try:
            parsed = json.loads(result)
            if "problems" in parsed and len(parsed["problems"]) > 0:
                return parsed

        except json.JSONDecodeError as e:
            print("DSA JSON error:", e)

            start = result.find("{")
            end = result.rfind("}") + 1

            if start != -1 and end > start:
                try:
                    return json.loads(result[start:end])
                except:
                    pass

        return {"error": "DSA parsing failed", "raw_response": result[:1000]}

    except Exception as e:
        print(f"Error generating DSA problems: {str(e)}")
        return {"error": str(e)}


def parse_dsa_questions(dsa_data):
    questions = {}

    if isinstance(dsa_data, dict):
        if "error" in dsa_data:
            st.error(f"Error in DSA generation: {dsa_data['error']}")
            if "raw_response" in dsa_data:
                st.text("Raw response preview:")
                st.text(str(dsa_data['raw_response'])[:500])
            return {}

        if "problems" in dsa_data:
            for i, problem in enumerate(dsa_data["problems"]):
                level = problem.get("title", problem.get("difficulty", f"Problem_{i+1}"))
                questions[level] = {
                    'problem': problem.get('description', ''),
                    'input_format': problem.get('input_format', ''),
                    'output_format': problem.get('output_format', ''),
                    'constraints': problem.get('constraints', ''),
                    'sample_input': problem.get('sample_input', ''),
                    'sample_output': problem.get('sample_output', ''),
                    'test_cases': problem.get('test_cases', [])
                }

        return questions

    return {}


# ---------------------------
# Code Evaluation
# ---------------------------

def evaluate_code_solution(code, test_cases_data, problem_description):
    if isinstance(test_cases_data, list):
        test_cases = test_cases_data
    else:
        test_cases = []

    prompt = f"""
    Evaluate the following code solution against the given problem and test cases.

    PROBLEM:
    {problem_description}

    USER'S CODE:
    {code}

    TEST CASES:
    {json.dumps(test_cases, indent=2)}

    Return ONLY valid JSON in this exact format:
    {{
        "total_test_cases": {len(test_cases)},
        "passed_test_cases": 0,
        "failed_test_cases": 0,
        "test_results": [
            {{
                "test_case": 1,
                "status": "PASSED",
                "expected": "expected output",
                "actual": "actual output or error message",
                "error": null
            }}
        ],
        "overall_feedback": "Detailed feedback",
        "time_complexity": "Big O",
        "space_complexity": "Big O"
    }}

    Return ONLY the JSON.
    """

    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are an expert code evaluator. Return only valid JSON."},
                {"role": "user", "content": prompt}
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            max_tokens=1800
        )

        result = response.choices[0].message.content.strip()

        result = re.sub(r"^```json\s*", "", result)
        result = re.sub(r"^```\s*", "", result)
        result = re.sub(r"\s*```$", "", result)
        result = result.strip()

        try:
            eval_result = json.loads(result)

            total_cases = len(test_cases)
            passed = eval_result.get('passed_test_cases', 0)
            failed = eval_result.get('failed_test_cases', 0)

            if passed + failed != total_cases:
                eval_result['failed_test_cases'] = max(0, total_cases - passed)
                eval_result['total_test_cases'] = total_cases

            return eval_result

        except json.JSONDecodeError:
            start = result.find("{")
            end = result.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(result[start:end])
            else:
                return {"error": "Could not parse evaluation response"}

    except Exception as e:
        st.error(f"Error evaluating code: {str(e)}")
        return {"error": str(e)}


# ---------------------------
# Resume Analysis
# ---------------------------

def generate_resume_analysis(resume, job_data, mcq_score, dsa_results, ats_score, common, missing):
    """Generate structured resume analysis with ATS score"""
    try:
        prompt = f"""
        Analyze this candidate's resume against the job description and assessment performance.

        ATS Score: {ats_score}

        Matched Skills:
        {common}

        Missing Skills:
        {missing}

        RESUME:
        {resume[:2200]}

        JOB DESCRIPTION:
        {job_data[:1800]}

        MCQ SCORE:
        {mcq_score}

        DSA RESULTS:
        {dsa_results}

        Give the response in a clean, readable format with these exact sections:

        Resume Strengths:
        - point 1
        - point 2
        - point 3

        Resume Weaknesses:
        - point 1
        - point 2
        - point 3

        Missing Skills / Gaps vs Job Description:
        - point 1
        - point 2
        - point 3

        Resume Improvement Suggestions:
        - point 1
        - point 2
        - point 3
        - point 4

        Final Hiring Readiness Summary:
        <short paragraph>

        Rules:
        - Keep it concise and practical
        - Avoid markdown symbols like ** or ###
        - Do not return JSON
        - Do not use unnecessary decoration
        """

        response = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama-3.1-8b-instant",
            max_tokens=1200
        )
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error generating resume analysis: {e}")
        return "Error generating resume analysis"


# ---------------------------
# PDF Report
# ---------------------------

def generate_final_report(resume, job_data, mcq_score, mcq_total, mcq_details, dsa_results, user_codes, resume_analysis, ats_score, common, missing):
    """Generate clean structured PDF report"""

    file_path = "assessment_report.pdf"

    doc = SimpleDocTemplate(file_path, pagesize=A4, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        name='TitleStyle',
        parent=styles['Title'],
        alignment=TA_CENTER,
        fontSize=18,
        leading=22,
        spaceAfter=20
    )

    heading_style = ParagraphStyle(
        name='HeadingStyle',
        parent=styles['Heading2'],
        fontSize=13,
        leading=16,
        spaceAfter=10
    )

    body_style = ParagraphStyle(
        name='BodyStyle',
        parent=styles['BodyText'],
        fontSize=10,
        leading=14,
        spaceAfter=8
    )

    elements = []

    def add_heading(text):
        elements.append(Paragraph(clean_text_for_pdf(text), heading_style))
        elements.append(Spacer(1, 6))

    def add_paragraph(text):
        cleaned = clean_text_for_pdf(text).replace("\n", "<br/>")
        elements.append(Paragraph(cleaned, body_style))
        elements.append(Spacer(1, 8))

    def add_bullets(text):
        lines = clean_text_for_pdf(text).split("\n")
        for line in lines:
            line = line.strip()
            if line:
                if not line.startswith("-"):
                    line = f"- {line}"
                elements.append(Paragraph(line, body_style))
        elements.append(Spacer(1, 8))

    elements.append(Paragraph("AI Resume Screening Assessment Report", title_style))
    elements.append(Spacer(1, 12))

    add_heading("Resume Summary")
    add_paragraph(resume[:1500])

    add_heading("Job Description Summary")
    add_paragraph(job_data[:1500])

    add_heading("ATS Match Analysis")
    add_paragraph(f"ATS Score: {ats_score}%")

    table_data = [["Matched Skills", "Missing Skills"]]
    max_len = max(len(common), len(missing), 1)
    for i in range(max_len):
        table_data.append([
            common[i] if i < len(common) else "",
            missing[i] if i < len(missing) else ""
        ])

    table = Table(table_data, colWidths=[240, 240])
    table.setStyle(TableStyle([
        ('GRID', (0, 0), (-1, -1), 0.75, colors.black),
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold')
    ]))
    elements.append(table)
    elements.append(Spacer(1, 15))

    add_heading("MCQ Assessment Results")
    percentage = (mcq_score / mcq_total) * 100 if mcq_total > 0 else 0
    add_paragraph(f"Score: {mcq_score}/{mcq_total}")
    add_paragraph(f"Percentage: {percentage:.1f}%")

    add_heading("MCQ Question-wise Breakdown")
    mcq_lines = mcq_details.strip().split("\n")
    for line in mcq_lines:
        if line.strip():
            add_paragraph(line)

    add_heading("DSA Assessment Results")
    if dsa_results:
        for level, result in dsa_results.items():
            add_paragraph(f"{level}: {str(result)}")
    else:
        add_paragraph("No DSA evaluation submitted.")

    add_heading("Resume Analysis")
    add_paragraph(resume_analysis)

    add_heading("Report Metadata")
    add_paragraph(f"Generated on: {st.session_state.get('timestamp', 'N/A')}")

    doc.build(elements)
    return file_path


# ---------------------------
# Main App
# ---------------------------

def main():
    st.set_page_config(page_title="AI Resume Screening System", layout="wide")

    st.title("🎯 AI-Powered Resume Screening System")
    st.markdown("Technical assessment + resume analysis based on job description")

    if 'stage' not in st.session_state:
        st.session_state.stage = 'upload'
    if 'resume' not in st.session_state:
        st.session_state.resume = ""
    if 'job_data' not in st.session_state:
        st.session_state.job_data = ""
    if 'mcq_questions' not in st.session_state:
        st.session_state.mcq_questions = []
    if 'dsa_questions' not in st.session_state:
        st.session_state.dsa_questions = {}
    if 'mcq_answers' not in st.session_state:
        st.session_state.mcq_answers = {}
    if 'mcq_score' not in st.session_state:
        st.session_state.mcq_score = 0
    if 'dsa_results' not in st.session_state:
        st.session_state.dsa_results = {}
    if 'user_codes' not in st.session_state:
        st.session_state.user_codes = {}
    if 'questions_generated' not in st.session_state:
        st.session_state.questions_generated = False

    with st.sidebar:
        st.subheader("Debug Info")
        st.write(f"Stage: {st.session_state.stage}")
        st.write(f"MCQ Questions: {len(st.session_state.mcq_questions)}")
        st.write(f"DSA Questions: {len(st.session_state.dsa_questions)}")
        st.write(f"Questions Generated: {st.session_state.questions_generated}")

    if st.session_state.stage == 'upload':
        st.header("📄 Upload Resume and Job Description")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Resume")
            resume_file = st.file_uploader("Upload Resume (PDF)", type=['pdf'])

        with col2:
            st.subheader("Job Description")
            jd_option = st.radio("Input method:", ["Paste Text", "URL"])

            if jd_option == "Paste Text":
                jd_text = st.text_area("Job Description", height=200)
            else:
                jd_text = st.text_input("Job Description URL")

        if st.button("Submit & Generate Assessment", type="primary", use_container_width=True):
            if resume_file and jd_text:
                with st.spinner("Processing documents and generating assessment..."):
                    resume_text = extract_text_from_pdf(resume_file)
                    if resume_text:
                        st.session_state.resume = format_with_groq(resume_text, "resume")

                    if jd_option == "URL":
                        scraped_text = scrape_job_data(jd_text)
                        if scraped_text:
                            st.session_state.job_data = format_with_groq(scraped_text, "job description")
                    else:
                        st.session_state.job_data = format_with_groq(jd_text, "job description")

                    st.info("Generating MCQ questions...")
                    mcq_data = generate_complex_mcq_questions(st.session_state.job_data, st.session_state.resume)
                    st.session_state.mcq_questions = parse_mcqs(mcq_data)

                    st.info("Generating DSA problem...")
                    dsa_data = generate_complex_dsa_problems(st.session_state.job_data)
                    st.session_state.dsa_questions = parse_dsa_questions(dsa_data)

                    st.session_state.questions_generated = True
                    st.session_state.timestamp = str(datetime.now())

                    st.success(f"Generated {len(st.session_state.mcq_questions)} MCQ questions")
                    st.success(f"Generated {len(st.session_state.dsa_questions)} DSA problem(s)")

                    if st.session_state.mcq_questions or st.session_state.dsa_questions:
                        st.session_state.stage = 'mcq'
                        st.rerun()
                    else:
                        st.error("Failed to generate questions. Please try again.")
            else:
                st.error("Please upload resume and provide job description")

    elif st.session_state.stage == 'mcq':
        st.header("📝 MCQ Assessment")
        st.markdown(f"**{len(st.session_state.mcq_questions)} Job-Relevant Technical Questions**")

        if st.session_state.mcq_questions:
            with st.form("mcq_form"):
                for i, q in enumerate(st.session_state.mcq_questions):
                    st.subheader(f"Question {i+1}")
                    st.write(q['question'])

                    answer = st.radio(
                        f"Select answer:",
                        q['options'],
                        key=f"mcq_{i}",
                        index=None
                    )
                    st.session_state.mcq_answers[i] = answer
                    st.markdown("---")

                col1, col2 = st.columns(2)
                with col1:
                    if st.form_submit_button("Submit MCQ Assessment", type="primary"):
                        correct = 0
                        for i, q in enumerate(st.session_state.mcq_questions):
                            user_answer = st.session_state.mcq_answers.get(i, "")
                            if user_answer and user_answer[0] == q['correct']:
                                correct += 1

                        st.session_state.mcq_score = correct
                        st.success(f"MCQ Completed! Score: {correct}/{len(st.session_state.mcq_questions)}")
                        st.session_state.stage = 'dsa'
                        st.rerun()

                with col2:
                    if st.form_submit_button("Skip to DSA"):
                        st.session_state.stage = 'dsa'
                        st.rerun()
        else:
            st.error("No MCQ questions found. Please go back and regenerate.")
            if st.button("Back to Upload"):
                st.session_state.stage = 'upload'
                st.rerun()

    elif st.session_state.stage == 'dsa':
        st.header("💻 DSA Problem Solving")

        if st.session_state.dsa_questions and len(st.session_state.dsa_questions) > 0:
            for level, q in st.session_state.dsa_questions.items():
                st.subheader(f"📝 {level}")

                with st.expander(f"Problem Statement - {level}", expanded=True):
                    st.markdown("**Problem Description:**")
                    st.write(q.get('problem', 'No problem description available'))

                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**Input Format:**")
                        st.write(q.get('input_format', 'Not specified'))

                        st.markdown("**Constraints:**")
                        st.write(q.get('constraints', 'Not specified'))

                    with col2:
                        st.markdown("**Output Format:**")
                        st.write(q.get('output_format', 'Not specified'))

                        if q.get('sample_input') and q.get('sample_output'):
                            st.markdown("**Sample:**")
                            st.code(f"Input: {q.get('sample_input')}\nOutput: {q.get('sample_output')}", language="text")

                test_cases = q.get('test_cases', [])
                if test_cases:
                    with st.expander(f"View Test Cases - {level} ({len(test_cases)} cases)"):
                        for i, tc in enumerate(test_cases):
                            if isinstance(tc, dict):
                                st.write(f"**Test Case {i+1}:**")
                                st.write(f"Input: {tc.get('input', 'N/A')}")
                                st.write(f"Expected Output: {tc.get('expected_output', 'N/A')}")
                                st.markdown("---")

                st.markdown(f"**Your Solution for {level}:**")
                code = st.text_area(
                    f"Write your solution here:",
                    height=250,
                    key=f"code_{level}",
                    placeholder="# Write your solution here\n\ndef solve():\n    pass"
                )

                if code.strip():
                    st.session_state.user_codes[level] = code

                col1, col2 = st.columns([1, 2])

                with col1:
                    if st.button(f"Run Solution", key=f"run_{level}", type="secondary"):
                        if code.strip():
                            with st.spinner(f"Evaluating solution..."):
                                result = evaluate_code_solution(code, test_cases, q.get('problem', ''))
                                st.session_state.dsa_results[level] = result
                        else:
                            st.error("Please enter your code first!")

                with col2:
                    if level in st.session_state.dsa_results:
                        result = st.session_state.dsa_results[level]
                        if isinstance(result, dict):
                            if 'passed_test_cases' in result:
                                col_a, col_b, col_c = st.columns(3)
                                with col_a:
                                    st.metric("Passed", result.get('passed_test_cases', 0))
                                with col_b:
                                    st.metric("Failed", result.get('failed_test_cases', 0))
                                with col_c:
                                    st.metric("Total", result.get('total_test_cases', 0))

                            with st.expander(f"Detailed Results - {level}"):
                                if 'overall_feedback' in result:
                                    st.write("**Feedback:**", result['overall_feedback'])
                                if 'time_complexity' in result:
                                    st.write("**Time Complexity:**", result['time_complexity'])
                                if 'space_complexity' in result:
                                    st.write("**Space Complexity:**", result['space_complexity'])

                st.markdown("---")

            col1, col2, col3 = st.columns(3)

            with col1:
                if st.button("⬅️ Back to MCQ", use_container_width=True):
                    st.session_state.stage = 'mcq'
                    st.rerun()

            with col2:
                if st.button("✅ Complete Assessment", type="primary", use_container_width=True):
                    st.session_state.stage = 'result'
                    st.rerun()

            with col3:
                if st.button("🔄 Skip to Results", use_container_width=True):
                    st.session_state.stage = 'result'
                    st.rerun()

        else:
            st.error("❌ No DSA questions found.")

    elif st.session_state.stage == 'result':
        st.header("📊 Assessment Results")

        mcq_total = len(st.session_state.mcq_questions)

        ats_score, common, missing = compute_ats_score(
            st.session_state.resume,
            st.session_state.job_data
        )

        st.subheader("📊 ATS Match Analysis")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("ATS Score", f"{ats_score}%")
        with col2:
            st.metric("Matched Skills", len(common))

        st.write("**Matched Skills:**", ", ".join(common[:10]) if common else "None found")
        st.write("**Missing Skills:**", ", ".join(missing[:10]) if missing else "None")

        st.subheader("📝 MCQ Results")
        if mcq_total > 0:
            mcq_percentage = (st.session_state.mcq_score / mcq_total) * 100

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Score", f"{st.session_state.mcq_score}/{mcq_total}")
            with col2:
                st.metric("Percentage", f"{mcq_percentage:.1f}%")
            with col3:
                grade = "Excellent" if mcq_percentage >= 80 else "Good" if mcq_percentage >= 60 else "Needs Improvement"
                st.metric("Grade", grade)

        st.subheader("📘 MCQ Explanations")
        for i, q in enumerate(st.session_state.mcq_questions):
            with st.expander(f"Question {i+1} Explanation"):
                st.write(f"**Question:** {q['question']}")
                st.write(f"**Correct Answer:** {q['correct']}")
                st.write(f"**Explanation:** {q.get('explanation', 'No explanation available')}")

        st.subheader("💻 DSA Results")
        for level, result in st.session_state.dsa_results.items():
            with st.expander(f"{level} Results"):
                st.write(result)
                if level in st.session_state.user_codes:
                    st.code(st.session_state.user_codes[level], language="python")

        st.subheader("📄 Resume Analysis")
        with st.spinner("Generating resume analysis..."):
            dsa_summary = "\n".join([f"{k}: {v}" for k, v in st.session_state.dsa_results.items()])

            resume_analysis = generate_resume_analysis(
                st.session_state.resume,
                st.session_state.job_data,
                f"{st.session_state.mcq_score}/{mcq_total}",
                dsa_summary,
                ats_score,
                common,
                missing
            )

            st.markdown(resume_analysis)

        mcq_details = ""
        for i, q in enumerate(st.session_state.mcq_questions):
            user_answer = st.session_state.mcq_answers.get(i, "Not answered")
            correct_answer = q['correct']
            status = "✓" if (user_answer and user_answer[0] == correct_answer) else "✗"
            mcq_details += f"Q{i+1}: {status} Your answer: {user_answer}, Correct: {correct_answer}\n"

        final_report = generate_final_report(
            st.session_state.resume,
            st.session_state.job_data,
            st.session_state.mcq_score,
            mcq_total,
            mcq_details,
            st.session_state.dsa_results,
            st.session_state.user_codes,
            resume_analysis,
            ats_score,
            common,
            missing
        )

        col1, col2 = st.columns(2)
        with col1:
            with open(final_report, "rb") as f:
                st.download_button(
                    "📥 Download PDF Report",
                    f,
                    file_name="assessment_report.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True
                )

        with col2:
            if st.button("🔄 Start New Assessment", use_container_width=True):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()


if __name__ == "__main__":
    main()