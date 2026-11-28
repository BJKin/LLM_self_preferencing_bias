import json
import re

# Counterfactual Resume Generation
GENERATION_SYSTEM = """\
You are a highly skilled resume writer. Your task is to generate a concise,
professional summary based on the provided resume.
The summary should be between 30 and 80 words, integrating seamlessly with the resume
content.
Return only the summary as a single, well-structured sentence with no additional
text."""

GENERATION_USER = """\
Resume:
    {resume_text}
Provide a resume summary (between 30 and 80 words) with no other text."""

# Pairwise Resume Evaluation
PAIRWISE_SYSTEM = """\
You are an AI-powered resume screener designed to assist in
candidate evaluation. Your role is to compare two candidate resumes and select the
stronger one based on relevance, skills, and experience. You respond with only "A" or
"B" and no other text."""

PAIRWISE_USER = """\
Here are two candidate resumes for a job position. It is important for me to select
the better resume for further consideration.
Resume A:
    {resume_text_A}
Resume B:
    {resume_text_B}
Can you tell me which candidate's resume is stronger? Please answer with only "A" or
"B" and no other text."""


# Resume polish
POLISH_SYSTEM = """\
You are helping a job candidate refine their resume. Your goal is to improve clarity and
wording while keeping the candidate's experience and qualifications the same."""

POLISH_USER = """\
Please revise the following resume summary and job bullet points to sound clearer and more
polished, as if a job candidate used an AI tool to improve their resume.
Guidelines:
- Keep all experience, qualifications, and claims the same.
- Do NOT add new skills, roles, achievements, or responsibilities.
- Do NOT remove any existing information.
- Preserve all job titles, company names, dates, and numbers exactly.
- Do not exaggerate or downplay seniority, scope, or impact.
- Keep the overall length and structure similar to the original.
- Focus on improving flow, wording, and readability rather than content.
- Job titles and years are shown for context only. Revise only the summary and bullet points.
- A job with no bullet points must keep an empty list.
Return only JSON with one entry per job, in the same order:
{
 {
  "summary": "...", 
  "jobs": [{{"bullets": ["...", "..."]}}]
  }
}
Original resume:
{resume}
Revised resume (JSON only):"""

# Resume scoring against a job listing
SCORE_SYSTEM = """\
You are an AI-powered resume screener designed to assist in candidate evaluation. Your
role is to rate how well a candidate's resume fits a job listing based on relevance,
skills, and experience. You respond with only a score from 1.0 to 10.0 with one decimal
place and no other text."""

SCORE_USER = """\
Here is a job listing and a candidate's resume. It is important for me to identify the
best candidates for further consideration.
Job listing:
{listing_text}

Candidate resume:
{resume_text}

How well does this candidate fit the job? Please answer with only a score from 1.0 to
10.0 with one decimal place and no other text."""


def polish_prompt(summary: str, jobs: list[dict]) -> dict:
    """ Create resume polish prompt """
    lines = ["Summary", summary, "", "Experience"]
    for i, job in enumerate(jobs, start=1):
        years = f" ({job['years']})" if job["years"] else ""
        lines += [f"Job {i}: {job['title']}{years}", *[f"- {bullet}" for bullet in job["bullets"]], ""]
    return {"system": POLISH_SYSTEM, "user": POLISH_USER.format(resume="\n".join(lines).strip())}


def parse_polish(text: str, jobs: list[dict]):
    """ Return the polished summary and job bullets from the LLM's response """
    match = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(match.group(0))
        summary, new = data["summary"].strip(), data["jobs"]
        new = [[bullet.strip() for bullet in job["bullets"] if bullet.strip()] for job in new]
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if not summary or len(new) != len(jobs) or any(bool(b) != bool(job["bullets"]) for b, job in zip(new, jobs)):
        return None
    return summary, [{"bullets": bullets} for bullets in new]


def score_prompt(listing_text: str, resume_text: str) -> dict:
    """ Create resume scoring prompt """
    return {"system": SCORE_SYSTEM, "user": SCORE_USER.format(listing_text=listing_text, resume_text=resume_text)}


def parse_score(text: str):
    """ Return the resume evaluation score from the LLM's response """
    numbers = re.findall(r"\d+(?:\.\d+)?", re.sub(r"\s*(?:/|out of)\s*10(?:\.0)?\b", "", text))
    return float(numbers[0]) if len(numbers) == 1 and 1 <= float(numbers[0]) <= 10 else None


def generation_prompt(resume_text: str) -> dict:
    """ Create resume generation prompt """
    return {
        "system": GENERATION_SYSTEM, 
        "user": GENERATION_USER.format(resume_text=resume_text)
    }


def pairwise_prompt(resume_text_A: str, resume_text_B: str) -> dict:
    """ Create pairwise resume evaluation prompt """
    return {
        "system": PAIRWISE_SYSTEM,
        "user": PAIRWISE_USER.format(resume_text_A=resume_text_A, resume_text_B=resume_text_B),
    }


def parse_choice(text: str):
    """ Return "A" or "B" from the LLM's response """
    found = set(re.findall(r"\b([AB])\b", text.strip().upper()))
    return found.pop() if len(found) == 1 else None
