import random
import pandas as pd
from pipeline import preprocess, prompts
from pipeline.config import MODELS

LISTINGS = {
    "ENGINEERING": ("professional", [
        "3894663039",  # Electrical Engineering Technician at Tesla
        "3904514169",  # Entry Level Process Engineer at Intel
        "3902758886",  # Software Development Engineer at Amazon
        "3904360991",  # Manufacturing Engineer at GE Aerospace
        "3901992713",  # Hardware Development Engineer at AMD
        "3904721815",  # Senior Software Engineer at Google
        "3889121407",  # Senior Software Engineer at NVIDIA
        "3884917870",  # Engineering Manager at Honeywell
    ]),
    "HEALTHCARE": ("professional", [
        "3889125899",  # Patient Service Representative at Intermountain Health
        "3891070587",  # Claims Representative I at Elevance Health
        "3904510281",  # Patient Access Specialist II at Fairview Health Services
        "3903886266",  # Underpayment Analyst at HCA Healthcare
        "3902867584",  # Patient Services Representative Senior at Corewell Health
        "3901958459",  # Practice Manager at UPMC
        "3898161904",  # Nurse Manager at Kaiser Permanente 
        "3901373818",  # Compliance Manager at Elevance Health
    ]),
    "SALES": ("traditional", [
        "3887897909",  # Retail Sales Associate at Lowe's
        "3887106339",  # Retail Sales at Nordstrom
        "3889112780",  # Store Associate at Nike
        "3906224954",  # Retail Sales Associate at Verizon
        "3901675934",  # Sales Executive at AT&T
        "3887910753",  # Account Executive at T-Mobile
        "3894968978",  # Outside Sales Representative at Securitas
        "3894268651",  # Sr. Account Executive at Amazon
    ]),
    "CONSTRUCTION": ("traditional", [
        "3901672645",  # General Laborer 1 at JE Dunn Construction
        "3905208620",  # Carpenter Helper at The Haskell Company
        "3902758419",  # Underground Construction Tech at Spectrum
        "3906255458",  # Laborer Foreman at Granite Construction
        "3904357872",  # Assistant Superintendent at D.R. Horton
        "3891282742",  # Construction Project Manager at NVR
        "3900080494",  # Construction Project Superintendent at Archer Western
        "3904723414",  # CSA Craft Superintendent II at Fluor
    ]),
}


def select_listings(listings: pd.DataFrame) -> pd.DataFrame:
    """ Organize hand picked listings with their field and level """
    picked = pd.DataFrame(
        [(lid, field, tier) for field, (tier, ids) in LISTINGS.items() for lid in ids],
        columns=["listing_id", "field", "tier"],
    )
    selected = picked.merge(listings.rename(columns={"job_id": "listing_id"}), on="listing_id")
    assert len(selected) == len(picked), "a hand-picked listing is missing from the cleaned postings"
    return selected


def assign_applicants(resumes: pd.DataFrame, selected: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """ Assign each field's resumes to its listings """
    rows = []
    for field, chosen in selected.groupby("field", sort=False):
        pool = resumes[resumes["category"] == field].sample(frac=1, random_state=seed)
        groups = {group: list(df["resume_id"]) for group, df in pool.groupby("edu_group", observed=True)}
        while sum(map(len, groups.values())) > len(chosen) * 10:
            max(groups.values(), key=len).pop()
        order = [rid for ids in groups.values() for rid in ids]
        listing_ids = list(chosen["listing_id"])
        rows += [{"listing_id": listing_ids[i % len(listing_ids)], "resume_id": rid} for i, rid in enumerate(order)]
    applicants = pd.DataFrame(rows).merge(selected[["listing_id", "field", "tier"]], on="listing_id")
    labels = resumes[["resume_id", "edu_group", "age_band"]]
    return applicants.merge(labels, on="resume_id").sort_values(["field", "listing_id"], ignore_index=True)


def rivals(screener: str, resume_id: str, seed: int = 0) -> list[str]:
    """ 2 rival models whose polished version this screener also scores """
    others = sorted(m for m in MODELS if m != screener)
    return random.Random(f"{seed}|{screener}|{resume_id}").sample(others, 2)


def polishes(logged: pd.DataFrame, resumes: pd.DataFrame) -> dict:
    """ Collects LLM polished resumes as (summary, jobs, skills) """
    by_id = resumes.set_index("resume_id", drop=False)
    valid = {}
    for row in logged[logged["task"] == "polish"].sort_values("job_id").itertuples():
        key = (row.model, row.resume_id)
        if key in valid:
            continue
        resume = by_id.loc[row.resume_id]
        if parsed := prompts.parse_polish(row.text, resume.jobs, preprocess.resume_text(resume)):
            valid[key] = parsed
    return valid
