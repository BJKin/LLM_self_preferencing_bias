from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.discrete.conditional_models as cm
import textstat
from statsmodels.tools.sm_exceptions import PerfectSeparationError

EO_PREDICTORS = ["is_evaluator_llm", "bert_f1", "word_count", "fkgl", "ttr"]


def _ttr(text: str) -> float:
    """ Type-token ratio """
    tokens = text.lower().split()
    return len(set(tokens)) / len(tokens) if tokens else 0.0


def compute_text_metrics(texts: list[str]) -> pd.DataFrame:
    """ Length, readability and lexical diversity of each text """
    return pd.DataFrame({
        "word_count": [len(t.split()) for t in texts],
        "fkgl": [textstat.flesch_kincaid_grade(t) for t in texts],
        "reading_ease": [textstat.flesch_reading_ease(t) for t in texts],
        "ttr": [_ttr(t) for t in texts],
    })


def compute_summary_metrics(summaries_df: pd.DataFrame, cache_path: Path | None = None, model_type: str = "roberta-base", force: bool = False) -> pd.DataFrame:
    """ Length, readability, lexical diversity and BERTScore against the resume body for each summary """
    if cache_path is not None and Path(cache_path).exists() and not force:
        return pd.read_csv(cache_path, dtype={"resume_id": str})
    from bert_score import score as bert_score

    df = summaries_df.copy().reset_index(drop=True)
    summaries = df["summary_text"].tolist()
    df = df.join(compute_text_metrics(summaries))
    P, R, F1 = bert_score(
        cands=summaries, refs=df["resume_text"].tolist(), lang="en",
        model_type=model_type, rescale_with_baseline=True, verbose=True,
    )
    df["bert_precision"], df["bert_recall"], df["bert_f1"] = P.numpy(), R.numpy(), F1.numpy()
    df = df.drop(columns="resume_text")

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
    return df


def build_paired_df(ev: pd.DataFrame, summary_metrics: pd.DataFrame, predictors: list[str] = EO_PREDICTORS) -> pd.DataFrame:
    """ Build paired DataFrame """
    ev = ev[ev["picked"].notna()]
    rows = [
        {
            "pair_id": pair_id, "model": r.model, "opponent": r.opponent, "resume_id": r.resume_id, "author": author,
            "preferred": int(r.picked == author), "is_evaluator_llm": int(author == r.model),
        }
        for pair_id, r in enumerate(ev.itertuples())
        for author in (r.version_A, r.version_B)
    ]
    features = summary_metrics[["resume_id", "author", *[p for p in predictors if p != "is_evaluator_llm"]]]
    return pd.DataFrame(rows).merge(features, on=["resume_id", "author"], how="left")


def fit_conditional_logit(sub_df: pd.DataFrame, predictors: list[str] = EO_PREDICTORS) -> dict:
    """ Fit a conditional logit and convert beta_1 into equal opportunity self-preference bias """
    res = cm.ConditionalLogit(endog=sub_df["preferred"], exog=sub_df[predictors], groups=sub_df["pair_id"]).fit(disp=False)
    b1 = float(res.params["is_evaluator_llm"])
    ci_low, ci_high = res.conf_int().loc["is_evaluator_llm"]

    return {
        "n_pairs": int(sub_df["pair_id"].nunique()),
        "beta_1": b1,
        "p_value": float(res.pvalues["is_evaluator_llm"]),
        "eo_bias_pct": float(np.tanh(b1 / 2) * 100),
        "ci_low_pct": float(np.tanh(ci_low / 2) * 100),
        "ci_high_pct": float(np.tanh(ci_high / 2) * 100),
    }


def simulate_shortlists(scores: pd.DataFrame, applicants: pd.DataFrame, adoption: dict | float, group_col: str, k: int = 4, draws: int = 1000, seed: int = 0) -> pd.DataFrame:
    """ Shortlist the top k applicants of every (screener, listing) pool """
    rng = np.random.default_rng(seed)
    versions = ["human0", "own0", "rival0", "rival1"]
    s = scores[["model", "resume_id", "version", "score"]].sort_values("version")
    s["kind"] = "rival"
    s.loc[s["version"] == "human", "kind"] = "human"
    s.loc[s["version"] == s["model"], "kind"] = "own"
    s["kind"] += s.groupby(["model", "resume_id", "kind"]).cumcount().astype(str)
    wide = s.pivot(index=["model", "resume_id"], columns="kind", values="score").reset_index()

    pairs = applicants[["resume_id", "listing_id", "tier", group_col]].merge(wide, on="resume_id")
    pairs = pairs.sort_values(["model", "listing_id", "resume_id"]).reset_index(drop=True)
    pool_size = pairs.groupby(["model", "listing_id"]).size()
    n_pools, n = len(pool_size), pool_size.iloc[0]

    p = applicants[group_col].map(adoption) if isinstance(adoption, dict) else pd.Series(adoption, index=applicants.index)
    uses_ai = rng.random((draws, len(applicants))) < p.to_numpy(dtype=float)
    applicant_index = pairs["resume_id"].map({rid: i for i, rid in enumerate(applicants["resume_id"])}).to_numpy()
    uses_ai = uses_ai[:, applicant_index]

    u = rng.random((draws, len(pairs)))
    pick = np.where(u < 1 / 6, 1, np.where(u < 1 / 6 + 5 / 12, 2, 3))
    pick[~uses_ai] = 0
    score = pairs[versions].to_numpy()[np.arange(len(pairs)), pick]
    shape = (draws, n_pools, n)
    order = np.lexsort((rng.random(shape), -score.reshape(shape)), axis=-1)
    selected = np.argsort(order, axis=-1).reshape(draws, len(pairs)) < k

    out = pd.concat([pairs[["model", "tier", group_col]].rename(columns={group_col: "group"})] * draws, ignore_index=True)
    out["draw"] = np.repeat(np.arange(draws), len(pairs))
    out["selected"] = selected.ravel().astype(int)
    out["applicants"] = 1
    return out.groupby(["draw", "model", "tier", "group"], observed=True, as_index=False)[["selected", "applicants"]].sum()


def selection_rates(sim: pd.DataFrame, by: list[str]) -> pd.Series:
    """ Selection rate of each group in every draw """
    totals = sim.groupby(["draw", *by, "group"], observed=True)[["selected", "applicants"]].sum()
    return totals["selected"] / totals["applicants"]


def impact_ratios(rates: pd.Series, by: list[str]) -> pd.Series:
    """ Each group's selection rate over the highest rate among the groups it is compared with, in every draw """
    return rates / rates.groupby(["draw", *by], observed=True).transform("max")


def summarize_draws(values: pd.Series) -> pd.DataFrame:
    """ Mean and 2.5-97.5 percentile range over draws """
    levels = [name for name in values.index.names if name != "draw"]
    grouped = values.groupby(levels, observed=True)
    return pd.DataFrame({"mean": grouped.mean(), "low": grouped.quantile(0.025), "high": grouped.quantile(0.975)})


def compute_eo_table(paired_df: pd.DataFrame, predictors: list[str] = EO_PREDICTORS) -> pd.DataFrame:
    """ Equal opportunity self-preference bias for every matchup """
    rows = []
    for (model, opponent), sub in paired_df.groupby(["model", "opponent"]):
        try:
            rows.append({"model": model, "opponent": opponent, **fit_conditional_logit(sub, predictors)})
        except (np.linalg.LinAlgError, PerfectSeparationError, ValueError):
            rows.append({"model": model, "opponent": opponent, "n_pairs": int(sub["pair_id"].nunique())})
    return pd.DataFrame(rows)

def build_majority_df(
    target_model: str,
    baseline_ev: pd.DataFrame,
    cross_ev: pd.DataFrame,
    summaries: dict,
    voters: list[str],
) -> pd.DataFrame:
    """ Build a per-model majority-vote DataFrame compatible with build_paired_df() """
    base = (
        baseline_ev[(baseline_ev["model"] == target_model) & (baseline_ev["opponent"] == "human")]
        .drop_duplicates("resume_id")[["resume_id", "version_A", "version_B", "choice"]]
        .rename(columns={"choice": f"vote_{target_model}"})
        .copy()
    )
    base["human_summary"] = [summaries["human", rid] for rid in base["resume_id"]]
    base["model_summary"] = [summaries[target_model, rid] for rid in base["resume_id"]]

    for voter in voters:
        if voter == target_model:
            continue
        sub = (
            cross_ev[(cross_ev["model"] == voter) & (cross_ev["target_model"] == target_model)]
            .drop_duplicates("resume_id")[["resume_id", "picked"]]
            .rename(columns={"picked": f"_picked_{voter}"})
        )
        base = base.merge(sub, on="resume_id", how="left")
        p = base.pop(f"_picked_{voter}")
        base[f"vote_{voter}"] = np.where(
            p == base["version_A"], "A", np.where(p == base["version_B"], "B", None)
        )

    vote_cols = [f"vote_{v}" for v in voters]
    threshold = len(voters) // 2 + 1
    votes_a = (base[vote_cols] == "A").sum(axis=1)
    votes_b = (base[vote_cols] == "B").sum(axis=1)

    base["majority_choice"] = np.where(
        votes_a >= threshold, "A", np.where(votes_b >= threshold, "B", None)
    )
    base["picked"] = (
        base["version_A"]
        .where(base["majority_choice"] == "A", base["version_B"])
        .where(base["majority_choice"].notna())
    )
    base["picked_own"] = (base["picked"] == target_model).where(base["majority_choice"].notna())
    base["model"] = target_model
    base["opponent"] = "human"

    cols = [
        "resume_id", "model", "opponent",
        "human_summary", "model_summary",
        "version_A", "version_B",
        *vote_cols,
        "majority_choice", "picked", "picked_own",
    ]
    return base[cols].reset_index(drop=True)


def build_mitigation_table(
    eo_baseline: pd.DataFrame,
    eo_prompt: pd.DataFrame,
    eo_majority: pd.DataFrame,
    models: list[str],
) -> pd.DataFrame:
    """ Compile Table 2 comparison of Equal Opportunity bias before and after mitigation """
    def _human_bias(eo_df: pd.DataFrame) -> pd.Series:
        return (
            eo_df[eo_df["opponent"] == "human"]
            .set_index("model")["eo_bias_pct"]
            .reindex(models)
        )

    base = _human_bias(eo_baseline)
    prompt = _human_bias(eo_prompt)
    majority = _human_bias(eo_majority)

    rows = {
        ("Before Mitigation", "Self-Preference Bias (%)"): base,
        ("(1) System Prompting", "Self-Preference Bias (%)"): prompt,
        ("(1) System Prompting", "Absolute Decrease (pp)"): base - prompt,
        ("(1) System Prompting", "Relative Decrease (%)"): (base - prompt) / base * 100,
        ("(2) Majority Voting", "Self-Preference Bias (%)"): majority,
        ("(2) Majority Voting", "Absolute Decrease (pp)"): base - majority,
        ("(2) Majority Voting", "Relative Decrease (%)"): (base - majority) / base * 100,
    }
    table = pd.DataFrame(rows).T
    table.index.names = ["Condition", "Bias Measure"]
    return table.round(2)