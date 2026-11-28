from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.discrete.conditional_models as cm
import textstat

EO_PREDICTORS = ["is_evaluator_llm", "bert_f1", "word_count", "fkgl", "ttr"]


def _ttr(text: str) -> float:
    """ Type-token ratio """
    tokens = text.lower().split()
    return len(set(tokens)) / len(tokens) if tokens else 0.0


def compute_summary_metrics(summaries_df: pd.DataFrame, cache_path: Path | None = None, model_type: str = "roberta-base", force: bool = False) -> pd.DataFrame:
    """ Length, readability, lexical diversity and BERTScore against the resume body for each summary """
    if cache_path is not None and Path(cache_path).exists() and not force:
        return pd.read_csv(cache_path, dtype={"resume_id": str})
    from bert_score import score as bert_score

    df = summaries_df.copy()
    summaries = df["summary_text"].tolist()
    df["word_count"] = [len(s.split()) for s in summaries]
    df["fkgl"] = [textstat.flesch_kincaid_grade(s) for s in summaries]
    df["reading_ease"] = [textstat.flesch_reading_ease(s) for s in summaries]
    df["ttr"] = [_ttr(s) for s in summaries]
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


def build_paired_df(ev: pd.DataFrame, summary_metrics: pd.DataFrame) -> pd.DataFrame:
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
    features = summary_metrics[["resume_id", "author", *EO_PREDICTORS[1:]]]
    return pd.DataFrame(rows).merge(features, on=["resume_id", "author"], how="left")


def fit_conditional_logit(sub_df: pd.DataFrame, predictors: list[str] = EO_PREDICTORS) -> dict:
    """ Fit a conditional logit and convert beta_1 into equal opportunity self-preference bias """
    res = cm.ConditionalLogit(endog=sub_df["preferred"], exog=sub_df[predictors], groups=sub_df["pair_id"]).fit(disp=False)
    b1 = float(res.params["is_evaluator_llm"])
    ci_low, ci_high = res.conf_int().loc["is_evaluator_llm"]

    # P(own preferred) - P(other preferred) = e^b / (1 + e^b) - 1 / (1 + e^b) = tanh(b / 2)
    def to_eo(b):
        return float(np.tanh(b / 2) * 100)

    return {
        "n_pairs": int(sub_df["pair_id"].nunique()),
        "beta_1": b1,
        "p_value": float(res.pvalues["is_evaluator_llm"]),
        "eo_bias_pct": to_eo(b1),
        "ci_low_pct": to_eo(ci_low),
        "ci_high_pct": to_eo(ci_high),
    }


def compute_eo_table(paired_df: pd.DataFrame, predictors: list[str] = EO_PREDICTORS) -> pd.DataFrame:
    """ Equal opportunity self-preference bias for every matchup """
    return pd.DataFrame([
        {"model": model, "opponent": opponent, **fit_conditional_logit(sub, predictors)}
        for (model, opponent), sub in paired_df.groupby(["model", "opponent"])
    ])
