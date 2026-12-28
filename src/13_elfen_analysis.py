import os
os.environ["OMP_NUM_THREADS"] = os.environ["POLARS_MAX_THREADS"] = "1"  # one thread per process

import multiprocessing as mp
from pathlib import Path
import polars as pl
import spacy
from elfen.emotion import get_avg_arousal, get_avg_dominance
from elfen.lexical_richness import get_mtld

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Data" / "speeches_with_masking.csv"
LEXICON_PATH = ROOT / "Data" / "Danish-NRC-VAD-Lexicon.txt"
RESULTS_PATH = ROOT / "Results"/"ELFEN"

TEST_SIZE = None  # number of random texts to test on; set to None for the full run
CPUS = 32


def load():
    """Load the model and lexicon once in each process."""
    global nlp, lexicon
    nlp = spacy.load("da_core_news_sm", disable=["parser", "ner"])
    lexicon = (
        pl.read_csv(LEXICON_PATH, separator="\t", quote_char=None)
        .select(pl.col("Danish Word").str.to_lowercase(), arousal="Arousal", dominance="Dominance")
        .group_by("Danish Word").mean()
        .rename({"Danish Word": "Danish"})  # the column name ELFEN expects
    )


def analyse(df):
    docs = list(nlp.pipe(df["speech_masked"]))
    df = df.with_columns(
        pl.Series("tokens", [[t.lower_ for t in d if t.is_alpha] for d in docs], dtype=pl.List(pl.String)),
        pl.Series("lemmas", [[t.lemma_.lower() for t in d if t.is_alpha] for d in docs], dtype=pl.List(pl.String)),
    )
    df = get_avg_dominance(df, lexicon=lexicon, language="da", nan_value=None)
    df = get_avg_arousal(df, lexicon=lexicon, language="da", nan_value=None)
    df = get_mtld(df)
    long_enough = pl.col("tokens").list.len() >= 50 
    return df.with_columns(mtld=pl.when(long_enough).then("mtld")).drop("tokens", "lemmas")


if __name__ == "__main__":
    df = pl.read_csv(DATA_PATH, infer_schema_length=0).with_columns(
        year=pl.col("date").str.extract(r"((?:18|19|20)\d{2})").cast(pl.Int32)
    ).drop_nulls(["speech_masked", "gender", "year"]).select("speech_masked", "gender", "date", "year", "speaker_id", "group")
    if TEST_SIZE:
        df = df.sample(min(TEST_SIZE, len(df)), seed=1)

    with mp.get_context("spawn").Pool(CPUS, initializer=load) as pool:
        result = pl.concat(pool.map(analyse, df.iter_slices(500)))

    name = "test" if TEST_SIZE else "full"
    result.write_csv(RESULTS_PATH / f"{name}_results.csv")
    print(f"Texts without an MTLD score: {result['mtld'].null_count()} of {len(result)}")