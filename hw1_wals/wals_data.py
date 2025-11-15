import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import sys

# in ./data/ directory from: wals-v2020.4
FEATURES_FILE = "./data/features.csv"
VALUES_FILE = "./data/values.csv"
LANGUAGES_FILE = "./data/languages.csv"

def similarity_matrix(wals: pd.DataFrame):
    """
    Computes a similarity matrix for a given dataframe containing WALS feature data.
    The way it works, language-feature data is parsed onto a matrix such that pairwise
    similarity between all languages found in the database is computed.

    Parameters
    ----------
    wals : DataFrame
        languages and their related feature data from the WALS database

    Returns
    ----------
    features : pd.DataFrame
        reshaped WALS features dataframe by filling in missing values with 0s
        and only considering first occurrence of each potential feature for a language
    similarities : ndarray
        pairwise cosine similarities between all features of all languages in the WALS dataframe
    """
    # 
    features = wals.pivot_table(index="Language_ID", columns="Feature_ID", values="Value", aggfunc="first").fillna(0)
    similarities = cosine_similarity(features)
    return features, similarities


def find_in_wals(lang_names, wals : pd.DataFrame):
    """
    Checks whether a set of languages exists in a data frame containing WALS data,
    and selects them and their respective data.

    Parameters
    ----------
    languages : list
        list of language names, in English
    wals : pd.DataFrame
        df containing language and feature-values information

    Returns
    ----------
    selected : pd.DataFrame
        selection of languages and their related data from the WALS database
    """
    # wals df has 2 cols: Name_x (feature) and Name_y (language)
    selected = wals[wals['Name_y'].isin(lang_names)]

    if selected.empty:
        print("(!) No data found for the requested languages\n")
        sys.exit(-1)
    
    return selected


def load_from_wals(lang_names):
    """
    Loads WALS data of [full or specific set of] languages (https://wals.info) and the values of their observed features.

    The following data is loaded:
    - features: identification and description of each WALS feature,
    - values: per-language value of each defined feature,
    - languages: identification and description of all WALS languages,

    and is unified into a merged data structure.

    Parameters
    ----------
    lang_names : list
        list of language names, in English
        if None is given, all language data is parsed

    Returns
    ----------
    langs_data : pd.DataFrame
        dataframe containing unified information of languages and the respective values of observed features
    """
    # load data & rename ID columns
    languoid = pd.read_csv(LANGUAGES_FILE).rename(columns={"ID": "Language_ID"})
    features = pd.read_csv(FEATURES_FILE).rename(columns={"ID": "Feature_ID"})
    values = pd.read_csv(VALUES_FILE)

    feature_values = values.merge(features, left_on="Parameter_ID", right_on="Feature_ID", how="left")
    wals_data = feature_values.merge(languoid, on="Language_ID", how="left")
    
    if lang_names:
        wals_data = wals_data[wals_data["Name_y"].isin(lang_names)]
    
    return wals_data
