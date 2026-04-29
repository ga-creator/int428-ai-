import pandas as pd

# -----------------------------
# TITANIC DATA
# -----------------------------
_titanic_df = None

def load_titanic():
    global _titanic_df
    if _titanic_df is None:
        _titanic_df = pd.read_csv("titanic.csv")
        _titanic_df['Sex'] = _titanic_df['Sex'].str.lower()
    return _titanic_df


def query_titanic(claim: str):
    df = load_titanic()
    claim = claim.lower()

    survived = df[df['Survived'] == 1]
    died = df[df['Survived'] == 0]

    women = survived[survived['Sex'] == 'female'].shape[0]
    men = survived[survived['Sex'] == 'male'].shape[0]

    # -----------------------------
    # COMPARISON FIRST
    # -----------------------------
    if "men" in claim and "women" in claim:
        if "more" in claim or "than" in claim:
            if "men" in claim.split("than")[0]:
                return men > women, f"Men: {men}, Women: {women}"
            else:
                return women > men, f"Women: {women}, Men: {men}"

    # -----------------------------
    # BASIC COUNTS
    # -----------------------------
    if "women" in claim and "survive" in claim:
        return True, f"{women} women survived Titanic"

    if "men" in claim and "survive" in claim:
        return True, f"{men} men survived Titanic"

    if "women" in claim and "died" in claim:
        count = died[died['Sex'] == 'female'].shape[0]
        return True, f"{count} women died on Titanic"

    if "men" in claim and "died" in claim:
        count = died[died['Sex'] == 'male'].shape[0]
        return True, f"{count} men died on Titanic"

    # -----------------------------
    # SURVIVAL RATE
    # -----------------------------
    if "survival rate" in claim and "women" in claim and "men" in claim:
        women_rate = women / df[df['Sex'] == 'female'].shape[0]
        men_rate = men / df[df['Sex'] == 'male'].shape[0]
        return women_rate > men_rate, f"Women: {women_rate:.2%}, Men: {men_rate:.2%}"

    # -----------------------------
    # FIRST CLASS
    # -----------------------------
    if "first class" in claim and "survive" in claim:
        first_total = df[df['Pclass'] == 1].shape[0]
        first_surv = df[(df['Pclass'] == 1) & (df['Survived'] == 1)].shape[0]
        rate = first_surv / first_total if first_total else 0
        return True, f"First class survival rate: {rate:.2%}"

    # -----------------------------
    # CHILDREN VS ADULTS
    # -----------------------------
    if "children" in claim and "survive" in claim:
        children = df[df['Age'] < 16]
        adults = df[df['Age'] >= 16]

        child_rate = children['Survived'].mean()
        adult_rate = adults['Survived'].mean()

        return child_rate > adult_rate, f"Children: {child_rate:.2%}, Adults: {adult_rate:.2%}"

    return None, None


# -----------------------------
# NETFLIX DATA
# -----------------------------
_netflix_df = None

def load_netflix():
    global _netflix_df
    if _netflix_df is None:
        _netflix_df = pd.read_csv("netflix.csv")
        _netflix_df['type'] = _netflix_df['type'].str.lower()
        _netflix_df['country'] = _netflix_df['country'].fillna("").str.lower()
        _netflix_df['listed_in'] = _netflix_df['listed_in'].fillna("").str.lower()
    return _netflix_df


def query_netflix(claim: str):
    df = load_netflix()
    claim = claim.lower()

    # -----------------------------
    # COUNT TYPES
    # -----------------------------
    if "how many movies" in claim:
        count = df[df['type'] == 'movie'].shape[0]
        return True, f"{count} movies in Netflix dataset"

    if "how many tv shows" in claim or "series" in claim:
        count = df[df['type'] == 'tv show'].shape[0]
        return True, f"{count} TV shows in Netflix dataset"

    # -----------------------------
    # COUNTRY
    # -----------------------------
    if "india" in claim:
        count = df[df['country'].str.contains("india")].shape[0]
        return True, f"{count} titles from India"

    if "united states" in claim or "usa" in claim:
        count = df[df['country'].str.contains("united states")].shape[0]
        return True, f"{count} titles from USA"

    # -----------------------------
    # GENRE
    # -----------------------------
    if "comedy" in claim:
        count = df[df['listed_in'].str.contains("comedy")].shape[0]
        return True, f"{count} comedy titles"

    if "drama" in claim:
        count = df[df['listed_in'].str.contains("drama")].shape[0]
        return True, f"{count} drama titles"

    # -----------------------------
    # MOVIES VS TV SHOWS
    # -----------------------------
    if "movies" in claim and "tv shows" in claim:
        movies = df[df['type'] == 'movie'].shape[0]
        tv = df[df['type'] == 'tv show'].shape[0]

        if "more" in claim or "than" in claim:
            if claim.index("movies") < claim.index("tv"):
                return movies > tv, f"Movies: {movies}, TV Shows: {tv}"
            else:
                return tv > movies, f"TV Shows: {tv}, Movies: {movies}"

    return None, None


# -----------------------------
# ROUTER
# -----------------------------
def query_dataset(claim: str):
    claim = claim.lower()

    if "titanic" in claim:
        return query_titanic(claim)

    if "netflix" in claim:
        return query_netflix(claim)

    return None, None