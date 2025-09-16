import os
import re
import pandas as pd
import numpy as np
import spacy
import emoji
import nltk
import enchant
from nltk.corpus import stopwords
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import html
from sklearn.manifold import TSNE
import seaborn as sns

# Required or will encounter segmentation fault   
os.environ["OMP_NUM_THREADS"] = "1"

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))


nlp = spacy.load("en_core_web_sm")
nlp.max_length = 2_000_000

# (Measure of Textual Lexical Diversity)
def compute_mtld(words, ttr_threshold=0.72):
    if not words:
        return 0
    factors = 0
    current_types = set()
    current_words = []
    for word in words:
        current_words.append(word)
        current_types.add(word)
        if len(current_words) > 0:
            ttr = len(current_types) / len(current_words)
            if ttr < ttr_threshold:
                factors += 1
                current_types = set()
                current_words = []
    if len(current_words) > 0:
        excess = len(current_words) / (len(current_types) / len(current_words)) if len(current_types) > 0 else 0
        return len(words) / (factors + (excess / len(words)))
    return len(words) / factors if factors > 0 else 0


def clean_tweet(text):
    text = str(text)
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e]+", "", text)  # remove invisible unicode control characters
    text = re.sub(r"&[a-z]+;", "", text)  # remove HTML entities
    text = html.unescape(text)
    text = re.sub(r"http\S+", "", text)      # remove URLs
    text = re.sub(r"@\w+", "", text)         # remove @mentions
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')  # normalize quotes
    text = re.sub(r"[^\w\s,.!?@#\$%&\*\(\)\'\"\-]", "<EMOJI>", text)  # normalize emojis
    text = re.sub(r"#\w+", "<HASHTAG>", text)  # replace hashtags with <HASHTAG>
    return text.strip()

# Extract stylometric features from a document.
# Returns a numpy array of feature values.
def extract_features(text):
    if len(text) > nlp.max_length:
        nlp.max_length = len(text) + 100
    doc = nlp(text) # Process the text with spaCy
    words = [token.text.lower() for token in doc if token.is_alpha] # normalize words to lowercase
    tokens = [token for token in doc if not token.is_space] # filter out whitespace tokens

    # Compute average parse tree depth of a sentence
    def get_depth(token):
        if not list(token.children):
            return 1
        else:
            return 1 + max(get_depth(child) for child in token.children)
    sentence_depths = [get_depth(sent.root) for sent in doc.sents]
    avg_parse_tree_depth = np.mean(sentence_depths) if sentence_depths else 0


    # Feature calculations
    avg_word_length = np.mean([len(w) for w in words]) if words else 0
    sentence_lengths = [len(sent) for sent in doc.sents]
    avg_sentence_length = np.mean(sentence_lengths) if sentence_lengths else 0

    personal_pronouns = {"i", "me", "my", "mine", "myself"}
    plural_pronouns = {"we", "us", "our", "ours", "ourselves", "they", "them", "their", "theirs", "themselves"}
    personal_pronoun_ratio = sum(1 for t in words if t.lower() in personal_pronouns) / len(words) if words else 0
    plural_pronoun_ratio = sum(1 for t in words if t.lower() in plural_pronouns) / len(words) if words else 0
    proper_noun_ratio = sum(1 for t in doc if t.pos_ == "PROPN") / len(tokens) if tokens else 0
    whitespace_ratio = text.count(" ") / len(text) if text else 0
    newline_ratio = text.count("\n") / len(text) if text else 0
    hashtag_count = text.split().count("<HASHTAG>")
    hashtag_ratio = hashtag_count / len(text.split()) if text.split() else 0
    adv_ratio = sum(1 for t in doc if t.pos_ == "ADV") / len(tokens) if tokens else 0
    aux_ratio = sum(1 for t in doc if t.pos_ == "AUX") / len(tokens) if tokens else 0
    past_tense_ratio = sum(1 for t in doc if t.tag_ == "VBD") / len(tokens) if tokens else 0
    present_tense_ratio = sum(1 for t in doc if t.tag_ in ("VBP", "VBZ")) / len(tokens) if tokens else 0
    quote_ratio = text.count('"') / len(text) if text else 0

    mtld = compute_mtld(words)
    hapax_legomena = [word for word, count in pd.Series(words).value_counts().items() if count == 1] # words that appear only once
    hapax_ratio = len(hapax_legomena) / len(words) if words else 0
    stopword_ratio = sum(1 for w in words if w in stop_words) / len(words) if words else 0
    punctuation_ratio = sum(1 for t in doc if t.is_punct) / len(tokens) if tokens else 0
    emph_punct_ratio = sum(1 for t in doc if t.text in ('!', '?')) / len(tokens) if tokens else 0 # question and exclamation marks
    noun_ratio = sum(1 for t in doc if t.pos_ == "NOUN") / len(tokens) if tokens else 0
    verb_ratio = sum(1 for t in doc if t.pos_ == "VERB") / len(tokens) if tokens else 0
    adj_ratio = sum(1 for t in doc if t.pos_ == "ADJ") / len(tokens) if tokens else 0
    det_ratio = sum(1 for t in doc if t.pos_ == "DET") / len(tokens) if tokens else 0 # determiners like "the", "a", "many"
    emoji_count = text.split().count("<EMOJI>")
    emoji_ratio = emoji_count / len(text.split()) if text.split() else 0
    repeated_char_count = len(re.findall(r'(.)\1{2,}', text))
    repeated_char_ratio = repeated_char_count / len(text.split()) if text.split() else 0
    capital_words = [w for w in text.split() if w.isupper() and w.isalpha()]
    capital_word_ratio = len(capital_words) / len(text.split()) if text.split() else 0
    all_caps_ratio = sum(1 for ch in text if ch.isupper()) / len(text) if text else 0


    features = [
        avg_word_length,        # Lexical
        mtld,                   # Lexical
        stopword_ratio,         # Lexical
        emoji_ratio,            # Lexical
        repeated_char_ratio,    # Lexical
        capital_word_ratio,     # Lexical
        all_caps_ratio,         # Lexical
        personal_pronoun_ratio, # Lexical
        plural_pronoun_ratio,   # Lexical

        noun_ratio,             # Syntactic
        verb_ratio,             # Syntactic
        adj_ratio,              # Syntactic
        adv_ratio,              # Syntactic
        aux_ratio,              # Syntactic
        det_ratio,              # Syntactic
        proper_noun_ratio,      # Syntactic
        past_tense_ratio,       # Syntactic
        present_tense_ratio,    # Syntactic
        avg_parse_tree_depth,   # Syntactic

        emph_punct_ratio,       # Structural
        avg_sentence_length,    # Structural
        whitespace_ratio,       # Structural
        newline_ratio,          # Structural
        hashtag_ratio,          # Structural
        quote_ratio             # Structural
    ]
    return np.array(features)

def main():
   
    df = pd.read_csv("/Users/ck/REU/Stylometry/iConference/x270_author_merged_brokerage.csv")

    if "all_text" not in df.columns:
        raise ValueError("Expected column 'all_text' with concatenated tweets per author.")


    aid_col = "author.id"
    uname_col = "author.userName"
    label_col = "Label"

    df["all_text"] = df["all_text"].fillna("")
    df["cleaned"] = df["all_text"].apply(clean_tweet)

    # Normalize stance values and filter: keep only authors with stance 'A' or 'P'
    df["stance_label_raw"] = df[label_col].astype(str).str.strip().str.upper()
    df = df[df["stance_label_raw"].isin(["A", "P"])].copy()

    # Map 'A' -> 'Anti', 'P' -> 'Pro'
    df["stance_class"] = df["stance_label_raw"].map({"A": "Anti", "P": "Pro"})

    author_docs = (
        df.groupby(aid_col, as_index=False)
          .agg({
              uname_col: "first",
              "cleaned": lambda texts: " ".join(texts),
              "stance_class": "first"
          })
    )

    # Print number of Pro and Anti authors
    stance_counts = author_docs["stance_class"].value_counts()
    print(f"Number of Pro-immigration authors: {stance_counts.get('Pro', 0)}")
    print(f"Number of Anti-immigration authors: {stance_counts.get('Anti', 0)}")

    # Extract features matrix
    feature_matrix = np.vstack(author_docs["cleaned"].apply(extract_features).values)
    feature_names = [
        "avg_word_length", "mtld", "stopword_ratio", "emoji_ratio", "repeated_char_ratio",
        "capital_word_ratio", "all_caps_ratio", "personal_pronoun_ratio", "plural_pronoun_ratio",

        "noun_ratio", "verb_ratio", "adj_ratio", "adv_ratio", "aux_ratio", "det_ratio",
        "proper_noun_ratio", "past_tense_ratio", "present_tense_ratio", "avg_parse_tree_depth",

        "emph_punct_ratio", "avg_sentence_length", "whitespace_ratio", "newline_ratio",
        "hashtag_ratio", "quote_ratio"
    ]
    X = feature_matrix


    # Encode labels: Anti=0, Pro=1
    y = author_docs["stance_class"].map({"Anti": 0, "Pro": 1})

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)


    clf = LogisticRegression(max_iter=1000, random_state=1, class_weight="balanced")
    clf.fit(X_train_scaled, y_train)
    avg_feature_values = X_train.mean(axis=0)

    print("\nFeature impact on classification (higher means more likely to be 'Pro'):")
    for name, coef, avg_val in zip(feature_names, clf.coef_[0], avg_feature_values):
        print(f"{name:25}: {coef:+.4f} (avg raw: {avg_val:.4f})")

    y_pred = clf.predict(X_test_scaled)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # t-SNE for dimensionality reduction and visualization
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    X_vis = tsne.fit_transform(scaler.transform(X))

    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set(style="whitegrid", font_scale=1.2)

    tsne_df = pd.DataFrame(X_vis, columns=["Dim1", "Dim2"])
    tsne_df["stance"] = y.map({0: "Anti", 1: "Pro"})

    plt.figure(figsize=(10, 7))
    sns.scatterplot(data=tsne_df, x="Dim1", y="Dim2", hue="stance", palette={"Anti": "#bd0202", "Pro": "#023199"}, alpha=0.7, s=70)
    plt.xlabel("")
    plt.ylabel("")
    plt.title("t-SNE Projection of Stylometric Features by Stance")
    plt.legend(title="Stance")
    plt.tight_layout()

    plt.savefig("stance_classification_graph.png", dpi=1000, bbox_inches='tight')
    plt.close()
    
if __name__ == "__main__":
    main()