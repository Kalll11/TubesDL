import random
import re

from nltk.corpus import wordnet


STOP_WORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves", "he", "him",
    "his", "himself", "she", "her", "hers", "herself", "it", "its",
    "itself", "they", "them", "their", "theirs", "themselves", "what",
    "which", "who", "whom", "this", "that", "these", "those", "am",
    "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "having", "do", "does", "did", "doing", "a", "an", "the",
    "and", "but", "if", "or", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "no", "nor", "not", "only", "own", "same",
    "so", "than", "too", "very", "can", "will", "just", "should", "now",
}


def get_only_chars(text):
    text = text.lower().replace("'", "").replace("’", "").replace("-", " ")
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def get_synonyms(word):
    synonyms = set()

    try:
        synsets = wordnet.synsets(word)
    except LookupError as exc:
        raise LookupError(
            "WordNet belum tersedia. Jalankan nltk.download('wordnet') "
            "dan nltk.download('omw-1.4') terlebih dahulu."
        ) from exc

    for synset in synsets:
        for lemma in synset.lemmas():
            synonym = lemma.name().replace("_", " ").replace("-", " ").lower()
            synonym = re.sub(r"[^a-z\s]", " ", synonym)
            synonym = re.sub(r"\s+", " ", synonym).strip()
            if synonym and synonym != word:
                synonyms.add(synonym)

    return sorted(synonyms)


def synonym_replacement(words, n):
    new_words = words.copy()
    candidates = list(dict.fromkeys(word for word in words if word not in STOP_WORDS))
    random.shuffle(candidates)

    replaced = 0
    for word in candidates:
        synonyms = get_synonyms(word)
        if not synonyms:
            continue

        synonym = random.choice(synonyms)
        new_words = [synonym if token == word else token for token in new_words]
        replaced += 1

        if replaced >= n:
            break

    return new_words


def random_insertion(words, n):
    new_words = words.copy()
    if not new_words:
        return new_words

    for _ in range(n):
        for _ in range(10):
            random_word = random.choice(new_words)
            synonyms = get_synonyms(random_word)
            if synonyms:
                synonym = random.choice(synonyms)
                insert_at = random.randint(0, len(new_words))
                new_words.insert(insert_at, synonym)
                break

    return new_words


def random_swap(words, n):
    new_words = words.copy()
    if len(new_words) < 2:
        return new_words

    for _ in range(n):
        index_1, index_2 = random.sample(range(len(new_words)), 2)
        new_words[index_1], new_words[index_2] = new_words[index_2], new_words[index_1]

    return new_words


def random_deletion(words, p):
    if len(words) <= 1 or p <= 0:
        return words.copy()

    kept_words = [word for word in words if random.random() > p]
    if not kept_words:
        return [random.choice(words)]

    return kept_words


def eda(sentence, alpha_sr=0.1, alpha_ri=0.1, alpha_rs=0.1, p_rd=0.1, num_aug=9):
    if not isinstance(sentence, str):
        raise TypeError("sentence harus berupa string")
    if not isinstance(num_aug, int) or num_aug < 0:
        raise ValueError("num_aug harus berupa integer >= 0")

    for name, value in {
        "alpha_sr": alpha_sr,
        "alpha_ri": alpha_ri,
        "alpha_rs": alpha_rs,
        "p_rd": p_rd,
    }.items():
        if not 0 <= value <= 1:
            raise ValueError(f"{name} harus berada pada rentang 0 sampai 1")

    cleaned_sentence = get_only_chars(sentence)
    words = cleaned_sentence.split()
    if not words:
        return [cleaned_sentence]

    num_words = len(words)
    num_per_technique = num_aug // 4 + 1
    augmented_sentences = []

    if alpha_sr > 0:
        n_sr = max(1, int(alpha_sr * num_words))
        for _ in range(num_per_technique):
            augmented_sentences.append(" ".join(synonym_replacement(words, n_sr)))

    if alpha_ri > 0:
        n_ri = max(1, int(alpha_ri * num_words))
        for _ in range(num_per_technique):
            augmented_sentences.append(" ".join(random_insertion(words, n_ri)))

    if alpha_rs > 0:
        n_rs = max(1, int(alpha_rs * num_words))
        for _ in range(num_per_technique):
            augmented_sentences.append(" ".join(random_swap(words, n_rs)))

    if p_rd > 0:
        for _ in range(num_per_technique):
            augmented_sentences.append(" ".join(random_deletion(words, p_rd)))

    augmented_sentences = [get_only_chars(text) for text in augmented_sentences]
    augmented_sentences = [text for text in augmented_sentences if text]
    random.shuffle(augmented_sentences)
    augmented_sentences = augmented_sentences[:num_aug]

    # Kalimat asli ikut dikembalikan; notebook mengambil hasil sintetisnya.
    augmented_sentences.append(cleaned_sentence)
    return augmented_sentences
