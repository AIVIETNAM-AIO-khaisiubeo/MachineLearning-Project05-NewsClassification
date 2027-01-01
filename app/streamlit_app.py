"""The user interface: paste a post, see its group and the words that decided it.

Run from the repository root:

    streamlit run app/streamlit_app.py

At the top are the two settings, below them two columns. Left: the post. Right: the
prediction, the top 3 groups and the post with its influential words highlighted. The app
only shows results; the work is done in newsclf.predict and newsclf.explain_lime.
"""

import html
import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

try:
    import lzma  # noqa: F401
except ImportError:  # some Python installations lack it; sentence-transformers imports it but does not need it
    sys.modules["lzma"] = MagicMock()

import pandas as pd
import streamlit as st

from highlight import clear_weights, highlight_html
from newsclf.clean import MIN_WORDS, normalise_whitespace, remove_noise_lines, replace_addresses
from newsclf.model_io import DISPLAY_NAMES, list_models, load_model
from newsclf.predict import predict_post

BEST_MODEL = "tfidf_linsvm"  # best test scores on both tasks, so it is selected at the start

# Copies of the post that LIME makes. MiniLM is much slower, so it gets fewer.
LIME_COPIES = {"tfidf": 1000, "embed": 300}

GROUP_NAMES = {
    "alt.atheism": "Atheism",
    "comp.graphics": "Computer graphics",
    "comp.os.ms-windows.misc": "Microsoft Windows",
    "comp.sys.ibm.pc.hardware": "PC hardware",
    "comp.sys.mac.hardware": "Mac hardware",
    "comp.windows.x": "X Window System",
    "misc.forsale": "Items for sale",
    "rec.autos": "Cars",
    "rec.motorcycles": "Motorcycles",
    "rec.sport.baseball": "Baseball",
    "rec.sport.hockey": "Ice hockey",
    "sci.crypt": "Cryptography",
    "sci.electronics": "Electronics",
    "sci.med": "Medicine",
    "sci.space": "Space",
    "soc.religion.christian": "Christianity",
    "talk.politics.guns": "Gun politics",
    "talk.politics.mideast": "Middle East politics",
    "talk.politics.misc": "Politics, other topics",
    "talk.religion.misc": "Religion, other topics",
    "comp": "Computers",
    "forsale": "Items for sale",
    "politics": "Politics",
    "recreation": "Sports and vehicles",
    "religion": "Religion",
    "science": "Science",
}

EXAMPLES = {
    "Graphics": "I'm writing a small OpenGL viewer and the polygons flicker when I rotate the model. "
                "Is this a z-buffer problem? The same image looks fine when I render it to a TIFF file.",
    "Hockey": "Did anyone watch the playoff game last night? The goalie stopped 38 shots and they still "
              "lost in overtime. The power play has been terrible since the trade.",
    "PC hardware": "My second hard drive is not recognised after I moved the jumper to slave. The controller "
                   "is SCSI and the BIOS only shows one disk. Do I need a new cable or a different card?",
    "Space": "The probe will use the gravity of Venus to reach its final orbit. Does anyone know the launch "
             "date and how much fuel it saves compared with a direct flight?",
}


# ---------------------------------------------------------------------------
# Work behind the page
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=200)
def influential_words(text: str, model_key: str, number_of_classes: int, label: str) -> list[tuple[str, float]]:
    """The words with their LIME weights. Cached, so the same post is explained only once."""
    from newsclf.explain_lime import explain  # needs lime, from requirements-dl.txt

    copies = LIME_COPIES[model_key.split("_")[0]]
    return explain(text, model_key, number_of_classes, label=label, num_samples=copies)


def count_words_read(model, text: str) -> int:
    """How many words the model reads: TF-IDF reads all of them, MiniLM stops after 256 tokens."""
    if "embed" in model.named_steps:
        from newsclf.explain_lime import cut_to_encoder_limit

        text = cut_to_encoder_limit(text.lower(), model.named_steps["embed"]._encoder)
    return len(re.findall(r"\w+", text))


def use_example(name: str) -> None:
    """Put an example into the text box and classify it."""
    st.session_state.draft = st.session_state.post = EXAMPLES[name]


# ---------------------------------------------------------------------------
# Settings and post
# ---------------------------------------------------------------------------
def show_settings(models: pd.DataFrame) -> tuple[str, int]:
    """The two choices at the top of the page. Returns the model key and the number of classes."""
    model_column, groups_column = st.columns([5, 7], gap="large")
    with groups_column:
        number_of_classes = st.radio(
            "Groups to choose from",
            [20, 6],
            format_func={20: "20 newsgroups", 6: "6 topic groups"}.get,
            horizontal=True,
        )

    saved = models[models["number_of_classes"] == number_of_classes].set_index("model_key")
    options = [key for key in DISPLAY_NAMES if key in saved.index]
    if not options:
        st.error(f"There is no trained model for {number_of_classes} groups yet. "
                 "Run: python scripts/train_classical.py")
        st.stop()

    with model_column:
        model_key = st.selectbox(
            "Model",
            options,
            index=options.index(BEST_MODEL) if BEST_MODEL in options else 0,
            format_func=DISPLAY_NAMES.get,
        )
        notes = []
        scores = saved.loc[model_key]
        if pd.notna(scores["test_accuracy"]):
            notes.append(f"Correct on {scores['test_accuracy']:.1%} of the test posts "
                         f"(macro-F1 {scores['test_macro_f1']:.3f}).")
        missing = [name for key, name in DISPLAY_NAMES.items() if key not in options]
        if missing:
            notes.append(f"Not trained yet: {', '.join(missing)}.")
        st.caption(" ".join(notes))
    return model_key, number_of_classes


def show_input() -> None:
    """The text box, the button and the examples. The post to classify goes to st.session_state.post."""
    st.subheader("Post")
    # inside a form, the page waits for the button instead of reacting while the user types
    with st.form("post_form", border=False):
        st.text_area("Post", key="draft", height=260, placeholder="Paste the text of a forum post here.",
                     label_visibility="collapsed")
        if st.form_submit_button("Classify post", type="primary"):
            st.session_state.post = st.session_state.draft
            if not st.session_state.draft.strip():
                st.warning("The box is empty. Paste a post or pick an example.")

    st.caption("Or try an example:")
    with st.container(horizontal=True, gap="small"):
        for name in EXAMPLES:
            st.button(name, on_click=use_example, args=[name])


# ---------------------------------------------------------------------------
# Right column: prediction and influential words
# ---------------------------------------------------------------------------
def show_prediction(result: dict) -> None:
    """The predicted group with its confidence, then the top 3 as bars."""
    label = html.escape(result["label"])
    st.html(
        f'<div class="prediction">'
        f'<div><div class="group">{label}</div><div class="muted">{GROUP_NAMES.get(label, "")}</div></div>'
        f'<div><div class="confidence">{result["confidence"]:.1%}</div><div class="muted">confidence</div></div>'
        f"</div>"
    )

    rows = []
    for rank, (group, probability) in enumerate(result["top"]):
        first = " first" if rank == 0 else ""
        rows.append(
            f'<div class="name">{html.escape(group)}<br><span class="muted">{GROUP_NAMES.get(group, "")}</span></div>'
            f'<div class="track"><div class="bar{first}" style="width: {probability:.1%}"></div></div>'
            f'<div class="percent">{probability:.1%}</div>'
        )
    st.html(f'<div class="top3">{"".join(rows)}</div>')

    note = st.empty()  # created for every model, so the note disappears at once after a change
    if "softmax" in result["probability_source"]:
        note.caption("Linear SVM gives scores, not probabilities. The scores are rescaled to add up to 100%, "
                     "so the percentages are low even for clear posts. Use them to compare the groups.")
    if result["words"] < MIN_WORDS:
        st.warning(f"This post has fewer than {MIN_WORDS} words. The models never saw posts this short.")


def show_words(post: str, result: dict) -> None:
    """Explain the prediction, then show the post with its influential words highlighted."""
    st.subheader("Words that decided it")
    area = st.empty()
    try:
        with area, st.spinner("Looking for the influential words"):
            weights = clear_weights(influential_words(
                result["cleaned_text"], result["model_key"], result["number_of_classes"], result["label"]))
            words_read = count_words_read(
                load_model(result["model_key"], result["number_of_classes"]), result["cleaned_text"])
    except ImportError:
        area.info("The highlighting needs the package lime. Run: pip install -r requirements-dl.txt")
        return
    except ValueError as error:  # a post with only punctuation
        area.info(str(error))
        return

    with area.container():
        show_summary(weights, result["label"])
        # same words as in cleaned_text, but with the line breaks of the original post
        shown = replace_addresses(remove_noise_lines(post)).strip()
        st.html(highlight_html(shown, weights, words_read))

        if words_read < len(re.findall(r"\w+", shown)):
            st.caption("MiniLM reads only the first 256 tokens of a post. The grey part had no influence.")
        if normalise_whitespace(post) != result["cleaned_text"]:
            st.caption("Shown as the model sees it: quoted lines and separators are removed, "
                       "e-mail and web addresses are replaced.")
        if weights:
            show_weights(weights, result)


def show_summary(weights: list[tuple[str, float]], label: str) -> None:
    """The words for and against the group. This is also the legend of the colours."""
    if not weights:
        st.info("No single word had a clear influence. Either the model does not know the words, for example "
                "modern product names, or the post is so long that no word stands out.")
        return
    lines = []
    for side, title in [("for", f"For {label}"), ("against", "Against it")]:
        words = [word for word, weight in weights if (weight > 0) == (side == "for")]
        if words:
            lines.append(f'<div><mark class="{side} medium">{html.escape(title)}</mark></div>'
                         f'<div>{html.escape(", ".join(words))}</div>')
    st.html(f'<div class="summary">{"".join(lines)}</div>')


def show_weights(weights: list[tuple[str, float]], result: dict) -> None:
    """The numbers behind the colours, closed until the user opens them."""
    copies = LIME_COPIES[result["model_key"].split("_")[0]]
    with st.expander("Exact weights"):
        st.write(f"LIME deletes random words from {copies:,} copies of the post and watches the probability "
                 f"of {result['label']}. A weight of +0.10 means: with this word, it is about 10 points higher.")
        table = pd.DataFrame(weights, columns=["Word", "Weight"])
        table["Effect"] = ["for" if weight > 0 else "against" for weight in table["Weight"]]
        st.dataframe(table, hide_index=True,
                     column_config={"Weight": st.column_config.NumberColumn(format="%+.3f")})


def show_result(post: str, model_key: str, number_of_classes: int) -> None:
    st.subheader("Prediction")
    try:
        with st.spinner("Classifying the post"):
            result = predict_post(post, model_key, number_of_classes)
    except ImportError:
        st.error("This model needs the deep learning packages. Run: pip install -r requirements-dl.txt")
        return
    except ValueError:
        st.warning("Nothing is left of this post after cleaning. Quoted lines (>) and separator lines are "
                   "removed, so paste a post with some text of its own.")
        return
    # one container per section, so a warning in the first one does not move the second one;
    # Streamlit would leave the old words on the page while it computes the new ones
    with st.container():
        show_prediction(result)
    with st.container():
        show_words(post, result)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Newsgroup classifier", page_icon=":material/forum:", layout="wide")
st.html(Path(__file__).with_name("style.css"))
st.session_state.setdefault("post", "")

st.title("Newsgroup classifier")
st.write("Paste a forum post to see which discussion group it belongs to and which words decided it. "
         "The models learned from Usenet posts of the 1990s.")

model_key, number_of_classes = show_settings(list_models())
st.divider()

left, right = st.columns([5, 7], gap="large")
with left:
    show_input()
with right:
    if st.session_state.post.strip():
        show_result(st.session_state.post, model_key, number_of_classes)
    else:
        st.subheader("Prediction")
        st.write("The predicted group, the three most likely groups and the highlighted post appear here.")
