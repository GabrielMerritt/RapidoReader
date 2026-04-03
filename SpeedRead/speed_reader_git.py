import streamlit as st
import time
import re
import random
import unicodedata
import json
import os
from datetime import date
import requests

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Reading, but más Rápido", layout="wide")

# ── Persistence file (survives app restarts) ──────────────────────────────────
VOCAB_FILE = "vocab.json"

TEXTS_FILE = "saved_texts.json"

def load_texts() -> dict:
    if os.path.exists(TEXTS_FILE):
        try:
            with open(TEXTS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"groups": {"Favorites": []}}

def save_texts(data: dict):
    with open(TEXTS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def load_vocab() -> dict:
    if os.path.exists(VOCAB_FILE):
        try:
            with open(VOCAB_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"practice": {}, "mastered": {}}

def save_vocab(data: dict):
    with open(VOCAB_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# ── Session-state defaults ────────────────────────────────────────────────────
DEFAULTS = {
    "paused":              True,
    "translate":           False,
    "wpm":                 500,
    "chunk_size":          1,
    "sentence_rhythm":     False,
    "speed_variation":     False,
    "started":             False,
    "current_chunk":       0,
    "word_list":           [],
    "chunks":              [],
    "text":                "",
    "show_prefs":          False,
    "deepl_api_key":       "",
    "target_lang":         "EN-US",
    "tmp_target_lang":     "EN-US",
    "translation_cache":   {},
    "tmp_wpm":             500,
    "tmp_chunk_size":      1,
    "tmp_sentence_rhythm": False,
    "tmp_speed_variation": False,
    "vocab":               None,
    "practice_session":    None,
    "practice_idx":        0,
    "practice_feedback":   None,
    "session_correct":     {},
    "native_mode":         False,
    "saved_texts":         None,
    "show_save_dialog":    False,
    "selected_group":      None,
    "selected_title":      None,
    "last_scraped_url":    "",
}

for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

if st.session_state.vocab is None:
    st.session_state.vocab = load_vocab()

if st.session_state.saved_texts is None:
    st.session_state.saved_texts = load_texts()

if not st.session_state.deepl_api_key:
    try:
        st.session_state.deepl_api_key = st.secrets.get("DEEPL_API_KEY", "")
    except Exception:
        pass

# ── DeepL language map ────────────────────────────────────────────────────────
DEEPL_LANGUAGES = {
    "English (US)":    "EN-US",
    "English (UK)":    "EN-GB",
    "Spanish":         "ES",
    "French":          "FR",
    "German":          "DE",
    "Italian":         "IT",
    "Portuguese (BR)": "PT-BR",
    "Portuguese (EU)": "PT-PT",
    "Dutch":           "NL",
    "Polish":          "PL",
    "Russian":         "RU",
    "Japanese":        "JA",
    "Chinese (simp.)": "ZH",
    "Korean":          "KO",
    "Turkish":         "TR",
    "Swedish":         "SV",
    "Danish":          "DA",
    "Finnish":         "FI",
    "Greek":           "EL",
    "Czech":           "CS",
    "Romanian":        "RO",
    "Hungarian":       "HU",
    "Indonesian":      "ID",
    "Ukrainian":       "UK",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def strip_accents(s: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    ).lower().strip()

def is_sentence_end(word: str) -> bool:
    return bool(re.search(r'[.!?][\'"»)]*$', word))

def sentence_aware_chunk_list(word_list: list, chunk_size: int) -> list:
    chunks, current = [], []
    for word in word_list:
        current.append(word)
        # Flush if we hit a sentence end OR we've reached chunk_size
        if is_sentence_end(word) or len(current) >= chunk_size:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks

def time_per_frame(chunk: list, base_wpm: int, speed_variation: bool) -> float:
    n = len(chunk)
    base = (n / base_wpm) * 60.0
    if speed_variation:
        avg_len = sum(len(w) for w in chunk) / max(n, 1)
        factor = max(0.5, min(2.0, 1.0 + (avg_len - 5) * 0.06))
        base *= factor
    return base

def pause_after_chunk(chunk: list, base: float, sentence_rhythm: bool) -> float:
    if not sentence_rhythm:
        return base
    last = chunk[-1] if chunk else ""
    if re.search(r'[.!?]$', last):
        return base * 1.8
    if re.search(r'[,;:]$', last):
        return base * 1.3
    return base

def deepl_translate(text: str, target_lang: str, api_key: str) -> str:
    cache_key = f"{text}|{target_lang}"
    if cache_key in st.session_state.translation_cache:
        return st.session_state.translation_cache[cache_key]
    base_url = (
        "https://api-free.deepl.com/v2/translate"
        if api_key.endswith(":fx")
        else "https://api.deepl.com/v2/translate"
    )
    try:
        resp = requests.post(
            base_url,
            headers={"Authorization": f"DeepL-Auth-Key {api_key}"},
            json={"text": [text], "target_lang": target_lang},
            timeout=5,
        )
        resp.raise_for_status()
        result = resp.json()["translations"][0]["text"]
        st.session_state.translation_cache[cache_key] = result
        return result
    except requests.exceptions.HTTPError:
        code = resp.status_code
        return "❌ Invalid API key." if code == 403 else f"❌ DeepL error {code}"
    except Exception as e:
        return f"❌ Connection error: {e}"

def translate_full_text(text: str, target_lang: str, api_key: str) -> str:
    """Translate the entire text in one API call for best context."""
    base_url = (
        "https://api-free.deepl.com/v2/translate"
        if api_key.endswith(":fx")
        else "https://api.deepl.com/v2/translate"
    )
    try:
        resp = requests.post(
            base_url,
            headers={"Authorization": f"DeepL-Auth-Key {api_key}"},
            json={"text": [text], "target_lang": target_lang},
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["translations"][0]["text"]
    except requests.exceptions.HTTPError:
        code = resp.status_code
        return None
    except Exception:
        return None

def reset_app():
    preserve = {"vocab", "practice_session", "practice_idx",
                "practice_feedback", "session_correct",
                "deepl_api_key", "translation_cache",
                "target_lang", "tmp_target_lang",
                "wpm", "chunk_size", "sentence_rhythm",
                "speed_variation", "tmp_wpm", "tmp_chunk_size",
                "tmp_sentence_rhythm", "tmp_speed_variation",
                "text"}
    for key, val in DEFAULTS.items():
        if key not in preserve:
            st.session_state[key] = val

def start_reading():
    raw = st.session_state.text.strip()
    if not raw:
        st.session_state["start_error"] = True
        return
    st.session_state["start_error"] = False
    st.session_state.word_list = raw.split()
    st.session_state.chunks = sentence_aware_chunk_list(
        st.session_state.word_list, st.session_state.chunk_size)
    st.session_state.current_chunk = 0
    st.session_state.started = True
    st.session_state.paused = True

def start_reading_native():
    raw = st.session_state.text.strip()
    if not raw:
        st.session_state["start_error"] = True
        return
    if not st.session_state.deepl_api_key:
        st.session_state["start_error"] = True
        return
    with st.spinner("Translating full text… this may take a moment."):
        translated = translate_full_text(
            raw,
            st.session_state.target_lang,
            st.session_state.deepl_api_key,
        )
    if not translated:
        st.session_state["start_error"] = True
        return
    st.session_state["start_error"] = False
    st.session_state.word_list = translated.split()
    st.session_state.chunks = sentence_aware_chunk_list(
        st.session_state.word_list, st.session_state.chunk_size)
    st.session_state.current_chunk = 0
    st.session_state.started = True
    st.session_state.paused = True
    st.session_state.native_mode = True

def open_prefs():
    st.session_state.tmp_wpm             = st.session_state.wpm
    st.session_state.tmp_chunk_size      = st.session_state.chunk_size
    st.session_state.tmp_sentence_rhythm = st.session_state.sentence_rhythm
    st.session_state.tmp_speed_variation = st.session_state.speed_variation
    st.session_state.tmp_target_lang     = st.session_state.target_lang
    st.session_state.show_prefs          = True

def save_prefs():
    st.session_state.wpm             = st.session_state.tmp_wpm
    st.session_state.chunk_size      = st.session_state.tmp_chunk_size
    st.session_state.sentence_rhythm = st.session_state.tmp_sentence_rhythm
    st.session_state.speed_variation = st.session_state.tmp_speed_variation
    st.session_state.target_lang     = st.session_state.tmp_target_lang
    st.session_state.show_prefs      = False
    if st.session_state.started and st.session_state.word_list:
        st.session_state.chunks = sentence_aware_chunk_list(
            st.session_state.word_list, st.session_state.chunk_size)
        ratio = st.session_state.current_chunk / max(len(st.session_state.chunks), 1)
        st.session_state.current_chunk = int(ratio * len(st.session_state.chunks))

# ── Vocab helpers ─────────────────────────────────────────────────────────────

def add_to_practice(foreign: str, native: str):
    vocab = st.session_state.vocab
    key = foreign.lower()
    if key not in vocab["practice"] and key not in vocab["mastered"]:
        vocab["practice"][key] = {
            "foreign":        foreign,
            "native":         native,
            "n":              3,
            "status":         "new",
            "last_decreased": None,
        }
        save_vocab(vocab)

def record_correct(foreign_key: str):
    vocab = st.session_state.vocab
    entry = vocab["practice"].get(foreign_key)
    if not entry:
        return
    today = date.today().isoformat()
    entry["status"] = "getting_there"
    if entry.get("last_decreased") != today:
        entry["n"] -= 1
        entry["last_decreased"] = today
    if entry["n"] <= 0:
        vocab["mastered"][foreign_key] = entry
        del vocab["practice"][foreign_key]
    save_vocab(vocab)

def record_wrong(foreign_key: str):
    vocab = st.session_state.vocab
    entry = vocab["practice"].get(foreign_key)
    if not entry:
        return
    entry["n"] += 1
    entry["status"] = "new"
    save_vocab(vocab)

def build_practice_session() -> list:
    vocab = st.session_state.vocab
    words = list(vocab["practice"].keys())
    cards = [(w, "f2n") for w in words] + [(w, "n2f") for w in words]
    random.shuffle(cards)
    # Enforce no consecutive duplicate word
    for _ in range(2000):
        bad = next((i for i in range(1, len(cards))
                    if cards[i][0] == cards[i-1][0]), None)
        if bad is None:
            break
        swap = random.randint(0, len(cards) - 1)
        cards[bad], cards[swap] = cards[swap], cards[bad]
    return cards

# ── Sidebar nav ───────────────────────────────────────────────────────────────
page = st.sidebar.radio("📚 Navigation", ["Reader", "Practice", "Mastered", "Saved Texts"])

# ══════════════════════════════════════════════════════════════════════════════
# READER
# ══════════════════════════════════════════════════════════════════════════════
if page == "Reader":

    # Handle navigation from Saved Texts "Speed It"
    if st.session_state.get("_nav_to_reader"):
        st.session_state["_nav_to_reader"] = False
        reset_app()
        st.rerun()

    st.title("Reading, but más Rápido 🚀")
    st.header("Upload a text in a foreign language to the text box. "
              "Let's see if we can't download that language into your brain.")

    @st.dialog("⚙️ Preferences")
    def prefs_dialog():
        st.session_state.tmp_wpm = st.number_input(
            "Words per minute", min_value=1, max_value=25_000, step=1,
            value=st.session_state.tmp_wpm, key="_dlg_wpm")
        st.session_state.tmp_chunk_size = st.number_input(
            "Chunk size (max words per chunk)", min_value=1, max_value=10,
            step=1, value=st.session_state.tmp_chunk_size, key="_dlg_chunk")
        st.session_state.tmp_sentence_rhythm = st.checkbox(
            "Slight pause after commas and periods",
            value=st.session_state.tmp_sentence_rhythm, key="_dlg_rhythm")
        st.session_state.tmp_speed_variation = st.checkbox(
            "Slow down for longer words, speed up for shorter ones",
            value=st.session_state.tmp_speed_variation, key="_dlg_variation")
        st.divider()
        st.markdown("**🌐 Translation**")
        lang_labels = list(DEEPL_LANGUAGES.keys())
        cur = next((k for k, v in DEEPL_LANGUAGES.items()
                    if v == st.session_state.tmp_target_lang), "English (US)")
        chosen = st.selectbox("Translate into", lang_labels,
                              index=lang_labels.index(cur), key="_dlg_lang")
        st.session_state.tmp_target_lang = DEEPL_LANGUAGES[chosen]
        st.divider()
        if st.button("💾 Save", use_container_width=True):
            save_prefs()
            st.rerun()

    if st.session_state.show_prefs:
        prefs_dialog()

    @st.dialog("💾 Save Text")
    def save_text_dialog():
        texts = st.session_state.saved_texts
        groups = list(texts["groups"].keys())
        title = st.text_input("Give this text a title:", key="_save_title")
        chosen_group = st.selectbox("Save to group:", groups, key="_save_group")
        st.divider()
        st.markdown("**Create a new group:**")
        new_group_name = st.text_input("New group name:", key="_new_group_name")
        if st.button("➕ Add Group", use_container_width=True):
            ng = new_group_name.strip()
            if ng and ng not in texts["groups"]:
                texts["groups"][ng] = []
                save_texts(texts)
                st.session_state.saved_texts = load_texts()
            st.rerun()
        st.divider()
        if st.button("💾 Save", type="primary", use_container_width=True):
            t = title.strip()
            if t:
                texts["groups"][chosen_group].append({
                    "title": t,
                    "text":  st.session_state.text,
                })
                save_texts(texts)
                st.session_state.saved_texts = load_texts()
                st.session_state.show_save_dialog = False
                st.rerun()
            else:
                st.warning("Please enter a title.")

    if st.session_state.show_save_dialog:
        save_text_dialog()

    # Pre-start
    if not st.session_state.started:

        typed = st.text_area(
            "What would you like to read?",
            value=st.session_state.text, height=200, key="text_input_area")
        if typed != st.session_state.text:
            st.session_state.text = typed
        if st.session_state.get("start_error"):
            st.warning("⚠️ Please enter a text you would like to read.")
        col_prefs, col_begin, col_native, col_save = st.columns([1, 2, 2, 1])
        with col_prefs:
            if st.button("⚙️ Preferences", use_container_width=True):
                open_prefs(); st.rerun()
        with col_begin:
            if st.button("▶ Begin", type="primary", use_container_width=True):
                start_reading(); st.rerun()
        with col_native:
            if st.button("🌐 Read in Native Language First",
                         use_container_width=True):
                start_reading_native(); st.rerun()
        with col_save:
            if st.button("💾 Save Text", use_container_width=True):
                st.session_state.show_save_dialog = True
                st.rerun()

    # Reading
    else:
        chunks       = st.session_state.chunks
        total_chunks = len(chunks)
        idx          = st.session_state.current_chunk
        done         = idx >= total_chunks

        display_chunk = chunks[min(idx, total_chunks - 1)] if chunks else []
        display_text  = " ".join(display_chunk) if display_chunk else ""

        st.markdown(
            f"""<div style="display:flex;align-items:center;justify-content:center;
                min-height:140px;border-radius:12px;
                background:var(--secondary-background-color);
                padding:1.5rem 2rem;margin-bottom:1rem;">
              <span style="font-size:2.4rem;font-weight:700;
                           letter-spacing:0.04em;text-align:center;">
                {display_text if not done else "✅ Done!"}
              </span></div>""",
            unsafe_allow_html=True,
        )

        if st.session_state.native_mode:
            st.info("🌐 Reading in native language mode")

        st.progress(min(idx / max(total_chunks, 1), 1.0),
                    text=f"Chunk {min(idx+1, total_chunks)} / {total_chunks}")

        if done or st.session_state.paused:
            col1, col2, col3, col4, col5 = st.columns(5)
            with col1:
                if st.button("🔄 New Text", use_container_width=True):
                    reset_app(); st.rerun()
            with col2:
                if st.button("⚙️ Preferences", use_container_width=True):
                    open_prefs(); st.rerun()
            with col3:
                if not done:
                    if st.button("🚀 GO!", type="primary", use_container_width=True):
                        st.session_state.paused = False; st.rerun()
            with col4:
                if st.button("⏮ Restart", use_container_width=True):
                    st.session_state.current_chunk = 0
                    st.session_state.paused = True; st.rerun()
            with col5:
                if st.session_state.native_mode:
                    if st.button("🔥 Let's Kick it Up", use_container_width=True,
                                 type="primary"):
                        raw = st.session_state.text.strip()
                        st.session_state.word_list = raw.split()
                        st.session_state.chunks = sentence_aware_chunk_list(
                            st.session_state.word_list, st.session_state.chunk_size)
                        st.session_state.current_chunk = 0
                        st.session_state.native_mode = False
                        st.session_state.paused = True
                        st.rerun()
                else:
                    if st.button("🌐 Translate", use_container_width=True,
                                 type="secondary"):
                        st.session_state.translate = not st.session_state.translate
                        st.rerun()

            # Translate panel — word-by-word buttons
            if st.session_state.translate and not done:
                st.divider()
                if not st.session_state.deepl_api_key:
                    st.warning("No DeepL API key found.")
                else:
                    st.markdown("**Click a word to save its translation to Practice:**")
                    num_words = len(display_chunk)
                    cols = st.columns(num_words)
                    for i, word in enumerate(display_chunk):
                        clean = re.sub(r"[^\w]", "", word, flags=re.UNICODE)
                        with cols[i]:
                            if st.button(word, key=f"wb_{idx}_{i}",
                                         use_container_width=True):
                                t = deepl_translate(
                                    clean, st.session_state.target_lang,
                                    st.session_state.deepl_api_key)
                                add_to_practice(clean, t)
                                st.session_state[f"wt_{idx}_{i}"] = t
                                st.session_state.vocab = load_vocab()
                    for i, word in enumerate(display_chunk):
                        if st.session_state.get(f"wt_{idx}_{i}"):
                            clean = re.sub(r"[^\w]", "", word, flags=re.UNICODE)
                            st.success(
                                f"**{clean}** → {st.session_state[f'wt_{idx}_{i}']}  "
                                f"_(added to Practice)_")

            # Step controls
            st.divider()
            col_back, col_fwd = st.columns(2)
            with col_back:
                if st.button("⏪ Previous chunk", use_container_width=True,
                             disabled=idx == 0):
                    st.session_state.current_chunk = max(0, idx - 1); st.rerun()
            with col_fwd:
                if st.button("Next chunk ⏩", use_container_width=True,
                             disabled=idx >= total_chunks - 1):
                    st.session_state.current_chunk = min(total_chunks-1, idx+1)
                    st.rerun()

        else:
            if st.button("⏸ Pause", use_container_width=True, type="primary"):
                st.session_state.paused = True; st.rerun()

            cw    = chunks[idx] if idx < total_chunks else [""]
            delay = pause_after_chunk(
                cw, time_per_frame(cw, st.session_state.wpm,
                                   st.session_state.speed_variation),
                st.session_state.sentence_rhythm)
            time.sleep(delay)

            if idx + 1 < total_chunks:
                st.session_state.current_chunk += 1
            else:
                st.session_state.current_chunk = total_chunks
                st.session_state.paused = True
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# PRACTICE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Practice":
    st.title("📝 Practice")

    vocab    = st.session_state.vocab
    practice = vocab.get("practice", {})

    if not practice:
        st.info("No words yet — read a text and click words to translate them.")
    else:
        st.markdown("### Flashcard session")

        if st.session_state.practice_session is None:
            st.markdown("### Your words")
            for key, entry in list(practice.items()):
                is_gt  = entry["status"] == "getting_there"
                prefix = "🟢 " if is_gt else "⚪ "
                with st.expander(f"{prefix}{entry['foreign']}"):
                    st.markdown(f"**Translation:** {entry['native']}")
            st.divider()
            if st.button("🎴 Practice", type="primary", use_container_width=True):
                st.session_state.practice_session = build_practice_session()
                st.session_state.practice_idx     = 0
                st.session_state.practice_feedback = None
                st.session_state.session_correct  = {}
                st.rerun()
        else:
            session = st.session_state.practice_session
            idx     = st.session_state.practice_idx

            if idx >= len(session):
                st.success("🎉 Session complete!")
                st.markdown("### Your words")
                for key, entry in list(practice.items()):
                    is_gt  = entry["status"] == "getting_there"
                    prefix = "🟢 " if is_gt else "⚪ "
                    with st.expander(f"{prefix}{entry['foreign']}"):
                        st.markdown(f"**Translation:** {entry['native']}")
                st.divider()
                if st.button("🔁 New session", use_container_width=True):
                    st.session_state.practice_session = None
                    st.session_state.session_correct  = {}
                    st.rerun()
            else:
                word_key, direction = session[idx]

                # Reload vocab in case words were mastered during session
                current_vocab = load_vocab()
                entry = current_vocab["practice"].get(word_key)
                if not entry:
                    st.session_state.practice_idx += 1
                    st.rerun()

                foreign = entry["foreign"]
                native  = entry["native"]
                prompt  = foreign if direction == "f2n" else native
                answer  = native  if direction == "f2n" else foreign
                hint    = "Type the translation in your language" \
                          if direction == "f2n" \
                          else "Type the word in the foreign language"

                st.markdown(
                    f"""<div style="display:flex;align-items:center;
                        justify-content:center;min-height:100px;
                        border-radius:12px;
                        background:var(--secondary-background-color);
                        padding:1.5rem 2rem;margin-bottom:1rem;">
                      <span style="font-size:2rem;font-weight:700;">
                        {prompt}
                      </span></div>""",
                    unsafe_allow_html=True,
                )

                feedback = st.session_state.practice_feedback

                if feedback is None:
                    user_input = st.text_input(hint, key=f"pa_{idx}")
                    if st.button("✅ Submit", type="primary",
                                 use_container_width=True):
                        correct = strip_accents(user_input) == strip_accents(answer)
                        if correct:
                            sc = st.session_state.session_correct
                            if word_key not in sc:
                                sc[word_key] = set()
                            sc[word_key].add(direction)
                            st.session_state.practice_feedback = "correct"
                            if {"f2n", "n2f"}.issubset(sc[word_key]):
                                record_correct(word_key)
                                st.session_state.vocab = load_vocab()
                        else:
                            st.session_state.practice_feedback = "wrong"
                            record_wrong(word_key)
                            st.session_state.vocab = load_vocab()
                        st.rerun()

                elif feedback == "correct":
                    st.success(f"✅ Correct!  **{prompt}** = {answer}")
                    if st.button("➡️ Next", use_container_width=True):
                        st.session_state.practice_idx     += 1
                        st.session_state.practice_feedback = None
                        st.rerun()

                elif feedback == "wrong":
                    updated = load_vocab()
                    new_n   = updated["practice"].get(word_key, {}).get("n", "?")
                    st.error(f"❌ Not quite.  **{prompt}** = **{answer}**  "
                             f"(n increased to {new_n})")
                    if st.button("➡️ Next", use_container_width=True):
                        st.session_state.practice_idx     += 1
                        st.session_state.practice_feedback = None
                        st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# MASTERED
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Mastered":
    st.title("🏆 Mastered")
    mastered = st.session_state.vocab.get("mastered", {})
    if not mastered:
        st.info("No mastered words yet — keep practicing!")
    else:
        st.markdown(f"You have mastered **{len(mastered)}** word(s):")
        for key, entry in mastered.items():
            with st.expander(f"✅ {entry['foreign']}"):
                st.markdown(f"**Translation:** {entry['native']}")

# ══════════════════════════════════════════════════════════════════════════════
# SAVED TEXTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Saved Texts":
    st.title("📖 Saved Texts")

    texts = st.session_state.saved_texts
    groups = texts.get("groups", {})

    if not any(groups.values()):
        st.info("No saved texts yet — paste a text on the Reader page and press 💾 Save Text.")
    else:
        for group_name, entries in groups.items():
            with st.expander(f"📁 {group_name}  ({len(entries)} text{'s' if len(entries) != 1 else ''})"):
                if not entries:
                    st.caption("No texts in this group yet.")
                else:
                    for i, entry in enumerate(entries):
                        st.markdown(f"**{entry['title']}**")
                        col_read, col_speed, col_del = st.columns([2, 2, 1])
                        with col_read:
                            if st.button("📖 Read Normally",
                                         key=f"read_{group_name}_{i}",
                                         use_container_width=True):
                                st.session_state.selected_group = group_name
                                st.session_state.selected_title = entry["title"]
                                st.rerun()
                        with col_speed:
                            if st.button("🚀 Speed It",
                                         key=f"speed_{group_name}_{i}",
                                         use_container_width=True,
                                         type="primary"):
                                st.session_state.text = entry["text"]
                                st.session_state.selected_group = None
                                st.session_state.selected_title = None
                                # Navigate to Reader and auto-populate
                                st.query_params["page"] = "Reader"
                                st.session_state["_nav_to_reader"] = True
                                st.rerun()
                        with col_del:
                            if st.button("🗑️", key=f"del_{group_name}_{i}",
                                         use_container_width=True):
                                texts["groups"][group_name].pop(i)
                                save_texts(texts)
                                st.session_state.saved_texts = load_texts()
                                st.rerun()

                        # Read Normally inline display
                        if (st.session_state.selected_group == group_name
                                and st.session_state.selected_title == entry["title"]):
                            st.divider()
                            st.markdown(entry["text"])
                            st.divider()

                        st.markdown("---")