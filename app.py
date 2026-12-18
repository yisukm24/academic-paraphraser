import re
import streamlit as st
import torch
from transformers import AutoTokenizer, M2M100ForConditionalGeneration

st.set_page_config(
    page_title="Academic Text Restructurer",
    layout="wide",
)


@st.cache_resource
def load_model():
    model_name = model_name = "facebook/nllb-200-distilled-600M"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = M2M100ForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.float32
    )
    return tokenizer, model


def translate_chunk(text, src_lang, tgt_lang, tokenizer, model):
    tokenizer.src_lang = src_lang
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=1024
    )
    with torch.no_grad():
        generated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt_lang),
            max_length=1024,
            num_beams=2,
            no_repeat_ngram_size=3,
        )
    return tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]


def polish_academic_formatting(text):
    text = re.sub(r"\s+([.,;:?!])", r"\1", text)
    text = re.sub(r"([.,;:?!])([^\s\d\"”\)])", r"\1 \2", text)
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"(\w+)-\s+(\w+)", r"\1\2", text)
    return text.strip()


def process_paragraphs(full_text, source_language, mode, tokenizer, model):
    paragraphs = [p.strip() for p in full_text.split("\n") if p.strip()]
    results = []

    progress_bar = st.progress(0)
    total = len(paragraphs)

    for i, paragraph in enumerate(paragraphs):
        if source_language == "Spanish":
            if mode == "Conservative (2-step)":
                step1 = translate_chunk(
                    paragraph, "spa_Latn", "eng_Latn", tokenizer, model
                )
                final = translate_chunk(
                    step1, "eng_Latn", "spa_Latn", tokenizer, model
                )
            else:
                step1 = translate_chunk(
                    paragraph, "spa_Latn", "deu_Latn", tokenizer, model
                )
                step2 = translate_chunk(
                    step1, "deu_Latn", "eng_Latn", tokenizer, model
                )
                final = translate_chunk(
                    step2, "eng_Latn", "spa_Latn", tokenizer, model
                )
        else:
            if mode == "Conservative (2-step)":
                step1 = translate_chunk(
                    paragraph, "eng_Latn", "deu_Latn", tokenizer, model
                )
                final = translate_chunk(
                    step1, "deu_Latn", "eng_Latn", tokenizer, model
                )
            else:
                step1 = translate_chunk(
                    paragraph, "eng_Latn", "deu_Latn", tokenizer, model
                )
                step2 = translate_chunk(
                    step1, "deu_Latn", "fra_Latn", tokenizer, model
                )
                final = translate_chunk(
                    step2, "fra_Latn", "eng_Latn", tokenizer, model
                )

        results.append(polish_academic_formatting(final))
        progress_bar.progress((i + 1) / total)

    return "\n\n".join(results)


# --- INTERFACE ---
st.title("Academic Text Restructurer")
st.caption("Neural back-translation pipeline (NLLB-200 1.3B)")

with st.sidebar:
    st.subheader("Configuration")
    source_language = st.selectbox(
        "Document Language",
        ["Spanish", "English"],
    )
    mode = st.radio(
        "Restructuring Depth",
        ["Conservative (2-step)", "Deep (3-step)"],
        help="Conservative preserves technical terminology. Deep applies stronger syntactic variation.",
    )
    st.divider()
    st.caption(
        "Note: Exclude direct quotations from the input to prevent alterations to exact citations."
    )

col1, col2 = st.columns(2)

with col1:
    input_text = st.text_area(
        "Source Text",
        height=400,
        placeholder="Enter draft text (1 to 4 paragraphs per batch)...",
    )
    btn_process = st.button(
        "Process Text", type="primary", use_container_width=True
    )

with col2:
    if btn_process:
        if not input_text.strip():
            st.warning("Input field is empty.")
        else:
            with st.spinner("Processing text..."):
                tokenizer, model = load_model()
                final_text = process_paragraphs(
                    input_text, source_language, mode, tokenizer, model
                )

            st.text_area("Restructured Output", value=final_text, height=400)
            st.info("Done. Verify discipline-specific terminology.")
    else:
        st.text_area(
            "Restructured Output",
            value="",
            height=400,
            placeholder="Output will appear here...",
        )
