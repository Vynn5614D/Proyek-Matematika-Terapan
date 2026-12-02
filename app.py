import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import string

# Page Configuration
st.set_page_config(
    page_title="LexiScan - Document Similarity Analysis System",
    layout="wide"
)

# Preprocessing & Similarity Functions
def preprocess_text(text):
    text_lower = text.lower()
    translator = str.maketrans('', '', string.punctuation)
    text_no_punc = text_lower.translate(translator)
    tokens = text_no_punc.split()
    return tokens

def calculate_jaccard(tokens1, tokens2):
    set1 = set(tokens1)
    set2 = set(tokens2)
    
    intersection = set1.intersection(set2)
    union = set1.union(set2)
    
    if len(union) == 0:
        return 0.0, set(), set()
    
    jaccard_score = len(intersection) / len(union)
    return jaccard_score, intersection, union

def calculate_cosine(tokens1, tokens2):
    if not tokens1 or not tokens2:
        return 0.0, {}

    vocab = sorted(list(set(tokens1 + tokens2)))
    
    freq1 = {word: tokens1.count(word) for word in vocab}
    freq2 = {word: tokens2.count(word) for word in vocab}
    
    vec1 = np.array([freq1[word] for word in vocab])
    vec2 = np.array([freq2[word] for word in vocab])
    
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0, {}
        
    cosine_score = dot_product / (norm1 * norm2)
    
    dist_data = {word: (freq1[word], freq2[word]) for word in vocab}
    return cosine_score, dist_data

# Sidebar Control Panel
st.sidebar.title("LexiScan")
st.sidebar.subheader("Input Settings")

input_mode = st.sidebar.radio(
    "Choose Input Method:",
    ("Type / Paste Text Manually", "Upload File (.txt)")
)

st.sidebar.info(
    "**About This System**\n\n"
    "Compare two text documents using Set Theory (Jaccard Similarity), "
    "Vector Geometry (Cosine Similarity), and Boolean logic rules."
)

# Main Interface
st.title("LEXISCAN")
st.subheader("Document Similarity Analysis System")
st.markdown("---")

doc1_text = ""
doc2_text = ""

if input_mode == "Type / Paste Text Manually":
    col_in1, col_in2 = st.columns(2)
    with col_in1:
        st.markdown("### Document 1")
        doc1_text = st.text_area(
            "Original / Reference Text:", 
            value="Namaku kevin aku suka olahraga, menggambar dan bermain game.",
            placeholder="Enter first text here...",
            height=150, 
            key="doc1"
        )
    with col_in2:
        st.markdown("### Document 2")
        doc2_text = st.text_area(
            "Target / Comparison Text:", 
            value="Nama saya kevin saya suka berolahraga, melukis dan bermain game.",
            placeholder="Enter second text here...",
            height=150, 
            key="doc2"
        )
else:
    col_up1, col_up2 = st.columns(2)
    with col_up1:
        st.markdown("### Upload Document 1")
        file1 = st.file_uploader("Choose first .txt file", type="txt", key="f1")
        if file1:
            doc1_text = file1.read().decode("utf-8")
            st.text_area("Preview Document 1", doc1_text, height=100, disabled=True)
    with col_up2:
        st.markdown("### Upload Document 2")
        file2 = st.file_uploader("Choose second .txt file", type="txt", key="f2")
        if file2:
            doc2_text = file2.read().decode("utf-8")
            st.text_area("Preview Document 2", doc2_text, height=100, disabled=True)

analyze_btn = st.button("Analyze Similarity", type="primary")

if analyze_btn or (doc1_text and doc2_text and input_mode == "Upload File (.txt)"):
    if not doc1_text.strip() or not doc2_text.strip():
        st.warning("Please provide text for both Document 1 and Document 2 before continuing.")
    else:
        tokens1 = preprocess_text(doc1_text)
        tokens2 = preprocess_text(doc2_text)
        
        jaccard_score, j_intersection, j_union = calculate_jaccard(tokens1, tokens2)
        cosine_score, bow_distribution = calculate_cosine(tokens1, tokens2)
        
        jaccard_pct = jaccard_score * 100
        cosine_pct = cosine_score * 100

        # 1. Text Preprocessing & Token Overlap
        st.markdown("## 1. Text Preprocessing & Token Overlap")
        with st.expander("Inspect Tokens and Set Overlaps"):
            col_exp1, col_exp2 = st.columns(2)
            with col_exp1:
                st.markdown("**Document 1 Tokens**")
                st.write(f"Total Count: {len(tokens1)} | Unique Vocabulary: {len(set(tokens1))}")
                st.code(f"{tokens1}")
                
            with col_exp2:
                st.markdown("**Document 2 Tokens**")
                st.write(f"Total Count: {len(tokens2)} | Unique Vocabulary: {len(set(tokens2))}")
                st.code(f"{tokens2}")
                
            st.markdown("---")
            st.markdown("**Unique Tokens Intersection** *(Word Overlaps)*")
            st.code(f"{sorted(list(j_intersection))} (Count: {len(j_intersection)})")
            
            st.markdown("**Unique Tokens Union** *(Combined Vocabulary)*")
            st.code(f"{sorted(list(j_union))} (Count: {len(j_union)})")

        # 2. Similarity Comparison
        st.markdown("## 2. Similarity Comparison")
        col_res, col_chart = st.columns([1, 1])
        
        with col_res:
            st.markdown("#### Similarity Metrics")
            
            st.metric(
                label="Jaccard Similarity (Set Cardinality)", 
                value=f"{jaccard_pct:.1f}%"
            )
            st.metric(
                label="Cosine Similarity (Vector Angle)", 
                value=f"{cosine_pct:.1f}%"
            )
        
        with col_chart:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            algorithms = ['Jaccard Similarity', 'Cosine Similarity']
            scores = [jaccard_pct, cosine_pct]
            colors = ['#1E293B', '#2563EB']
            
            bars = ax.bar(algorithms, scores, color=colors, width=0.5)
            ax.set_ylabel('Similarity (%)', fontsize=10, fontweight='bold')
            ax.set_ylim(0, 105)
            ax.set_title('Jaccard vs. Cosine Similarity', fontsize=12, fontweight='bold', pad=10)
            
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width()/2.0, 
                    height + 2, 
                    f'{height:.1f}%', 
                    ha='center', 
                    va='bottom', 
                    fontsize=10, 
                    fontweight='bold'
                )
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)

        # 3. Classification Result
        st.markdown("## 3. Classification Result")
        
        is_exact_match = (set(tokens1) == set(tokens2))
        
        if (cosine_score > 0.75 and jaccard_score > 0.55) or is_exact_match:
            status = "High Lexical Similarity"
            st_color = "red"
            st_desc = "Both Cosine (> 75%) and Jaccard (> 55%) thresholds were exceeded, or both documents contain identical word sets."
        elif (cosine_score > 0.45) or (jaccard_score > 0.35):
            status = "Partial Similarity (Paraphrase)"
            st_color = "orange"
            st_desc = "Moderate unigram overlap detected (Cosine > 45% or Jaccard > 35%), indicating possible paraphrasing or sentence restructuring."
        else:
            status = "No Significant Similarity"
            st_color = "green"
            st_desc = "Both similarity scores are below the detection thresholds."
            
        if st_color == "red":
            st.error(f"### {status}\n\n{st_desc}")
        elif st_color == "orange":
            st.warning(f"### {status}\n\n{st_desc}")
        else:
            st.success(f"### {status}\n\n{st_desc}")

        with st.expander("Inspect Term-Document Frequency Table"):
            st.write("Vocabulary Distribution Table:")
            vocab_items = sorted(list(bow_distribution.keys()))
            
            table_header = "| No | Token Vocab | Doc 1 (Freq) | Doc 2 (Freq) |\n| :--- | :--- | :---: | :---: |"
            table_rows = []
            for idx, word in enumerate(vocab_items, start=1):
                f1, f2 = bow_distribution[word]
                table_rows.append(f"| {idx} | **{word}** | {f1} | {f2} |")
                
            st.markdown(table_header + "\n" + "\n".join(table_rows))
