import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import string

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="LexiScan - Document Similarity Analysis System",
    page_icon="🔍",
    layout="wide"
)

# ==========================================
# MATHEMATICAL & PREPROCESSING FUNCTIONS
# ==========================================
def preprocess_text(text):
    """
    Standard preprocessing: Case folding, punctuation stripping, 
    and whitespace unigram tokenization.
    """
    # 1. Case Folding
    text_lower = text.lower()
    
    # 2. Punctuation Stripping
    # Remove punctuation
    translator = str.maketrans('', '', string.punctuation)
    text_no_punc = text_lower.translate(translator)
    
    # 3. Tokenization (Whitespace-based split)
    tokens = text_no_punc.split()
    return tokens

def calculate_jaccard(tokens1, tokens2):
    """
    Calculates Jaccard Similarity based on unique sets of tokens.
    J(A, B) = |A ∩ B| / |A ∪ B|
    """
    set1 = set(tokens1)
    set2 = set(tokens2)
    
    intersection = set1.intersection(set2)
    union = set1.union(set2)
    
    if len(union) == 0:
        return 0.0, set(), set()
    
    jaccard_score = len(intersection) / len(union)
    return jaccard_score, intersection, union

def calculate_cosine(tokens1, tokens2):
    """
    Calculates Cosine Similarity using a basic Bag-of-Words frequency vector.
    cos(theta) = (A • B) / (||A|| * ||B||)
    """
    if not tokens1 or not tokens2:
        return 0.0, {}

    # Combined vocabulary (Unique keywords)
    vocab = sorted(list(set(tokens1 + tokens2)))
    
    # Frequency maps
    freq1 = {word: tokens1.count(word) for word in vocab}
    freq2 = {word: tokens2.count(word) for word in vocab}
    
    # Vectors
    vec1 = np.array([freq1[word] for word in vocab])
    vec2 = np.array([freq2[word] for word in vocab])
    
    # Mathematical calculations
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0, {}
        
    cosine_score = dot_product / (norm1 * norm2)
    
    # Return vocabulary distribution for visualization
    dist_data = {word: (freq1[word], freq2[word]) for word in vocab}
    return cosine_score, dist_data

# ==========================================
# SIDEBAR CONTROL PANEL
# ==========================================
st.sidebar.image("https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcS8Xh_1n22u37rP8Q-7W3bSAt41qg0H6B2tWA&s", use_column_width=True) # Optional Uni logo placeholder
st.sidebar.title("LexiScan Admin")
st.sidebar.subheader("Configuration Panel")

# Dual input mode toggle
input_mode = st.sidebar.radio(
    "Choose Input Method:",
    ("Type / Paste Text Manually", "Upload File (.txt)")
)

st.sidebar.info(
    "🔬 **About This System**\n\n"
    "LexiScan is a transparent white-box analysis tool integrating Combinatorics, Set Theory (Jaccard), "
    "Vector Geometry (Cosine), and Boolean Decision logic to evaluate document similarity."
)

# ==========================================
# MAIN CONTAINER & INTERFACE
# ==========================================
st.title("LEXISCAN")
st.subheader("Document Similarity Analysis System")
st.markdown("---")

# Handling the inputs depending on the selected mode
doc1_text = ""
doc2_text = ""

if input_mode == "Type / Paste Text Manually":
    col_in1, col_in2 = st.columns(2)
    with col_in1:
        st.markdown("### Document 1")
        doc1_text = st.text_area(
            "Enter original text or reference assignment:", 
            value="Namaku kevin aku suka olahraga, menggambar dan bermain game.",
            height=150, 
            key="doc1"
        )
    with col_in2:
        st.markdown("### Document 2")
        doc2_text = st.text_area(
            "Enter target text to compare (e.g., paraphrased attempt):", 
            value="Nama saya kevin saya suka berolahraga, melukis dan bermain game.",
            height=150, 
            key="doc2"
        )
else: # File Upload Mode
    col_up1, col_up2 = st.columns(2)
    with col_up1:
        st.markdown("### Upload Document 1")
        file1 = st.file_uploader("Choose first .txt file", type="txt", key="f1")
        if file1:
            doc1_text = file1.read().decode("utf-8")
            st.text_area("Preview D1", doc1_text, height=100, disabled=True)
    with col_up2:
        st.markdown("### Upload Document 2")
        file2 = st.file_uploader("Choose second .txt file", type="txt", key="f2")
        if file2:
            doc2_text = file2.read().decode("utf-8")
            st.text_area("Preview D2", doc2_text, height=100, disabled=True)

# Trigger button
analyze_btn = st.button("Run Plagiarism & Similarity Analysis", type="primary")

if analyze_btn or (doc1_text and doc2_text and input_mode == "Upload File (.txt)"):
    if not doc1_text.strip() or not doc2_text.strip():
        st.warning("⚠️ Please provide text for both Document 1 and Document 2 before continuing.")
    else:
        # Preprocessing Data
        tokens1 = preprocess_text(doc1_text)
        tokens2 = preprocess_text(doc2_text)
        
        # Calculate scores
        jaccard_score, j_intersection, j_union = calculate_jaccard(tokens1, tokens2)
        cosine_score, bow_distribution = calculate_cosine(tokens1, tokens2)
        
        # Convert to percentages for UI display
        jaccard_pct = jaccard_score * 100
        cosine_pct = cosine_score * 100

        # ==========================================
        # STEP 1 & 2: REVEALING TEXT PROCESSING (WHITE-BOX INSPECTORS)
        # ==========================================
        st.markdown("## 1. Text Preprocessing & Tokens View (White-Box Audit)")
        with st.expander("🔍 Click to inspect Tokenizer & Set Overlaps Details"):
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
            st.code(f"{list(j_intersection)} (Count: {len(j_intersection)})")
            
            st.markdown("**Unique Tokens Union** *(Combined Vocabulary)*")
            st.code(f"{list(j_union)} (Count: {len(j_union)})")

        # ==========================================
        # STEP 3: COMPARATIVE ANALYSIS AND METRIC GRAPH
        # ==========================================
        st.markdown("## 2. Quantitative Algorithms Comparison")
        col_res, col_chart = st.columns([1, 1])
        
        with col_res:
            st.markdown("#### Mathematical Similarity Metrics")
            
            # Show Jaccard
            st.metric(
                label="Jaccard Similarity Score (Set Cardinality)", 
                value=f"{jaccard_pct:.1f}%",
                help="Proportion of overlapping words out of the unique total words. Strictly penalizes non-identical vocabulary."
            )
            # Show Cosine
            st.metric(
                label="Cosine Similarity Score (Vector Angle)", 
                value=f"{cosine_pct:.1f}%",
                help="Angle based on how closely word-frequency patterns align in vector space. Highly resilient to paraphrasing."
            )
        
        with col_chart:
            # Matplotlib Visual
            fig, ax = plt.subplots(figsize=(6, 3.5))
            algorithms = ['Jaccard Similarity', 'Cosine Similarity']
            scores = [jaccard_pct, cosine_pct]
            colors = ['#1E293B', '#2563EB']  # Dark Navy & Cobalt Blue
            
            bars = ax.bar(algorithms, scores, color=colors, width=0.5)
            ax.set_ylabel('Similarity (%)', fontsize=10, fontweight='bold')
            ax.set_ylim(0, 105)
            ax.set_title('Algorithms Comparative Metric View', fontsize=12, fontweight='bold', pad=10)
            
            # Adding percentage text on top of bars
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
            
            # Formatting border & styling
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)

        # ==========================================
        # STEP 4: BOOLEAN LOGIC DECISION ENGINE
        # ==========================================
        st.markdown("## 3. Inferential Logic Decision Output")
        
        # Checking condition status 
        # Using calibrated short-text bounds: 
        # Red > 75% Cosine AND > 55% Jaccard OR 100% exact match 
        # Orange > 45% Cosine OR > 35% Jaccard
        is_exact_match = (set(tokens1) == set(tokens2))
        
        if (cosine_score > 0.75 and jaccard_score > 0.55) or is_exact_match:
            status = "⚠️ INDICATION OF HIGH LEXICAL SIMILARITY"
            st_color = "red"
            st_desc = "Both mathematical vector angle and unique keyword overlap scores have breached the primary safety threshold. High lexical copy-paste patterns are present. Inspect closely."
        elif (cosine_score > 0.45) or (jaccard_score > 0.35):
            status = "🔸 INDICATION OF PARTIAL SIMILARITY (PARAPHRASE)"
            st_color = "orange"
            st_desc = "A mild to moderate amount of identical unigram overlaps has been detected. There are strong markers of paraphrasing, word substitution, or structural swapping."
        else:
            status = "✅ NO SIGNIFICANT SIMILARITY DETECTED (ORIGINAL)"
            st_color = "green"
            st_desc = "Document values are below danger benchmarks. Evaluated text contains unique terminology, indicating distinct topical coverage or safe, original vocabulary structures."
            
        # Display Box in Streamlit with dynamic color
        if st_color == "red":
            st.error(f"### {status}\n\n**Evaluation:** {st_desc}\n\n*Applied Boolean Path:* `(Cosine > 75% AND Jaccard > 55%) OR (Exact Set Match)`")
        elif st_color == "orange":
            st.warning(f"### {status}\n\n**Evaluation:** {st_desc}\n\n*Applied Boolean Path:* `(Cosine > 45%) OR (Jaccard > 35%)`")
        else:
            st.success(f"### {status}\n\n**Evaluation:** {st_desc}\n\n*Applied Boolean Path:* `No threshold breached`")

        # Visual Table of Lexical BOW distribution
        with st.expander("📊 Inspect Terms Frequency & Vector Distributions"):
            st.write("Vocabulary Distribution Table:")
            # Display sorted list
            vocab_items = sorted(list(bow_distribution.keys()))
            
            # Simple markdown table construction for robustness
            table_header = "| No | Token Vocab | Doc 1 (Freq) | Doc 2 (Freq) |\n| :--- | :--- | :---: | :---: |"
            table_rows = []
            for idx, word in enumerate(vocab_items, start=1):
                f1, f2 = bow_distribution[word]
                table_rows.append(f"| {idx} | **{word}** | {f1} | {f2} |")
                
            st.markdown(table_header + "\n" + "\n".join(table_rows))
