import streamlit as st
import pandas as pd
import numpy as np
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
import io
import json
import ast

def preprocess_existing_content(df):
    """Combine title and description into a single text field for embedding"""
    df = df.copy()
    df['combined_text'] = df['Title'].fillna('') + ' ' + df['Description'].fillna('')
    df['combined_text'] = df['combined_text'].str.strip()
    return df

def preprocess_target_topics(topics_text):
    """Parse text area input into a clean list of topics"""
    if not topics_text.strip():
        return []
    
    topics = [topic.strip() for topic in topics_text.split('\n') if topic.strip()]
    return topics

def detect_embedding_column(df):
    """Detect if DataFrame contains embedding column and its status"""
    embedding_columns = [col for col in df.columns if 'embedding' in col.lower()]
    
    if not embedding_columns:
        return {'status': 'none', 'column': None, 'valid_count': 0, 'total_count': len(df)}
    
    # Use the first embedding column found
    embedding_col = embedding_columns[0]
    
    # Check for valid embeddings
    valid_embeddings = 0
    invalid_embeddings = 0
    
    for idx, value in df[embedding_col].items():
        if pd.isna(value) or value == '' or value is None:
            continue
            
        try:
            # Try to parse as list
            if isinstance(value, str):
                parsed = ast.literal_eval(value)
            else:
                parsed = value
                
            if isinstance(parsed, list) and len(parsed) == 1536:
                valid_embeddings += 1
            else:
                invalid_embeddings += 1
        except:
            invalid_embeddings += 1
    
    total_rows = len(df)
    
    if valid_embeddings == 0:
        return {'status': 'none', 'column': embedding_col, 'valid_count': 0, 'total_count': total_rows}
    elif valid_embeddings == total_rows:
        return {'status': 'full', 'column': embedding_col, 'valid_count': valid_embeddings, 'total_count': total_rows}
    else:
        return {'status': 'partial', 'column': embedding_col, 'valid_count': valid_embeddings, 'total_count': total_rows}

def parse_existing_embeddings(df, embedding_column):
    """Parse existing embeddings from DataFrame"""
    embeddings = []
    valid_indices = []
    
    for idx, value in df[embedding_column].items():
        if pd.isna(value) or value == '' or value is None:
            embeddings.append(None)
        else:
            try:
                if isinstance(value, str):
                    parsed = ast.literal_eval(value)
                else:
                    parsed = value
                    
                if isinstance(parsed, list) and len(parsed) == 1536:
                    embeddings.append(np.array(parsed))
                    valid_indices.append(idx)
                else:
                    embeddings.append(None)
            except:
                embeddings.append(None)
    
    return embeddings, valid_indices

def add_embeddings_to_dataframe(df, embeddings, embedding_column='embedding_text-embedding-3-small'):
    """Add embeddings to DataFrame as string representation"""
    df_with_embeddings = df.copy()
    
    # Convert embeddings to string format for CSV storage
    embedding_strings = []
    for embedding in embeddings:
        if embedding is not None:
            embedding_strings.append(str(embedding.tolist()))
        else:
            embedding_strings.append('')
    
    df_with_embeddings[embedding_column] = embedding_strings
    return df_with_embeddings

def get_embedding(text, client):
    """Get embedding for a single text using OpenAI API"""
    try:
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=text.replace('\n', ' ')
        )
        return response.data[0].embedding
    except Exception as e:
        st.error(f"Error getting embedding: {str(e)}")
        return None

def get_embeddings_batch(texts, client, progress_bar=None):
    """Get embeddings for multiple texts with progress tracking"""
    embeddings = []
    
    for i, text in enumerate(texts):
        embedding = get_embedding(text, client)
        if embedding is None:
            return None
        
        embeddings.append(embedding)
        
        if progress_bar:
            progress_bar.progress((i + 1) / len(texts))
    
    return np.array(embeddings)

def analyze_similarity(existing_embeddings, target_embeddings):
    """Calculate cosine similarity between target topics and existing content"""
    similarity_matrix = cosine_similarity(target_embeddings, existing_embeddings)
    
    results = []
    for i, topic_similarities in enumerate(similarity_matrix):
        max_similarity = np.max(topic_similarities)
        best_match_idx = np.argmax(topic_similarities)
        
        results.append({
            'max_similarity': max_similarity,
            'best_match_idx': best_match_idx
        })
    
    return results

def categorize_gaps(similarity_score):
    """Categorize topics based on similarity threshold"""
    if similarity_score > 0.75:
        return "🟢 Covered", "success"
    elif similarity_score >= 0.60:
        return "🟡 Potential Gap", "warning"
    else:
        return "🔴 GAP", "error"

def get_ai_relevance_score(target_topic, best_match_title, best_match_description, client):
    """Get AI relevance assessment using GPT-4o-mini with structured JSON output"""
    try:
        prompt = f"""You are analyzing content gaps for a blog/website. Evaluate if someone searching for the target topic would find the existing content useful and relevant.

Target Topic: "{target_topic}"
Existing Content Title: "{best_match_title}"
Existing Content Description: "{best_match_description}"

Consider: Would a user searching for the target topic find this existing content helpful, even if it doesn't cover every aspect? Focus on practical value rather than completeness.

Provide 1-2 sentences explaining your reasoning, then classify the coverage.

Respond in JSON format:
{{
    "reasoning": "1-2 sentence explanation (required)",
    "verdict": "COVERED | GAP | REVIEW_REQUIRED"
}}

Verdicts:
- COVERED: Existing content provides meaningful value to someone searching for the target topic
- GAP: Existing content provides little to no relevant value for the target topic
- REVIEW_REQUIRED: Borderline case where value depends on specific user needs or context"""
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are an expert content analyst. Always respond with valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=200
        )
        
        result = json.loads(response.choices[0].message.content.strip())
        
        # Validate required fields
        if "reasoning" not in result or "verdict" not in result:
            raise ValueError("Missing required fields in AI response")
        
        # Validate verdict values
        valid_verdicts = ["COVERED", "GAP", "REVIEW_REQUIRED"]
        if result["verdict"] not in valid_verdicts:
            raise ValueError(f"Invalid verdict: {result['verdict']}")
            
        return result
        
    except json.JSONDecodeError:
        st.error(f"Error: AI response was not valid JSON")
        return {"reasoning": "Error parsing AI response", "verdict": "REVIEW_REQUIRED"}
    except Exception as e:
        st.error(f"Error getting AI relevance score: {str(e)}")
        return {"reasoning": f"Error: {str(e)}", "verdict": "REVIEW_REQUIRED"}

def perform_ai_relevance_analysis(openai_api_key):
    """Perform AI relevance analysis on existing similarity results"""
    if 'analysis_results' not in st.session_state:
        st.error("No analysis results found. Please run similarity analysis first.")
        return
    
    try:
        client = OpenAI(api_key=openai_api_key)
        results = st.session_state['analysis_results']
        results_df = results['results_df'].copy()
        
        # We need access to the original existing content to get descriptions
        if 'existing_content_data' not in st.session_state:
            st.error("Original content data not found. Please re-run the analysis.")
            return
        
        existing_content = st.session_state['existing_content_data']
        
        ai_assessments = []
        
        # Create progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        total_items = len(results_df)
        
        for i, row in results_df.iterrows():
            status_text.text(f"AI analyzing {i+1}/{total_items}: {row['Target Topic']}")
            
            # Find the matching content description
            best_match_title = row['Best Match (Existing Article)']
            matching_content = existing_content[existing_content['Title'] == best_match_title]
            
            if not matching_content.empty:
                description = matching_content.iloc[0]['Description']
            else:
                description = "No description available"
            
            ai_result = get_ai_relevance_score(
                row['Target Topic'],
                best_match_title,
                description,
                client
            )
            
            ai_assessments.append(ai_result)
            progress_bar.progress((i + 1) / total_items)
        
        # Add AI assessment columns to results
        results_df['AI Assessment'] = [assessment['verdict'] for assessment in ai_assessments]
        results_df['AI Reasoning'] = [assessment['reasoning'] for assessment in ai_assessments]
        
        # Format AI Assessment for display
        results_df['AI Assessment'] = results_df['AI Assessment'].map({
            'COVERED': '✅ COVERED',
            'GAP': '❌ GAP',
            'REVIEW_REQUIRED': '🤔 REVIEW REQUIRED'
        })
        
        # Store enhanced results
        st.session_state['analysis_results']['results_df'] = results_df
        st.session_state['analysis_results']['has_ai_assessment'] = True
        
        # Calculate AI summary metrics
        ai_covered = len([a for a in ai_assessments if a['verdict'] == 'COVERED'])
        ai_gaps = len([a for a in ai_assessments if a['verdict'] == 'GAP'])
        ai_review = len([a for a in ai_assessments if a['verdict'] == 'REVIEW_REQUIRED'])
        
        st.session_state['analysis_results']['ai_covered'] = ai_covered
        st.session_state['analysis_results']['ai_gaps'] = ai_gaps
        st.session_state['analysis_results']['ai_review'] = ai_review
        
        progress_bar.empty()
        status_text.empty()
        
        st.success("✅ AI relevance analysis completed!")
        
    except Exception as e:
        st.error(f"❌ AI analysis failed: {str(e)}")

def analyze_content_gaps(existing_content, target_topics, openai_api_key):
    """Main analysis function combining all phases"""
    try:
        # Initialize OpenAI client
        client = OpenAI(api_key=openai_api_key)
        
        # Preprocess existing content
        processed_content = preprocess_existing_content(existing_content)
        
        # Check for existing embeddings
        embedding_info = detect_embedding_column(existing_content)
        
        if embedding_info['status'] == 'full':
            st.success(f"✅ Found embeddings for all {embedding_info['total_count']} articles. Skipping embedding generation.")
            
            # Parse existing embeddings
            existing_embeddings_list, _ = parse_existing_embeddings(existing_content, embedding_info['column'])
            existing_embeddings = np.array([emb for emb in existing_embeddings_list if emb is not None])
            
        elif embedding_info['status'] == 'partial':
            st.info(f"🔄 Found embeddings for {embedding_info['valid_count']}/{embedding_info['total_count']} articles. Generating embeddings for {embedding_info['total_count'] - embedding_info['valid_count']} new articles...")
            
            # Parse existing embeddings
            existing_embeddings_list, valid_indices = parse_existing_embeddings(existing_content, embedding_info['column'])
            
            # Generate embeddings for missing ones
            missing_indices = [i for i in range(len(processed_content)) if i not in valid_indices]
            
            if missing_indices:
                missing_texts = [processed_content.iloc[i]['combined_text'] for i in missing_indices]
                
                with st.spinner("Generating embeddings for new content..."):
                    progress_missing = st.progress(0)
                    new_embeddings = get_embeddings_batch(missing_texts, client, progress_missing)
                    
                    if new_embeddings is None:
                        st.error("Failed to get embeddings for new content")
                        return
                
                # Combine existing and new embeddings
                for i, missing_idx in enumerate(missing_indices):
                    existing_embeddings_list[missing_idx] = new_embeddings[i]
            
            existing_embeddings = np.array([emb for emb in existing_embeddings_list if emb is not None])
            
            # Store updated embeddings for download
            st.session_state['embeddings_for_download'] = existing_embeddings_list
            st.session_state['original_content_for_download'] = existing_content
            
        else:
            # No embeddings found, generate all
            st.info(f"🔄 No embeddings found. Generating embeddings for all {len(processed_content)} articles...")
            
            with st.spinner("Getting embeddings for existing content..."):
                # Create progress bar for existing content embeddings
                progress_existing = st.progress(0)
                existing_embeddings = get_embeddings_batch(
                    processed_content['combined_text'].tolist(), 
                    client, 
                    progress_existing
                )
                
                if existing_embeddings is None:
                    st.error("Failed to get embeddings for existing content")
                    return
            
            # Store embeddings for download
            st.session_state['embeddings_for_download'] = existing_embeddings
            st.session_state['original_content_for_download'] = existing_content
        
        with st.spinner("Getting embeddings for target topics..."):
            # Create progress bar for target topic embeddings  
            progress_topics = st.progress(0)
            target_embeddings = get_embeddings_batch(
                target_topics, 
                client, 
                progress_topics
            )
            
            if target_embeddings is None:
                st.error("Failed to get embeddings for target topics")
                return
        
        with st.spinner("Calculating similarity scores..."):
            # Analyze similarity
            similarity_results = analyze_similarity(existing_embeddings, target_embeddings)
            
            # Create results dataframe
            results_data = []
            gap_count = 0
            potential_gap_count = 0
            covered_count = 0
            
            for i, (topic, result) in enumerate(zip(target_topics, similarity_results)):
                best_match_content = processed_content.iloc[result['best_match_idx']]
                similarity_score = result['max_similarity']
                status, status_type = categorize_gaps(similarity_score)
                
                if status_type == "error":
                    gap_count += 1
                elif status_type == "warning":
                    potential_gap_count += 1
                else:
                    covered_count += 1
                
                # Get URL if it exists, otherwise show 'N/A'
                url = best_match_content.get('URL', 'N/A') if 'URL' in best_match_content else 'N/A'
                
                results_data.append({
                    'Target Topic': topic,
                    'Best Match (Existing Article)': best_match_content['Title'],
                    'URL': url,
                    'Similarity Score': round(similarity_score, 3),
                    'Status': status
                })
            
            results_df = pd.DataFrame(results_data)
        
        # Store results in session state
        st.session_state['analysis_results'] = {
            'results_df': results_df,
            'gap_count': gap_count,
            'potential_gap_count': potential_gap_count,
            'covered_count': covered_count,
            'total_topics': len(target_topics)
        }
        
        # Store original existing content for AI assessment
        st.session_state['existing_content_data'] = existing_content
        
        # Display results
        st.success("✅ Analysis completed!")
        
    except Exception as e:
        st.error(f"❌ Analysis failed: {str(e)}")

def display_results():
    """Display analysis results from session state"""
    if 'analysis_results' in st.session_state:
        results = st.session_state['analysis_results']
        
        # Summary metrics
        has_ai_assessment = results.get('has_ai_assessment', False)
        
        if has_ai_assessment:
            # Show both similarity and AI metrics
            st.subheader("📊 Summary Metrics")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Similarity Analysis:**")
                subcol1, subcol2, subcol3 = st.columns(3)
                with subcol1:
                    st.metric("🔴 Gaps", results['gap_count'])
                with subcol2:
                    st.metric("🟡 Potential", results['potential_gap_count'])
                with subcol3:
                    st.metric("🟢 Covered", results['covered_count'])
            
            with col2:
                st.markdown("**AI Assessment:**")
                subcol1, subcol2, subcol3 = st.columns(3)
                with subcol1:
                    st.metric("❌ Gaps", results.get('ai_gaps', 0))
                with subcol2:
                    st.metric("🤔 Review", results.get('ai_review', 0))
                with subcol3:
                    st.metric("✅ Covered", results.get('ai_covered', 0))
            
            st.metric("Total Topics Analyzed", results['total_topics'])
            
        else:
            # Show original similarity metrics only
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Topics", results['total_topics'])
            with col2:
                st.metric("🔴 Gaps", results['gap_count'])
            with col3:
                st.metric("🟡 Potential Gaps", results['potential_gap_count'])
            with col4:
                st.metric("🟢 Covered", results['covered_count'])
        
        # AI Assessment button (only show if similarity analysis is done but AI assessment is not)
        if not has_ai_assessment:
            st.subheader("🤖 AI Relevance Assessment")
            st.markdown("Get deeper insights using GPT-4o-mini to validate content relevance beyond similarity scores.")
            
            # Check if API key is available
            openai_api_key = None
            if 'openai_api_key' in st.session_state:
                openai_api_key = st.session_state['openai_api_key']
            else:
                # Get from sidebar input if available
                if hasattr(st.session_state, 'sidebar_api_key'):
                    openai_api_key = st.session_state.sidebar_api_key
            
            col1, col2 = st.columns([2, 1])
            with col1:
                if st.button("🤖 Run AI Relevance Assessment", type="secondary"):
                    if openai_api_key:
                        perform_ai_relevance_analysis(openai_api_key)
                        st.rerun()
                    else:
                        st.error("Please provide your OpenAI API key to run AI assessment.")
            with col2:
                st.info("💡 This will use additional OpenAI API calls")
        
        # Results table
        st.subheader("📊 Detailed Results")
        st.dataframe(results['results_df'], width="stretch")
        
        # Export and clear buttons
        col1, col2, col3 = st.columns([2, 2, 1])
        
        with col1:
            export_df = results['results_df']
            csv_data = export_df.to_csv(index=False)
            filename_suffix = "_with_ai" if has_ai_assessment else ""
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv_data,
                file_name=f"content_gap_analysis{filename_suffix}_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                key="download_csv_button"
            )
        
        with col2:
            # CSV with embeddings download button
            if 'embeddings_for_download' in st.session_state and 'original_content_for_download' in st.session_state:
                original_df = st.session_state['original_content_for_download']
                embeddings = st.session_state['embeddings_for_download']
                
                # Create DataFrame with embeddings
                df_with_embeddings = add_embeddings_to_dataframe(original_df, embeddings)
                csv_with_embeddings = df_with_embeddings.to_csv(index=False)
                
                st.download_button(
                    label="💾 Download CSV with Embeddings",
                    data=csv_with_embeddings,
                    file_name=f"content_with_embeddings_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    key="download_embeddings_csv_button",
                    help="Download your original content with embeddings included for faster future analysis"
                )
        
        with col3:
            if st.button("🗑️ Clear Data", key="clear_data_button"):
                if 'analysis_results' in st.session_state:
                    del st.session_state['analysis_results']
                if 'embeddings_for_download' in st.session_state:
                    del st.session_state['embeddings_for_download']
                if 'original_content_for_download' in st.session_state:
                    del st.session_state['original_content_for_download']
                st.rerun()

st.set_page_config(
    page_title="Content Gap Analyzer",
    page_icon="🔍",
    layout="wide"
)

def main():
    st.title("🔍 Content Gap Analyzer")
    st.markdown("**Identify content gaps by comparing target topics against your existing content using AI embeddings**")
    
    # Create tabs
    tab1, tab2 = st.tabs(["🔍 Analyzer", "ℹ️ How to Use"])
    
    with tab1:
        # Sidebar for inputs
        with st.sidebar:
            st.header("Configuration")
        
            # OpenAI API Key Input
            openai_api_key = st.text_input(
                "OpenAI API Key",
                type="password",
                help="Enter your OpenAI API key for embedding generation"
            )
            
            # Store API key in session state for AI assessment
            if openai_api_key:
                st.session_state['openai_api_key'] = openai_api_key
                st.success("API Key provided ✓")
            else:
                st.warning("Please provide your OpenAI API key to continue")
        
        # Main content area
        col1, col2 = st.columns(2)
    
        with col1:
            st.subheader("📚 Upload Existing Content")
            uploaded_file = st.file_uploader(
                "Upload CSV with your existing content",
                type=['csv'],
                help="CSV should contain 'Title' and 'Description' columns"
            )
            
            if uploaded_file:
                try:
                    existing_content = pd.read_csv(uploaded_file)
                    
                    # Validate required columns
                    required_cols = ['Title', 'Description']
                    if all(col in existing_content.columns for col in required_cols):
                        st.success(f"✅ File uploaded successfully! Found {len(existing_content)} articles")
                        
                        # Preview data
                        st.markdown("**Data Preview:**")
                        st.dataframe(existing_content.head(), width="stretch")
                    else:
                        st.error(f"❌ Missing required columns. Expected: {required_cols}")
                        existing_content = None
                except Exception as e:
                    st.error(f"❌ Error reading file: {str(e)}")
                    existing_content = None
            else:
                existing_content = None
        
        with col2:
            st.subheader("🎯 Target Topics")
            target_topics_input = st.text_area(
                "Enter target topics (one per line)",
                height=200,
                placeholder="Advanced Python Generators\nMachine Learning Basics\nSEO Best Practices\nContent Marketing Strategies"
            )
            
            if target_topics_input.strip():
                target_topics = preprocess_target_topics(target_topics_input)
                st.success(f"✅ Found {len(target_topics)} target topics")
            else:
                target_topics = []
        
        # Analysis section
        if st.button("🚀 Analyze Content Gaps", type="primary"):
            if not openai_api_key:
                st.error("❌ Please provide OpenAI API key")
            elif existing_content is None:
                st.error("❌ Please upload existing content CSV")
            elif not target_topics:
                st.error("❌ Please enter target topics")
            else:
                analyze_content_gaps(existing_content, target_topics, openai_api_key)
        
        # Display existing results if available
        if 'analysis_results' in st.session_state:
            display_results()
    
    with tab2:
        # Add the image at the top
        st.image("static/cranyon shin explainer.jpg", caption="Content Gap Analysis Explained")
        
        st.markdown("""
        ## How to Use This Tool
        
        **Step 1:** Enter your OpenAI API key in the sidebar
        
        **Step 2:** Upload a CSV file containing your existing content with columns:
        - `Title`: The title of your article
        - `Description`: Meta description or summary of the content
        - `URL` (optional): Link to the article
        - `embedding_text-embedding-3-small` (optional): Pre-computed embeddings to skip API calls
        
        **Step 3:** Enter target topics you want to analyze (one per line)
        
        **Step 4:** Click "Analyze Content Gaps" to identify missing content
        
        **Step 5 (Optional):** Download CSV with embeddings for future analysis
        
        **Step 6 (Optional):** Click "AI Relevance Assessment" for deeper validation
        
        **Results will show:**
        - 🔴 **GAP** (< 0.6): High priority content gaps
        - 🟡 **Potential Gap** (0.6 - 0.75): Needs review
        - 🟢 **Covered** (> 0.75): Well covered topics
        
        **AI Assessment provides:**
        - ❌ **GAP**: AI confirms content gap
        - ✅ **COVERED**: AI confirms adequate coverage
        - 🤔 **REVIEW REQUIRED**: Needs human judgment
        
        ---
        
        ## 🚀 Speed Up Your Analysis with Embedding Cache
        
        **Save time and API costs by reusing embeddings:**
        
        1. **First analysis:** Upload your CSV → Download "CSV with Embeddings"
        2. **Future analysis:** Upload the CSV with embeddings → Skip embedding generation
        3. **Partial updates:** Add new articles to your CSV with embeddings → Tool automatically detects and embeds only new content
        
        **Benefits:**
        - ⚡ **Faster analysis** (skip embedding generation for existing content)
        - 💰 **Lower API costs** (only pay for new content embeddings)
        - 🔄 **Incremental updates** (perfect for growing content libraries)
        
        ---
        
        ## 🚀 Try the Demo
        
        Want to test the tool quickly? Use these sample files:
        
        **📁 Sample CSV File:** [Download example_existing_content.csv](https://raw.githubusercontent.com/DarrenHuangTW/content_gap_analyzer/main/test/example_existing_content.csv)
        
        **🎯 Sample Target Topics:**
        ```
        Python for Beginners
        Machine Learning Fundamentals
        Content Marketing Strategy
        React Component Patterns
        CSS Grid Layout
        Git Version Control
        Web Security Best Practices
        Database Design and Optimization
        Advanced Python Generators
        How to bake a cake
        Vue.js Components
        GraphQL API Development
        Kubernetes for Developers
        TypeScript for Beginners
        Serverless Architecture
        DevOps Automation
        Mobile App Development
        Blockchain Technology
        ```
        
        **💡 What to expect:** The demo will show that topics like "How to bake a cake" are clear content gaps, while programming topics have varying levels of coverage based on your existing content library.
        """)
    
    # Attribution section
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center; color: #666; font-size: 0.8em; margin-top: 2em;">
            Built by <a href="https://www.linkedin.com/in/hunghsunhuang/" target="_blank" style="color: #0066cc;">Darren Huang</a> 
            and <a href="https://claude.ai/code" target="_blank" style="color: #0066cc;">Claude Code</a> • 
            Feel free to connect on LinkedIn!
        </div>
        """, 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()