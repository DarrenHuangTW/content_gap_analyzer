# Content Gap Analyzer

A Streamlit application that identifies content gaps by comparing target topics against existing content using OpenAI embeddings, cosine similarity, and optional AI relevance validation.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
streamlit run main.py
```

3. Open your browser and navigate to the provided local URL (typically http://localhost:8501)

## Usage

1. **Enter OpenAI API Key**: Provide your OpenAI API key in the sidebar
2. **Upload Existing Content**: Upload a CSV file with columns `Title` and `Description`
3. **Enter Target Topics**: Input topics you want to analyze (one per line)
4. **Analyze**: Click "Analyze Content Gaps" to process
5. **AI Assessment** (Optional): Click "AI Relevance Assessment" for deeper validation using GPT-4o-mini

## Test Data

Sample test data is provided in the `test/` folder:
- `existing_content.csv`: Sample existing content database
- `target_topics.txt`: Sample target topics for analysis
- `test_output.csv`: Example output with AI assessment results

## Benefits of AI Assessment

- **Reduces False Positives**: High similarity doesn't always mean content relevance
- **Qualitative Insights**: Understand why content gaps exist
- **Better Prioritization**: Focus on genuine gaps vs. semantic mismatches
- **User-Centric**: Evaluates content value from searcher's perspective

## Results

### Similarity Analysis
The application categorizes each target topic based on embedding similarity:
- 🔴 **GAP** (< 0.6): High priority content gaps
- 🟡 **Potential Gap** (0.6 - 0.75): Needs review  
- 🟢 **Covered** (> 0.75): Well covered topics

### AI Relevance Assessment (Optional)
GPT-4o-mini provides qualitative validation with reasoning:
- ✅ **COVERED**: Existing content provides meaningful value for the target topic
- ❌ **GAP**: Existing content provides little to no relevant value
- 🤔 **REVIEW REQUIRED**: Borderline case requiring human judgment

### Features
- **Dual Metrics**: Compare similarity scores with AI assessment
- **Filtering**: Filter results by similarity status or AI assessment
- **Detailed Reasoning**: View AI explanations for each assessment
- **Export**: Download enhanced results with both metrics as CSV
- **Progressive Enhancement**: Use similarity analysis alone or add AI validation