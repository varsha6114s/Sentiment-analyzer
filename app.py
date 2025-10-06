import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import numpy as np
from datetime import datetime
import nltk
import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download required NLTK resources
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import re
from textblob import TextBlob
import requests
from bs4 import BeautifulSoup
import time
from typing import Dict, List, Optional, Union
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set page config
st.set_page_config(
    page_title="Advanced Sentiment Analyzer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .stButton>button {
        background: linear-gradient(45deg, #4CAF50, #45a049);
        color: white;
        border-radius: 10px;
        padding: 12px 24px;
        border: none;
        font-weight: bold;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 8px rgba(0, 0, 0, 0.15);
    }
    .stTextArea>div>div {
        border-radius: 10px;
        transition: all 0.3s ease;
        background: white !important;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stTextArea>div>div>textarea {
        color: #2c3e50 !important;
        font-size: 16px;
    }
    .stTextArea>div>div:hover {
        box-shadow: 0 6px 8px rgba(0, 0, 0, 0.15);
    }
    .stTextInput>div>div>input {
        color: #2c3e50 !important;
    }
    .stTextInput>div>div {
        background: white !important;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .css-1d391kg {
        padding: 1.5rem;
        border-radius: 15px;
        background: white;
        transition: all 0.3s ease;
        color: #2c3e50;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .positive {
        color: #2ecc71;
        font-weight: bold;
        background: linear-gradient(45deg, rgba(46, 204, 113, 0.1), rgba(46, 204, 113, 0.2));
        padding: 4px 8px;
        border-radius: 5px;
        border-left: 3px solid #2ecc71;
    }
    .negative {
        color: #e74c3c;
        font-weight: bold;
        background: linear-gradient(45deg, rgba(231, 76, 60, 0.1), rgba(231, 76, 60, 0.2));
        padding: 4px 8px;
        border-radius: 5px;
        border-left: 3px solid #e74c3c;
    }
    .neutral {
        color: #3498db;
        font-weight: bold;
        background: linear-gradient(45deg, rgba(52, 152, 219, 0.1), rgba(52, 152, 219, 0.2));
        padding: 4px 8px;
        border-radius: 5px;
        border-left: 3px solid #3498db;
    }
    .sentiment-card {
        border-radius: 15px;
        padding: 25px;
        margin: 15px 0;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
        background: white;
    }
    .positive-card {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border-left: 5px solid #2ecc71;
    }
    .negative-card {
        background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%);
        border-left: 5px solid #e74c3c;
    }
    .neutral-card {
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
        border-left: 5px solid #3498db;
    }
    .word-cloud-container {
        background: white;
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.1);
    }
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #f5f5f5 100%);
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
        color: #2c3e50;
        border: 1px solid rgba(0, 0, 0, 0.1);
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 12px rgba(0, 0, 0, 0.15);
    }
    .metric-card h3 {
        color: #7f8c8d;
        margin-bottom: 10px;
        font-size: 1.1em;
    }
    .metric-card h2 {
        color: #2c3e50;
        margin-top: 5px;
        font-size: 1.8em;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background: linear-gradient(135deg, #f5f5f5 0%, #e0e0e0 100%);
        border-radius: 10px;
        gap: 1rem;
        padding-top: 10px;
        padding-bottom: 10px;
        color: #2c3e50;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(45deg, #4CAF50, #45a049);
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: #2c3e50;
    }
    .stMarkdown p {
        color: #2c3e50;
    }
    .highlighted-text-container {
        background: white;
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.1);
        color: #2c3e50;
        line-height: 1.8;
        font-size: 16px;
    }
    .sidebar .sidebar-content {
        background: linear-gradient(135deg, #2c3e50 0%, #3498db 100%);
        color: white;
    }
    .sidebar .sidebar-content .stMarkdown {
        color: white;
    }
    .sidebar .sidebar-content .stMarkdown h1, 
    .sidebar .sidebar-content .stMarkdown h2, 
    .sidebar .sidebar-content .stMarkdown h3 {
        color: white;
    }
    .stTextArea>div>div>textarea::placeholder {
        color: #95a5a6 !important;
    }
    .stTextInput>div>div>input::placeholder {
        color: #95a5a6 !important;
    }
    .stHeader {
        background: linear-gradient(135deg, #2c3e50 0%, #3498db 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        margin-bottom: 20px;
    }
    .stHeader h1, .stHeader h2, .stHeader h3 {
        color: white;
    }
    .metric-block {
        background: white;
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.1);
        margin: 15px 0;
        transition: all 0.3s ease;
    }
    .metric-block:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 20px rgba(0, 0, 0, 0.15);
    }
    .sentiment-block {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border-left: 5px solid #2ecc71;
    }
    .confidence-block {
        background: linear-gradient(135deg, #e3f2fd 0%, #bbdefb 100%);
        border-left: 5px solid #3498db;
    }
    .stats-block {
        background: linear-gradient(135deg, #f5f5f5 0%, #e0e0e0 100%);
        border-left: 5px solid #7f8c8d;
    }
    .metric-title {
        color: #7f8c8d;
        font-size: 1.2em;
        margin-bottom: 15px;
        font-weight: 500;
    }
    .metric-value {
        color: #2c3e50;
        font-size: 2.5em;
        font-weight: bold;
        margin: 0;
    }
    .sentiment-emoji {
        font-size: 4em;
        margin: 0;
        text-align: center;
    }
    .sentiment-label {
        color: #2ecc71;
        font-size: 2em;
        font-weight: bold;
        text-align: center;
        margin: 0;
    }
    .confidence-value {
        color: #3498db;
        font-size: 2.5em;
        font-weight: bold;
        text-align: center;
        margin: 0;
    }
    .stats-value {
        color: #2c3e50;
        font-size: 2em;
        font-weight: bold;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)

# Advanced text preprocessing
def preprocess_text(text: str) -> str:
    """Preprocess text by removing URLs, mentions, and special characters."""
    if not isinstance(text, str):
        return ""
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove user @ references and '#' from tweet
    text = re.sub(r'\@\w+|\#', '', text)
    # Remove special characters and numbers
    text = re.sub(r'[^\w\s]', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Sentiment analysis using TextBlob
def analyze_sentiment(text: str) -> Dict[str, Union[str, float]]:
    """Analyze sentiment using an enhanced approach combining TextBlob with additional features."""
    if not isinstance(text, str):
        return {'label': 'NEUTRAL', 'score': 0.0, 'subjectivity': 0.0}
    
    # Create TextBlob object
    blob = TextBlob(text)
    
    # Get the base polarity and subjectivity
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    
    # Enhanced analysis using sentence-level granularity
    sentences = blob.sentences
    sentence_scores = [sentence.sentiment.polarity for sentence in sentences]
    
    # Calculate weighted polarity based on sentence length
    if sentences:
        weighted_polarity = sum(s.sentiment.polarity * len(str(s)) for s in sentences) / sum(len(str(s)) for s in sentences)
    else:
        weighted_polarity = polarity
    
    # Combine base polarity with weighted polarity
    final_polarity = (polarity + weighted_polarity) / 2
    
    # Enhanced label determination with more granular thresholds
    if final_polarity > 0.3:
        label = 'VERY POSITIVE'
    elif 0.1 <= final_polarity <= 0.3:
        label = 'POSITIVE'
    elif -0.1 < final_polarity < 0.1:
        label = 'NEUTRAL'
    elif -0.3 <= final_polarity <= -0.1:
        label = 'NEGATIVE'
    else:
        label = 'VERY NEGATIVE'
    
    # Convert polarity to a normalized score between 0 and 1
    score = (final_polarity + 1) / 2
    
    # Add confidence based on subjectivity (lower subjectivity = higher confidence)
    confidence = 1 - subjectivity
    
    return {
        'label': label,
        'score': score,
        'confidence': confidence,
        'subjectivity': subjectivity,
        'raw_polarity': final_polarity
    }

def highlight_sentiment_words(text: str) -> str:
    """Highlight positive and negative words in the text."""
    blob = TextBlob(text)
    words = blob.words
    highlighted_text = text
    
    for word in words:
        word_sentiment = TextBlob(word).sentiment.polarity
        if word_sentiment > 0.3:
            highlighted_text = highlighted_text.replace(word, f'<span class="positive">{word}</span>')
        elif word_sentiment < -0.3:
            highlighted_text = highlighted_text.replace(word, f'<span class="negative">{word}</span>')
        elif -0.3 <= word_sentiment <= 0.3:
            highlighted_text = highlighted_text.replace(word, f'<span class="neutral">{word}</span>')
    
    return highlighted_text

# Sidebar
with st.sidebar:
    st.title("Settings")
    
    st.markdown("---")
    st.markdown("### Analysis Options")
    show_intensity = st.checkbox("Show Sentiment Intensity", value=True)
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This app uses TextBlob to analyze sentiment in text.
    - Real-time analysis
    - Sentiment intensity
    - Batch processing
    - Advanced visualizations
    """)

# Main App
st.markdown("""
<div class="stHeader">
    <h1 style='text-align: center; margin-bottom: 10px;'>🧠 Advanced Sentiment Analyzer</h1>
    <h3 style='text-align: center; color: rgba(255, 255, 255, 0.9);'>
        Analyze text sentiment with beautiful visualizations
    </h3>
</div>
""", unsafe_allow_html=True)

# Single Text Analysis
st.markdown("""
<div style='background: white; padding: 20px; border-radius: 15px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);'>
    <h2 style='color: #2c3e50;'>📝 Single Text Analysis</h2>
    <p style='color: #7f8c8d;'>Enter your text below to analyze its sentiment</p>
</div>
""", unsafe_allow_html=True)

text_input = st.text_area("", height=150, 
                         placeholder="Type or paste your text here...",
                         help="Enter any text to analyze its sentiment",
                         key="text_input")

if st.button("Analyze Text", key="analyze_btn") and text_input:
    with st.spinner("Analyzing..."):
        try:
            # Preprocess text
            processed_text = preprocess_text(text_input)
            
            # Analyze sentiment
            result = analyze_sentiment(processed_text)
            
            # Create separate blocks for each metric
            col1, col2, col3 = st.columns(3)
            
            with col1:
                emoji_map = {
                    'VERY POSITIVE': '😄',
                    'POSITIVE': '🙂',
                    'NEUTRAL': '😐',
                    'NEGATIVE': '🙁',
                    'VERY NEGATIVE': '😢'
                }
                emoji = emoji_map.get(result['label'], '😐')
                st.markdown(f"""
                <div class="metric-block sentiment-block">
                    <div class="metric-title">Sentiment</div>
                    <div class="sentiment-emoji">{emoji}</div>
                    <div class="sentiment-label">{result['label']}</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                confidence = result['confidence'] * 100
                st.markdown(f"""
                <div class="metric-block confidence-block">
                    <div class="metric-title">Confidence</div>
                    <div class="confidence-value">{round(confidence, 2)}%</div>
                    <div style="color: #7f8c8d; font-size: 0.9em; text-align: center; margin-top: 5px;">
                        Subjectivity: {round(result['subjectivity'] * 100, 2)}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                words = word_tokenize(processed_text)
                st.markdown(f"""
                <div class="metric-block stats-block">
                    <div class="metric-title">Analysis Stats</div>
                    <div style="display: flex; justify-content: space-between; margin-top: 15px;">
                        <div>
                            <div style="color: #7f8c8d; font-size: 0.9em;">Raw Polarity</div>
                            <div class="stats-value">{round(result['raw_polarity'], 3)}</div>
                        </div>
                        <div>
                            <div style="color: #7f8c8d; font-size: 0.9em;">Words</div>
                            <div class="stats-value">{len(words)}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            # Additional Analysis Tabs with enhanced styling
            tab1, tab2 = st.tabs(["🔍 Detailed Analysis", "📊 Visualizations"])
            
            with tab1:
                if show_intensity:
                    intensity = analyze_sentiment(processed_text)
                    st.markdown("### Sentiment Intensity")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("""
                        <div class="metric-card">
                            <h3>Polarity</h3>
                            <h2>{:.2f}</h2>
                        </div>
                        """.format(intensity['score']), unsafe_allow_html=True)
                    with col2:
                        st.markdown("""
                        <div class="metric-card">
                            <h3>Label</h3>
                            <h2>{}</h2>
                        </div>
                        """.format(intensity['label']), unsafe_allow_html=True)
                    
                    # Enhanced highlighted text
                    st.markdown("### Highlighted Text Analysis")
                    highlighted_text = highlight_sentiment_words(text_input)
                    st.markdown(f"""
                    <div class="highlighted-text-container">
                        {highlighted_text}
                    </div>
                    """, unsafe_allow_html=True)
            
            with tab2:
                # Enhanced sentiment visualization
                sentiment_data = pd.DataFrame({
                    'Sentiment': [result['label']],
                    'Confidence': [result['score']]
                })
                
                fig = px.bar(sentiment_data, x='Sentiment', y='Confidence', 
                            title='Sentiment Analysis Results',
                            color='Sentiment',
                            color_discrete_map={
                                'POSITIVE': '#2ecc71',
                                'NEGATIVE': '#e74c3c',
                                'NEUTRAL': '#3498db'
                            })
                fig.update_layout(
                    height=400,
                    showlegend=False,
                    xaxis_title="",
                    yaxis_title="Confidence",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(size=14)
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Enhanced word cloud
                st.markdown("### Word Cloud")
                st.markdown('<div class="word-cloud-container">', unsafe_allow_html=True)
                wordcloud = WordCloud(
                    width=800, 
                    height=400, 
                    background_color='white',
                    colormap='RdYlGn',
                    max_words=100,
                    contour_width=3,
                    contour_color='steelblue'
                ).generate(processed_text)
                st.image(wordcloud.to_array())
                st.markdown('</div>', unsafe_allow_html=True)
        
        except Exception as e:
            st.error(f"Error during analysis: {str(e)}")
            logger.error(f"Analysis error: {str(e)}")

# Batch Analysis
st.markdown("---")
st.header("📁 Batch Analysis")

uploaded_file = st.file_uploader("Upload a CSV file with a 'text' column", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        if "text" not in df.columns:
            st.error("CSV must contain a 'text' column.")
        else:
            if st.button("Analyze Batch"):
                with st.spinner("Analyzing batch data..."):
                    try:
                        # Preprocess text
                        df['processed_text'] = df['text'].apply(preprocess_text)
                        
                        # Analyze sentiment
                        results = [analyze_sentiment(text) for text in df['processed_text']]
                        df['sentiment'] = [r['label'] for r in results]
                        df['confidence'] = [r['score'] for r in results]
                        
                        # Create tabs for different visualizations
                        tab1, tab2, tab3 = st.tabs(["📊 Distribution", "📈 Trends", "📄 Data"])
                        
                        with tab1:
                            # Sentiment distribution
                            fig = px.pie(df, names="sentiment", title="Sentiment Distribution",
                                       color_discrete_sequence=px.colors.qualitative.Set2)
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Confidence distribution
                            fig = px.histogram(df, x="confidence", color="sentiment",
                                            title="Confidence Distribution",
                                            color_discrete_sequence=px.colors.qualitative.Set2)
                            st.plotly_chart(fig, use_container_width=True)
                        
                        with tab2:
                            # Time series analysis if date column exists
                            if "date" in df.columns:
                                df["date"] = pd.to_datetime(df["date"])
                                df = df.sort_values("date")
                                
                                # Sentiment over time
                                fig = px.line(df, x="date", y="confidence", color="sentiment",
                                            title="Sentiment Trend Over Time",
                                            color_discrete_sequence=px.colors.qualitative.Set2)
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.info("No date column found for trend analysis")
                        
                        with tab3:
                            st.dataframe(df)
                            
                            # Download button
                            csv = df.to_csv(index=False).encode("utf-8")
                            st.download_button(
                                "Download Results as CSV",
                                csv,
                                "sentiment_results.csv",
                                "text/csv"
                            )
                    except Exception as e:
                        st.error(f"Error during batch analysis: {str(e)}")
                        logger.error(f"Batch analysis error: {str(e)}")
    except Exception as e:
        st.error(f"Error reading CSV file: {str(e)}")
        logger.error(f"CSV reading error: {str(e)}")

# Footer
st.markdown("---")
st.caption("Built with ❤️ using TextBlob + Streamlit | Last updated: " + datetime.now().strftime("%Y-%m-%d")) 