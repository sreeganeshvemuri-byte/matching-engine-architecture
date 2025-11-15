# Explainable Matching Engine System Design

## Executive Summary
A multi-layered matching system that learns from three feedback loops (onboarding, match feedback, post-date) to maximize match success probability with full explainability.

---

## 1. System Architecture Overview

### Core Components:
1. **Data Collection Layer** - Captures user preferences and feedback
2. **Feature Engineering Pipeline** - Transforms raw data into ML features
3. **Multi-Model Matching Engine** - Generates match scores
4. **Explainability Engine** - Provides interpretable match reasons
5. **Feedback Loop System** - Continuous learning from user interactions
6. **A/B Testing Framework** - Validates model improvements

---

## 2. Data Collection Layer

### 2.1 Onboarding Questions (3 Categories)

#### A. Core Values & Life Goals (8 questions)
1. **Family Planning**: "What's your stance on having children?"
   - Options: Want children (soon/eventually), Don't want, Undecided, Have children
   
2. **Career Ambition**: "How would you describe your career drive?"
   - Scale: 1-5 (Work-life balance focused → Career is primary focus)
   
3. **Living Preference**: "Where do you see yourself living long-term?"
   - Urban core, Suburbs, Rural, Flexible/Nomadic
   
4. **Religious/Spiritual**: "How important is religion/spirituality in your life?"
   - Scale: 1-5 (Not important → Extremely important)
   
5. **Political Alignment**: "Rate your political views"
   - Scale: 1-7 (Very progressive → Very conservative) + option to skip
   
6. **Financial Philosophy**: "Your approach to finances:"
   - Spender, Balanced, Saver, Investor-focused
   
7. **Relationship Timeline**: "What are you looking for?"
   - Casual dating, Serious relationship, Marriage-minded, Open to see
   
8. **Deal Breakers**: "What are absolute deal-breakers for you?" (Multi-select)
   - Smoking, Substance use, Different religion, Different politics, No ambition, etc.

#### B. Personality & Lifestyle (10 questions)
9. **Social Energy**: "How do you recharge?"
   - Introvert (1) ←→ Extrovert (5)
   
10. **Activity Level**: "Describe your typical weekend:"
    - Multiple choice with activity levels (hiking, Netflix, socializing, etc.)
    
11. **Communication Style**: "In relationships, I prefer:"
    - Direct & immediate communication vs. Need time to process
    
12. **Conflict Resolution**: "During disagreements, I typically:"
    - Discuss immediately, Need space first, Avoid confrontation, Seek compromise
    
13. **Adventure vs. Routine**: Scale 1-5
    - Love routine & predictability → Crave novelty & adventure
    
14. **Physical Affection**: "How important is physical touch/affection?"
    - Scale: 1-5 (Low need → High need)
    
15. **Humor Style**: "What makes you laugh?" (Multi-select)
    - Witty banter, Sarcasm, Silly/goofy, Dark humor, Slapstick
    
16. **Intellectual Compatibility**: "I enjoy deep conversations about:"
    - Philosophy, Science, Arts, Current events, Pop culture, Not really my thing
    
17. **Emotional Expression**: "I express emotions:"
    - Openly and frequently, Selectively, Prefer to keep private
    
18. **Independence Level**: "In relationships, I need:"
    - Lots of together time vs. Strong independence + personal space

#### C. Interest & Compatibility Indicators (7 questions)
19. **Hobbies**: "Select your top 5 interests" (From 40+ options)
    - Sports, Reading, Gaming, Travel, Cooking, Music, Art, Fitness, etc.
    
20. **Entertainment Preferences**: Rate your interest (1-5)
    - Movies, Theater, Concerts, Sports events, Museums, Bars/Clubs
    
21. **Pet Preference**: 
    - Love dogs, Love cats, Love both, Allergic/no pets, Other pets
    
22. **Food Adventurousness**: "When trying new restaurants:"
    - Stick to favorites, Open to new cuisines, Adventurous eater
    
23. **Fitness/Health**: "Physical health/fitness in my life is:"
    - Scale: 1-5 (Not a priority → Central to my lifestyle)
    
24. **Learning Style**: "I prefer to learn/grow through:"
    - Reading/research, Experiences, Conversations, Structured courses
    
25. **Travel Style**: "When traveling, I prefer:"
    - Luxury/comfort, Budget/backpacking, Cultural immersion, Adventure sports

### 2.2 Match Feedback Questions

When a user **rejects** a match, ask 1-2 targeted questions:

**Primary Question**: "What was the main reason?" (Single select)
- Not physically attracted
- Profile doesn't align with my values
- Different life goals
- Lifestyle incompatibility
- Distance too far
- Something felt off (can't pinpoint)
- Other

**Follow-up (based on primary answer)**:

If "Values/Life Goals":
- "Which specific area was the dealbreaker?"
  - Family planning, Religion, Politics, Career ambition, Financial philosophy

If "Lifestyle":
- "What aspect of their lifestyle doesn't fit?"
  - Social activity level, Adventure vs. routine, Health/fitness focus, Interest alignment

If "Physical attraction":
- "Would you be open to similar profiles in the future?" (Binary - helps calibrate physical preference learning)

**GenAI Enhancement**: Use LLM to analyze free-text responses (if provided) and extract:
- Sentiment analysis
- Hidden preferences
- Pattern recognition across rejections

### 2.3 Post-Date Feedback

**Immediate Post-Date Survey** (sent 24 hours after scheduled date):

1. **Date Confirmation**: "Did you meet [Name]?"
   - Yes → Continue survey
   - No → Ask reason: (They cancelled, I cancelled, Mutual, Couldn't schedule)

2. **Overall Experience**: "How was your date?" 
   - Scale: 1-5 stars

3. **Connection Quality**: "Rate these aspects:" (1-5 for each)
   - Physical chemistry
   - Conversation flow
   - Shared values
   - Sense of humor compatibility
   - Emotional connection
   - Could see a future together

4. **Prediction Accuracy**: "Our match prediction was [X]%. How accurate was that?"
   - Spot on, Overestimated, Underestimated

5. **Specific Feedback**: "What worked well?" (Multi-select)
   - Great conversation, Similar interests, Physical attraction, Values aligned, Fun activities, Natural chemistry

6. **What Didn't Work**: "Any areas that didn't click?" (Multi-select + optional text)
   - Conversation was flat, No physical spark, Different values than expected, Personality mismatch, Other

7. **Next Steps**: "Would you like to see [Name] again?"
   - Yes, definitely → Notify matching engine to boost similar profiles
   - Maybe → Keep in consideration pool
   - No → Ask: "What was the primary dealbreaker?" (Single select from list)

8. **Meta-Learning Question**: "What surprised you most compared to their profile?"
   - Free text (analyzed by GenAI to improve profile → reality calibration)

**GenAI Enhancement**: 
- Sentiment analysis on free-text responses
- Extract implicit factors (e.g., "they were nice but..." patterns)
- Identify mismatch between profile representation and reality

---

## 3. Feature Engineering Pipeline

### 3.1 Feature Categories

#### Explicit Features (Direct from questions):
- Demographics: Age, location, education, occupation
- Core values: Children, religion, politics, career
- Personality scores: Introvert/Extrovert, Adventure/Routine, etc.
- Interests vector: 40+ dimensional one-hot encoding
- Physical preferences: Height, build, etc.

#### Derived Features:
- **Compatibility Scores** (computed for each pair):
  - Value alignment score (weighted sum of core values match)
  - Lifestyle compatibility score
  - Interest overlap (Jaccard similarity)
  - Personality complement score (some traits should match, others complement)
  
#### Behavioral Features (from feedback):
- **User-level**:
  - Selectivity rate (% of matches accepted)
  - Response time patterns
  - Feedback sentiment trends
  - Deal-breaker strictness
  
- **Match-level**:
  - Historical match success rate for similar user pairs
  - Rejection reason patterns
  - Date outcome predictions

#### Learned Embeddings:
- **User Embeddings** (128-dim): 
  - Learned representation capturing latent preferences
  - Trained via collaborative filtering + content features
  
- **Preference Embeddings** (64-dim):
  - Specific to each user's "type" learned from their acceptances

---

## 4. Multi-Model Matching Engine

### 4.1 Model Architecture

**Stage 1: Candidate Generation (Fast, Broad)**
- **Purpose**: Filter 10k users → Top 500 candidates
- **Method**: 
  - Hard constraint filtering (deal-breakers, distance, age range)
  - Vector similarity search using user embeddings (FAISS/Annoy)
  - Approximate nearest neighbors in embedding space
- **Output**: 500 candidates

**Stage 2: Ranking Models (Ensemble)**
- **Purpose**: Rank 500 → Top 50 high-quality matches
- **Models**:
  
  1. **Gradient Boosting Model (XGBoost)** - Primary ranker
     - Input: All explicit + derived features
     - Target: Historical match success rate
     - Strengths: Captures non-linear interactions, handles mixed data types
     
  2. **Neural Collaborative Filtering**
     - User-User and Item-Item collaborative signals
     - Captures "users similar to you liked users similar to them"
     
  3. **Content-Based Deep Neural Network**
     - Multi-layer perceptron on explicit features
     - Separate towers for each user → concatenate → prediction
     - Twin-tower architecture
     
  4. **Preference Learning Model (Pairwise)**
     - Learns from user's accept/reject decisions
     - Ranks candidates based on past preference patterns
     
- **Ensemble**: Weighted average (weights learned via validation data)
  - XGBoost: 40%, NCF: 25%, DNN: 20%, Preference: 15%

**Stage 3: Calibration & Final Scoring**
- **Purpose**: Convert raw scores → calibrated probabilities
- **Method**: 
  - Isotonic regression or Platt scaling
  - Ensures scores represent true success probabilities
- **Output**: Top 10-20 matches with calibrated success probability (0-100%)

### 4.2 Success Probability Definition

**Match Success = Weighted combination of:**
- Both users accept the match: 30%
- Both agree to meet: 30%
- Date happens and both rate ≥4 stars: 40%

**Model predicts P(success) based on historical data**

---

## 5. Explainability Engine

### 5.1 SHAP-Based Feature Importance

For each match, compute SHAP values for top features:
- Shows which features contributed positively/negatively to match score
- Provides feature importance ranking

### 5.2 Natural Language Explanation Generation

**Template-Based + GenAI Enhancement**:

**Step 1**: Extract top contributing factors from SHAP
- Positive: ["Shared love of hiking (+12%)", "Similar family goals (+10%)", "Compatible humor styles (+8%)"]
- Negative: ["Different social energy levels (-5%)", "Distance (-3%)"]

**Step 2**: GenAI generates natural explanation:
```
Prompt Template:
"Generate a warm, personalized match explanation (2-3 sentences) for why [User A] and [User B] are a {score}% match. 

Key compatibility factors (with contribution):
{positive_factors}

Minor considerations:
{negative_factors}

User A's profile highlights: {profile_summary_A}
User B's profile highlights: {profile_summary_B}

Tone: Encouraging, specific, authentic. Avoid clichés."
```

**Example Output**:
> **78% Match with Sarah**
> 
> You both share a passion for outdoor adventures and have aligned goals for starting a family in the next few years. Your similar witty humor and love for trying new cuisines could make for great date conversations. While you're more introverted and she's more extroverted, this could actually complement each other well!
>
> **Why this score?**
> - ✅ Family planning alignment (+12%)
> - ✅ Shared interests: Hiking, Travel, Cooking (+10%)
> - ✅ Compatible values on career & lifestyle (+9%)
> - ⚖️ Different social energy (but can complement)

### 5.3 Comparative Explanations

"Sarah is in your top matches because compared to other profiles:
- 90th percentile for value alignment
- 85th percentile for interest overlap
- Top 15% for conversation compatibility"

---

## 6. Feedback Loop System

### 6.1 Real-Time Learning

**Online Learning Components**:

1. **Immediate Preference Updates**:
   - After each rejection: Update user's preference embedding
   - Use online gradient descent or contextual bandits
   - Adjust weights for rejected profile features

2. **A/B Testing Framework**:
   - Control: Current model
   - Treatment: New model with updated feedback
   - Metric: Accept rate, date completion rate, post-date satisfaction

### 6.2 Batch Re-training

**Weekly**:
- Retrain preference learning models with new feedback data
- Update user embeddings with latest interactions

**Monthly**:
- Full ensemble model retraining
- Feature engineering pipeline review
- Evaluate new features (A/B test)

### 6.3 Cold Start Problem

**For New Users** (limited data):
1. Rely heavily on explicit features from onboarding
2. Use content-based filtering (vs. collaborative)
3. Explore-exploit strategy:
   - 70% matches from content-based high-confidence
   - 30% diverse exploration to learn preferences quickly
4. After 5-10 match decisions: Transition to full model

**For Inactive Users** (returning after gap):
- Decay older feedback data (time-weighted)
- Prompt for preference refresh: "Your tastes might have changed. Update preferences?"

---

## 7. ML Model Training Strategy

### 7.1 Training Data Construction

**Positive Examples**:
- Both users accepted (weight: 0.3)
- Both went on date (weight: 0.6)
- Both rated ≥4 stars post-date (weight: 1.0)

**Negative Examples**:
- Either user rejected (weight: -0.5)
- Date happened but rated <3 stars (weight: -0.8)
- Both accepted but never scheduled date (weight: -0.3)

**Label**: Continuous score 0-1 representing success level

### 7.2 Loss Functions

- **XGBoost**: Log loss (binary classification) or MSE (regression)
- **Neural Models**: Binary cross-entropy with weighted samples
- **Pairwise Models**: BPR loss (Bayesian Personalized Ranking)

### 7.3 Evaluation Metrics

**Offline Metrics**:
- AUC-ROC: Ranking quality
- Calibration error: How well probabilities match reality
- NDCG@10: Ranking quality in top recommendations

**Online Metrics** (A/B tests):
- Match accept rate
- Date completion rate
- Average post-date rating
- User retention (do users keep coming back?)

---

## 8. System Workflow

### User Journey:
1. **Onboarding**: User completes 25 questions (10-15 min)
2. **Profile Creation**: GenAI helps write bio from answers
3. **Initial Matches**: See top 10 matches with explanations
4. **Swipe/Decision**: Accept or reject each match
   - Rejection → Quick feedback question
   - Acceptance → If mutual, chat unlocked
5. **Date Scheduling**: In-app or external
6. **Post-Date Feedback**: Both users provide feedback
7. **Continuous Learning**: Algorithm improves with each interaction

### Data Flow:
```
Onboarding → Feature Store → Matching Engine → Ranked Matches
     ↓                           ↑
Feedback ← User Interaction ←────┘
     ↓
ML Training Pipeline
     ↓
Updated Models → Deploy → Matching Engine
```

---

## 9. Technical Infrastructure

### 9.1 Data Storage
- **User Profiles**: PostgreSQL (structured data)
- **Embeddings**: Vector database (Pinecone/Milvus)
- **Feedback Events**: Time-series DB (InfluxDB) or data lake
- **Model Artifacts**: MLflow / S3

### 9.2 Serving Architecture
- **API Layer**: FastAPI / Flask for serving predictions
- **Caching**: Redis for frequently accessed matches
- **Model Serving**: TensorFlow Serving / TorchServe
- **Feature Store**: Feast / Tecton for feature management

### 9.3 ML Pipeline
- **Orchestration**: Airflow / Prefect
- **Training**: Kubernetes + GPU clusters
- **Monitoring**: Prometheus + Grafana for model drift
- **A/B Testing**: Statsig / Optimizely

---

## 10. Ethical Considerations & Bias Mitigation

### 10.1 Fairness Constraints
- **Demographic Parity**: Ensure no gender/race bias in matching rates
- **Feedback Loop Audit**: Prevent reinforcing existing biases
- **Transparency**: Users can see why they were/weren't matched

### 10.2 Privacy
- **Data Minimization**: Only collect necessary data
- **Anonymization**: Aggregate feedback, don't share individual reasons
- **User Control**: Can delete data, opt out of certain questions

### 10.3 Manipulation Prevention
- **Gaming Detection**: Identify users trying to game the system
- **Profile Authenticity**: Verify profiles, detect fake patterns

---

## 11. Key Innovations

1. **Multi-Stage Explainability**: Not just "why match" but "why this score"
2. **Closed Feedback Loops**: Three distinct learning signals (onboarding, match, post-date)
3. **Adaptive Questioning**: GenAI-driven follow-up questions based on patterns
4. **Calibrated Probabilities**: Scores represent true success likelihood
5. **Continuous Learning**: Real-time preference updates + batch retraining

---

## 12. Success Metrics (6-Month Goals)

- **Match Accept Rate**: >30% (vs. <20% typical)
- **Date Completion**: >60% of mutual matches
- **Post-Date Satisfaction**: >4.0 average rating
- **User Retention**: >70% return after first month
- **Calibration Error**: <5% (predicted vs. actual success)
- **Explanation Satisfaction**: >80% find explanations helpful

---

## 13. Future Enhancements

1. **Conversational AI Matching**: Chat with AI to refine preferences
2. **Date Activity Recommendations**: Suggest activities based on shared interests
3. **Relationship Health Tracking**: Post-match long-term feedback
4. **Video/Audio Preference Learning**: Analyze profile videos for additional signals
5. **Social Graph Integration**: Mutual friends, shared communities (with consent)
