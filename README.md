 # Large-Scale Product Review Analytics and Sentiment Classification Using Hadoop and Machine Learning

## 1. Project Overview

Product Review Analytics is a Big Data Analytics project that processes large-scale customer product reviews to perform product rating aggregation and sentiment classification.

The project uses Hadoop HDFS for distributed data storage, Java MapReduce for product-wise rating analysis, Apache Spark for review preprocessing, and Machine Learning algorithms for classifying customer reviews into Positive, Neutral, and Negative sentiments.

A Streamlit dashboard provides an interactive interface for exploring model performance and predicting the sentiment of product reviews.

## 2. Problem Statement

E-commerce platforms generate millions of customer reviews containing valuable information about product quality and customer satisfaction.

Manually analyzing these reviews is difficult because of their large volume and unstructured textual content.

The project addresses the following problems:

- Processing large volumes of product review data.
- Calculating product-wise rating counts and average ratings.
- Extracting useful information from review text.
- Classifying customer opinions into sentiment categories.
- Comparing machine learning algorithms to identify an effective sentiment classification model.

## 3. Objectives

1. Process a large product review dataset using Big Data technologies.
2. Store review data using Hadoop Distributed File System (HDFS).
3. Implement a Java MapReduce program for product-wise rating aggregation.
4. Use Apache Spark for review preprocessing and sentiment label generation.
5. Extract text features using Word and Character TF-IDF.
6. Train and compare machine learning classification models.
7. Evaluate the final model using accuracy, precision, recall, and Macro F1-score.
8. Develop an interactive Streamlit dashboard for sentiment prediction and visualization.

## 4. Dataset Description

The project uses a large-scale product review dataset stored in Parquet format.

### Dataset files

| File | Records | Size |
|---|---:|---:|
| train-00010.parquet | 3,810,300 | 692 MB |
| train-00011.parquet | 3,810,300 | 759 MB |
| **Total** | **7,620,600** | **Approximately 1.5 GB** |

### Dataset attributes

The dataset contains review-related information, including:

- `rating` – Customer rating given to a product.
- `title` – Review title.
- `text` – Review content.
- `asin` – Product identifier.
- `parent_asin` – Parent product identifier.
- `user_id` – Customer identifier.
- `timestamp` – Review timestamp.
- `helpful_vote` – Number of helpful votes.
- `verified_purchase` – Indicates verified purchases.

The two Parquet files have slightly different image-related columns.

### Dataset format

- Original format: Parquet
- Total records: 7,620,600
- Total storage: Approximately 1.5 GB
- ML sample formats: CSV and JSON

**Dataset Source:** Hugging Face  
https://huggingface.co/datasets/gmongaras/Amazon-Reviews-2023

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Apache Hadoop | Big Data storage and processing |
| HDFS | Distributed file storage |
| Java | MapReduce implementation |
| Apache Spark | Review preprocessing |
| Python | Data processing and ML implementation |
| Pandas | Data handling |
| Scikit-learn | Machine learning and evaluation |
| TF-IDF | Text feature extraction |
| Logistic Regression | Final sentiment classification |
| Naive Bayes | Classification comparison |
| Random Forest | Classification comparison |
| Linear SVM | Classification comparison |
| Streamlit | Interactive dashboard |
| Matplotlib | Confusion matrix visualization |
| Git and GitHub | Version control and project hosting |

## 6. System Architecture

```text
             Product Review Dataset
                       |
                       v
              Parquet Input Files
                (7.62 Million)
                       |
                       v
                  Hadoop HDFS
                       |
             +---------+---------+
             |                   |
             v                   v
       Java MapReduce       Apache Spark
       Rating Analysis      Preprocessing
             |                   |
             v                   v
       Product-wise         Sentiment Labels
       Rating Count         and Review Text
       Average Rating             |
                                  v
                          Balanced ML Sample
                                  |
                                  v
                         TF-IDF Feature Extraction
                         Word + Character TF-IDF
                                  |
                                  v
                         Machine Learning Models
                                  |
                                  v
                         Model Evaluation
                                  |
                                  v
                         Final Sentiment Model
                                  |
                                  v
                         Streamlit Dashboard
```

## 7. Project Implementation

### 7.1 Dataset Storage Using HDFS

The original Parquet review files are stored in HDFS to support Big Data processing.

The Spark preprocessing script reads the review data from:

```text
hdfs://localhost:9000/product_review_analytics/input/*.parquet
```

### 7.2 Hadoop MapReduce – Product Rating Analysis

The Java program `ProductRatingAnalysis.java` implements a Mapper and Reducer.

**Mapper operation:**

1. Reads tab-separated product and rating records.
2. Extracts the product ID.
3. Converts the rating into a numerical value.
4. Emits the product ID as the key and rating as the value.

**Mapper output:**

```text
(Product_ID, Rating)
```

**Reducer operation:**

1. Groups ratings belonging to the same product.
2. Calculates the total number of ratings.
3. Calculates the sum of ratings.
4. Computes the average rating.

Average rating:

```text
Average Rating = Sum of Ratings / Number of Ratings
```

**Reducer output:**

```text
Product_ID    Rating_Count    Average_Rating
```

The program is implemented using Hadoop's Mapper, Reducer, Job, and FileInputFormat/FileOutputFormat classes.

Note: The Java implementation expects tab-separated input. The original Parquet files are not directly accepted by this Java program. The corresponding prepared TSV input and successful MapReduce execution output should be included as evidence when available.

### 7.3 Review Preprocessing Using Apache Spark

The Python script `prepare_ml_sample.py` uses PySpark.

Main operations:

1. Reads Parquet review records from HDFS.
2. Generates sentiment labels from numerical ratings.
3. Combines review title and review text.
4. Removes empty review records.
5. Limits review text to 500 characters.
6. Samples reviews from the three sentiment classes.
7. Writes the processed sample in JSON format.

### Sentiment Label Generation

| Rating | Sentiment |
|---|---|
| 1–2 | Negative |
| 3 | Neutral |
| 4–5 | Positive |

The sampling logic targets up to 10,000 reviews from each sentiment class, producing a balanced sample of up to 30,000 records.

Spark is configured with `local[2]` execution mode in this implementation.

### 7.4 Text Feature Extraction

The project uses TF-IDF (Term Frequency–Inverse Document Frequency) to convert review text into numerical features.

Two types of TF-IDF features are extracted:

**Word TF-IDF**

- Uses word-level features.
- Considers unigrams and bigrams.
- Removes English stop words.
- Uses a maximum of 10,000 features.

**Character TF-IDF**

- Uses character-level features.
- Considers character sequences of lengths 3 to 5.
- Uses a maximum of 10,000 features.

The two feature representations are combined using Scikit-learn's `FeatureUnion`.

### 7.5 Machine Learning Models

The following models and configurations were evaluated:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Random Forest
4. Linear Support Vector Machine
5. Combined Word and Character TF-IDF with Logistic Regression

Hyperparameter tuning was performed for Logistic Regression using different values of the regularization parameter `C`.

### 7.6 Final Model Selection

The final evaluation script divides the dataset into:

| Dataset portion | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

Stratified splitting is used to maintain class proportions.

The best Logistic Regression configuration is selected using validation Macro F1-score.

The final model is retrained using the combined training and validation data and evaluated on the untouched test dataset.

## 8. Model Evaluation and Results

### 8.1 Initial Model Comparison

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Naive Bayes | 68.15% | 68.33% | 68.15% | 68.23% |
| Logistic Regression | 68.13% | 67.94% | 68.13% | 68.02% |
| Random Forest | 62.93% | 63.26% | 62.93% | 63.06% |

Naive Bayes achieved the highest accuracy in the initial model comparison.

### 8.2 Improved Model Comparison

The models were further evaluated using different hyperparameter configurations.

The best result in this experiment was obtained using Logistic Regression with C = 0.5.

| Model configuration | Accuracy | F1-score |
|---|---:|---:|
| Logistic Regression (C=0.5) | 68.88% | 68.87% |
| Logistic Regression (C=1.0) | 68.40% | 68.35% |
| Naive Bayes (alpha=1.0) | 68.27% | 68.33% |
| Linear SVM (C=0.5) | 67.53% | 67.33% |
| Linear SVM (C=1.0) | 66.92% | 66.78% |

### 8.3 TF-IDF Experiment

Different text feature extraction techniques were compared.

| Feature extraction method | Accuracy | F1-score |
|---|---:|---:|
| Word TF-IDF | 68.88% | 68.87% |
| Character TF-IDF | 73.92% | 73.98% |
| Combined Word + Character TF-IDF | 74.70% | 74.76% |

The combined Word and Character TF-IDF representation achieved the best performance in this experiment.

### 8.4 Hyperparameter Tuning

The regularization parameter `C` was tuned using different values.

| C | Accuracy | Precision | Recall | F1-score |
|---:|---:|---:|---:|---:|
| 0.1 | 74.05% | 74.23% | 74.05% | 74.11% |
| 0.25 | 74.63% | 74.80% | 74.63% | 74.71% |
| 0.5 | 74.70% | 74.84% | 74.70% | 74.76% |
| 0.75 | 74.65% | 74.79% | 74.65% | 74.71% |
| 1.0 | 74.50% | 74.60% | 74.50% | 74.55% |

This separate tuning experiment achieved its best result with C = 0.5.

### 8.5 Final Validation Results

The final evaluation pipeline selected the best model using validation Macro F1.

| C | Validation Accuracy | Validation Macro F1 |
|---:|---:|---:|
| 0.1 | 74.64% | 74.71% |
| 0.25 | **74.82%** | **74.92%** |
| 0.5 | 74.67% | 74.74% |
| 0.75 | 74.47% | 74.56% |
| 1.0 | 74.33% | 74.42% |

The selected value was C = 0.25.

### 8.6 Final Test Results

The final model was evaluated on the untouched test dataset.

| Evaluation metric | Result |
|---|---:|
| Selected C | 0.25 |
| Accuracy | **74.27%** |
| Macro Precision | 74.43% |
| Macro Recall | 74.27% |
| Macro F1-score | **74.32%** |

**Best final model:** Logistic Regression with combined Word and Character TF-IDF features.

## 9. Results and Visualizations

The project stores its evaluation results and visualizations in the `results/` directory.

Important result files:

| File | Description |
|---|---|
| `model_comparison.csv` | Initial model comparison |
| `improved_model_comparison.csv` | Improved model comparison |
| `tfidf_experiment_results.csv` | Word and Character TF-IDF comparison |
| `combined_tfidf_results.csv` | Combined feature evaluation |
| `combined_tuning_results.csv` | Hyperparameter tuning results |
| `final_validation_results.csv` | Final validation scores |
| `final_test_metrics.csv` | Final test evaluation |
| `final_confusion_matrix.png` | Final classification confusion matrix |

The confusion matrix provides a visual representation of correct and incorrect predictions for Negative, Neutral, and Positive reviews.

## 10. Project Structure

```text
ProductReviewAnalytics/
│
├── app.py
│
├── code/
│   ├── ProductRatingAnalysis.java
│   ├── product-rating-analysis.jar
│   ├── prepare_ml_sample.py
│   ├── train_models.py
│   ├── improve_models.py
│   ├── tfidf_experiment.py
│   ├── combined_tfidf.py
│   ├── tune_combined.py
│   └── final_evaluation.py
│
├── dataset/
│   ├── train-00010.parquet
│   ├── train-00011.parquet
│   ├── ml_sample_csv/
│   └── ml_sample_json/
│
├── models/
│   ├── naive_bayes.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── best_tfidf_model.pkl
│   ├── combined_tfidf_model.pkl
│   └── final_sentiment_model.pkl
│
├── results/
│   ├── model_comparison.csv
│   ├── improved_model_comparison.csv
│   ├── tfidf_experiment_results.csv
│   ├── combined_tfidf_results.csv
│   ├── combined_tuning_results.csv
│   ├── final_validation_results.csv
│   ├── final_test_metrics.csv
│   └── final_confusion_matrix.png
│
├── screenshots/
│
└── README.md
```

## 11. Execution Environment

The project was developed using the following environment:

- Operating System: Ubuntu on WSL
- Programming Language: Python and Java
- Hadoop: Apache Hadoop
- Distributed Storage: HDFS
- Data Processing: Apache Spark (local execution mode)
- Machine Learning: Scikit-learn
- Dashboard: Streamlit

## 12. How to Run the Project

### Step 1: Clone the repository

```bash
git clone https://github.com/Yakshitha-02/Product-Review-Analytics.git

cd Product-Review-Analytics
```

### Step 2: Create and activate a virtual environment

```bash
python3 -m venv venv

source venv/bin/activate
```

### Step 3: Install required dependencies

Install the Python dependencies used by the project:

```bash
pip install pandas numpy pyarrow pyspark scikit-learn matplotlib joblib streamlit
```

### Step 4: Start Hadoop services

Start the Hadoop services using the configured Hadoop environment:

```bash
start-dfs.sh
start-yarn.sh
```

### Step 5: Upload the dataset to HDFS

Create the HDFS input directory:

```bash
hdfs dfs -mkdir -p /user/product_review_analytics/input
```

Upload the Parquet files:

```bash
hdfs dfs -put dataset/*.parquet /user/product_review_analytics/input/
```

The Spark script must use an HDFS path matching the configured dataset location.

### Step 6: Run Spark preprocessing

```bash
spark-submit code/prepare_ml_sample.py
```

This generates the processed JSON sample in `dataset/ml_sample_json`.

### Step 7: Train and evaluate the final model

```bash
python code/final_evaluation.py
```

The script generates the final model, evaluation CSV files, and confusion matrix.

### Step 8: Run the Streamlit dashboard

```bash
streamlit run app.py
```

Open the local Streamlit address displayed in the terminal.

**Note:** The Java MapReduce program requires prepared tab-separated input containing product IDs and ratings. Its execution should be performed with the corresponding HDFS input and output directories configured.

## 13. Limitations

1. Spark preprocessing currently uses local execution with two worker threads rather than a distributed Spark cluster.
2. The machine learning sample is smaller than the original dataset.
3. Sentiment labels are generated from numerical ratings and may not always reflect the actual meaning of review text.
4. Neutral sentiment can be difficult to distinguish from positive and negative opinions.
5. The Java MapReduce program expects tab-separated input, requiring conversion from the original Parquet format.
6. Model performance depends on the quality and representativeness of the training sample.

## 14. Future Enhancements

- Execute Spark jobs on a distributed cluster.
- Integrate the Parquet-to-TSV conversion and MapReduce workflow.
- Explore larger training samples.
- Experiment with advanced NLP models such as BERT.
- Improve neutral sentiment classification.
- Add product-category-wise sentiment analysis.
- Develop additional dashboard visualizations.
- Deploy the dashboard to a cloud platform.

## 15. Conclusion

The Product Review Analytics project demonstrates how Big Data technologies and Machine Learning can be combined to analyze large-scale customer reviews.

Hadoop HDFS provides the storage layer, Java MapReduce implements product-wise rating aggregation, and Apache Spark performs review preprocessing.

Multiple machine learning approaches were evaluated using Word and Character TF-IDF representations. The final Logistic Regression model achieved **74.27% accuracy and 74.32% Macro F1-score** on the held-out test dataset.

The project provides an integrated approach to product rating analysis and customer sentiment classification.

## 16. Author and Repository

**Project:** Product Review Analytics Using Hadoop and Machine Learning

**GitHub Repository:**  
https://github.com/Yakshitha-02/Product-Review-Analytics

**Author:** Yakshitha Senapathi
