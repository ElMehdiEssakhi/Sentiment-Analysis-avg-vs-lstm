# Sentiment Analysis: Average Embeddings vs. LSTM

This project explores and compares two different neural network architectures for Natural Language Processing (NLP): a simple **Average Embedding Model** and a **Long Short-Term Memory (LSTM) Model**. 

Using the IMDB movie reviews dataset, this project demonstrates how text is preprocessed, tokenized, and classified into positive or negative sentiments. More importantly, it highlights the structural strengths and weaknesses of different NLP approaches, specifically focusing on how sequence and context are handled.

##  Project Structure

The project is divided into three main Jupyter Notebooks:

1. **`Sentiment Analysis Embeddings Averaging.ipynb`**
   * Builds a simple feedforward neural network that averages word embeddings (Mean Pooling).
   * **Pros:** Fast to train, easy to implement, lightweight.
   * **Cons:** Takes a "Bag of Words" approach. It ignores word order and fails to capture sequential context (e.g., negations like "not good").

2. **`Sentiment_Analysis_LSTM.ipynb`**
   * Builds a Recurrent Neural Network using an LSTM architecture.
   * Reads text sequentially, updating a "hidden state" (memory) with each word.
   * **Pros:** Understands word order, captures context, and handles negations effectively.
   * **Cons:** Computationally expensive and takes longer to train.
   * **Note on Training:** Due to the heavier computational requirements of recurrent networks, **this LSTM model was trained on Google Colab using CUDA (GPU acceleration)**. 

3. **`compare.ipynb`**
   * Loads the saved weights (`.pth` files) of both trained models.
   * Runs a side-by-side inference comparison using a purposely deceptive "trick" review.
   * Demonstrates practically how the Average Embedding model gets tricked by positive vocabulary, while the LSTM successfully understands the overall negative context of the sequence.

##  Dependencies

To run these notebooks locally, you will need Python installed along with the following libraries:

* `torch` (PyTorch)
* `pandas`
* `matplotlib`
* `scikit-learn`
* `numpy`
* `tqdm` (For progress bars during training)

You can install the required packages using pip:

```bash
pip install torch pandas matplotlib scikit-learn numpy tqdm