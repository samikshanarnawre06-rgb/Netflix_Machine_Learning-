
import pandas as pd

def encode_data():

    # Load cleaned dataset
    df = pd.read_csv("outputs/netflix.csv")

    # Select categorical features
    categorical_columns = ['rating', 'listed_in']

    # Apply One-Hot Encoding
    encoded_df = pd.get_dummies(
        df,
        columns=categorical_columns,
        dtype=int
    )

    print("Original Dataset Shape:", df.shape)
    print("Encoded Dataset Shape:", encoded_df.shape)

    # Save encoded dataset
    encoded_df.to_csv(
        "outputs/netflix_encoded.csv",
        index=False
    )

    print("Data Encoding Completed!")

if __name__ == "__main__":
    encode_data()
