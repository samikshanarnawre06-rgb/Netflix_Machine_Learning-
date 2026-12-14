
import pandas as pd
from sklearn.model_selection import train_test_split

def split_data():

    # Load encoded dataset
    df = pd.read_csv("outputs/netflix_encoded.csv")

    # Separate input and target
    X = df.drop(columns=['type', 'show_id', 'title',
                         'director', 'country', 'date_added'])

    y = df['type']

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Training Data:", X_train.shape)
    print("Testing Data:", X_test.shape)

    print("Train-Test Split Completed!")

if __name__ == "__main__":
    split_data()
