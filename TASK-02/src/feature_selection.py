
import pandas as pd

def select_features():

    # Load cleaned dataset
    df = pd.read_csv("outputs/netflix.csv")

    # Select input features
    X = df[['release_year', 'rating', 'duration', 'listed_in']]

    # Select target variable
    y = df['type']

    print("Input Features (X):")
    print(X.head())

    print("\nTarget Variable (y):")
    print(y.head())

    print("\nFeature selection completed!")

if __name__ == "__main__":
    select_features()