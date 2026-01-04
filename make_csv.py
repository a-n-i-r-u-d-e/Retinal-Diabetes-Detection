import os
import pandas as pd

def create_csv(root_dir, output_csv):
    """
    root_dir: path to train/, val/ or test/
    output_csv: where to save the csv
    """
    rows = []

    for grade in range(5):  # folders 0,1,2,3,4
        folder = os.path.join(root_dir, str(grade))
        for img_name in os.listdir(folder):
            img_path = os.path.join(folder, img_name)
            rows.append([img_path, grade, None])  # multiclass label (0–4)

    df = pd.DataFrame(rows, columns=["img_path", "diabetes_label", "heart_label"])
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df)} entries to {output_csv}")


if __name__ == "__main__":
    create_csv("data/train", "data/train_diabetes.csv")
    create_csv("data/val", "data/val_diabetes.csv")
    create_csv("data/test", "data/test_diabetes.csv")
