# Dataset Instructions

This project expects a dataset in the `data/raw/` folder.

## Recommended filename
- `data/raw/gender_text.csv`

## Preferred columns
- `name`: the name or username text used for prediction
- `gender`: the target label (`Male`, `Female`, `M`, `F`, `0`, `1`)
- `text`: optional text field for profile description, bio, comments, or username

## Example formats
| name       | gender | text                          |
|------------|--------|-------------------------------|
| Alice      | Female | loves cooking and travel      |
| john_smith | Male   | gamer, coder, and coffee fan   |

## Dataset sources
1. Kaggle: search for `name gender classification` or `gender detection dataset`
2. Public GitHub repositories that publish gender-labeled text CSVs
3. UCI / open ML repositories with name-based gender labels

## How to use
1. Download the dataset to `data/raw/`
2. Keep the file name `gender_text.csv` or update `src/config.py`
3. Run preprocessing and training scripts after the dataset is available
