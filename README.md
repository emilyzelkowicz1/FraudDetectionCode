first
pip install pandas numpy scikit-learn pyarrow

second
make sure paysim is in data/raw and called paysim.csv

third
test data
python src/data.py

takes a long time but expected output:
y_train: 629,145 rows, 685 frauds
y_val: 209,715 rows, 229 frauds
y_test: 209,715 rows, 228 frauds