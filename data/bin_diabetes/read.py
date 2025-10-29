from scipy.io import arff
import pandas as pd

read.arff('C:\\Users\\jiaren\\source\\guide-gb-test\\dataset_')
data, meta = arff.loadarff(r"c:\Users\jiaren\source\guide-gb-test\dataset_")
df = pd.DataFrame(data)
df.head()
df.to_csv('diabetes.csv', index=False)