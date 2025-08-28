# Q: Decision Tree on Synthetic Dataset

## (a) Usage of Decision Tree  
We trained our custom Decision Tree model on the given dataset, using **70% of the data for training** and **30% for testing**.  

**Results on Test Dataset:**  
- **Accuracy:** 0.90  
- **Per-class Precision:**  
  - Class 0: 0.9091  
  - Class 1: 0.8947  
- **Per-class Recall:**  
  - Class 0: 0.8333  
  - Class 1: 0.9444  

**Observation:**  
The model achieves high accuracy, with precision and recall values showing that both classes are well represented. Slightly lower recall for class 0 indicates some misclassifications, but overall performance is strong.



## (b) Cross-validation and Optimum Depth  
We performed **5-fold cross-validation** on the dataset, and using **nested cross-validation**, we determined the optimum tree depth.  

**Results of Outer Folds:**  
- Outer fold best depth=2, test accuracy=0.950  
- Outer fold best depth=2, test accuracy=0.800  
- Outer fold best depth=2, test accuracy=0.950  
- Outer fold best depth=2, test accuracy=0.950  
- Outer fold best depth=5, test accuracy=0.900  

**Summary:**  
- Best depths across folds: [2, 2, 2, 2, 5]  
- **Optimum Depth (mode): 2**  

**Observation:**  
- The tree depth of **2** was most frequently optimal, suggesting that a shallow tree generalizes best for this dataset.  
- Deeper trees (e.g., depth=5) slightly improved accuracy in one fold but were less consistent across folds.  
- These results are consistent with theoretical expectations: deeper trees increase variance, while shallower trees balance bias and variance better.


