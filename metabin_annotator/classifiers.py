class Classifier:
    def __init__(self, model):
        self.model = model

    def train(self, training_data, labels):
        """
        Train the classifier using the provided training data and labels.
        """
        self.model.fit(training_data, labels)

    def predict(self, data):
        """
        Predict the class labels for the given data.
        """
        return self.model.predict(data)

    def evaluate(self, test_data, test_labels):
        """
        Evaluate the classifier's performance on the test data.
        """
        predictions = self.predict(test_data)
        accuracy = (predictions == test_labels).mean()
        return accuracy

def load_classifier(classifier_type, **kwargs):
    """
    Load a classifier based on the specified type and parameters.
    """
    if classifier_type == 'random_forest':
        from sklearn.ensemble import RandomForestClassifier
        return Classifier(RandomForestClassifier(**kwargs))
    elif classifier_type == 'svm':
        from sklearn.svm import SVC
        return Classifier(SVC(**kwargs))
    else:
        raise ValueError(f"Unknown classifier type: {classifier_type}")