from abc import ABC, abstractmethod

class BaseIDSModel(ABC):
    """
    Base class for Explainable Network Intrusion Detection models.
    Provides a standard scikit-learn like interface for easy plug-and-play.
    """
    
    @abstractmethod
    def fit(self, X, y, **kwargs):
        """
        Train the model.
        """
        pass
        
    @abstractmethod
    def predict(self, X):
        """
        Predict labels for the input samples.
        Returns array of class labels.
        """
        pass
        
    @abstractmethod
    def predict_proba(self, X):
        """
        Predict probabilities for the input samples.
        Returns array of probabilities for each class.
        """
        pass
        
    @abstractmethod
    def save(self, filepath):
        """
        Save model weights/states to disk.
        """
        pass
        
    @abstractmethod
    def load(self, filepath):
        """
        Load model weights/states from disk.
        """
        pass
