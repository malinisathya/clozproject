"""
Evaluation & Metrics Module
Provides comprehensive evaluation metrics and visualization
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Evaluator:
    """Comprehensive evaluation for multimodal fake news detection"""
    
    def __init__(self, class_names: Optional[List[str]] = None, threshold: float = 0.5):
        """Initialize evaluator
        
        Args:
            class_names: List of class names
            threshold: Classification threshold
        """
        self.class_names = class_names or ['Real', 'Fake']
        self.threshold = threshold
        self.results = {}
        
    def evaluate(self, 
                 predictions: List[int], 
                 labels: List[int],
                 probabilities: Optional[List[float]] = None) -> Dict[str, Any]:
        """Evaluate predictions against true labels
        
        Args:
            predictions: List of predicted labels
            labels: List of true labels
            probabilities: List of prediction probabilities (for ROC AUC)
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Basic metrics
        accuracy = accuracy_score(labels, predictions)
        precision = precision_score(labels, predictions, average='weighted', zero_division=0)
        recall = recall_score(labels, predictions, average='weighted', zero_division=0)
        f1 = f1_score(labels, predictions, average='weighted', zero_division=0)
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': confusion_matrix(labels, predictions).tolist(),
            'classification_report': classification_report(
                labels, predictions, 
                target_names=self.class_names, 
                zero_division=0
            )
        }
        
        # ROC AUC if probabilities provided
        if probabilities is not None:
            try:
                if len(set(labels)) == 2:  # Binary classification
                    auc = roc_auc_score(labels, probabilities)
                    results['roc_auc'] = auc
                    
                    # ROC curve data
                    fpr, tpr, _ = roc_curve(labels, probabilities)
                    results['roc_curve'] = {
                        'fpr': fpr.tolist(),
                        'tpr': tpr.tolist()
                    }
                else:  # Multi-class
                    auc = roc_auc_score(labels, probabilities, multi_class='ovr')
                    results['roc_auc'] = auc
            except Exception as e:
                logger.warning(f"Could not calculate ROC AUC: {e}")
                
        self.results = results
        return results
    
    def print_results(self):
        """Print evaluation results"""
        if not self.results:
            logger.warning("No results to display. Run evaluate() first.")
            return
            
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        print(f"Accuracy:  {self.results['accuracy']:.4f}")
        print(f"Precision: {self.results['precision']:.4f}")
        print(f"Recall:    {self.results['recall']:.4f}")
        print(f"F1 Score:  {self.results['f1']:.4f}")
        
        if 'roc_auc' in self.results:
            print(f"ROC AUC:   {self.results['roc_auc']:.4f}")
            
        print("\nClassification Report:")
        print(self.results['classification_report'])
        print("="*50 + "\n")
        
    def save_results(self, output_dir: str, filename: str = 'evaluation_results.json'):
        """Save evaluation results to JSON
        
        Args:
            output_dir: Directory to save results
            filename: Output filename
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Remove non-serializable items
        serializable_results = {}
        for key, value in self.results.items():
            if key != 'classification_report':
                serializable_results[key] = value
            else:
                serializable_results[key] = str(value)
        
        output_path = output_dir / filename
        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
            
        logger.info(f"Results saved to {output_path}")
        
    def plot_confusion_matrix(self, 
                              output_dir: Optional[str] = None,
                              show: bool = True,
                              normalize: bool = False):
        """Plot confusion matrix
        
        Args:
            output_dir: Directory to save plot
            show: Whether to display the plot
            normalize: Whether to normalize the confusion matrix
        """
        if 'confusion_matrix' not in self.results:
            logger.warning("No confusion matrix available. Run evaluate() first.")
            return
            
        cm = np.array(self.results['confusion_matrix'])
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd',
                   cmap='Blues', 
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if output_dir:
            output_path = Path(output_dir) / 'confusion_matrix.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {output_path}")
            
        if show:
            plt.show()
            
        plt.close()
        
    def plot_roc_curve(self, 
                       output_dir: Optional[str] = None,
                       show: bool = True):
        """Plot ROC curve
        
        Args:
            output_dir: Directory to save plot
            show: Whether to display the plot
        """
        if 'roc_curve' not in self.results:
            logger.warning("No ROC curve available. Run evaluate() with probabilities first.")
            return
            
        fpr = self.results['roc_curve']['fpr']
        tpr = self.results['roc_curve']['tpr']
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, 'b-', linewidth=2, 
                label=f'ROC (AUC = {self.results.get("roc_auc", 0):.4f})')
        plt.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        if output_dir:
            output_path = Path(output_dir) / 'roc_curve.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to {output_path}")
            
        if show:
            plt.show()
            
        plt.close()
        
    def plot_metrics_comparison(self,
                                other_results: Optional[Dict] = None,
                                output_dir: Optional[str] = None,
                                show: bool = True):
        """Plot comparison of different model metrics
        
        Args:
            other_results: Dictionary of other model results for comparison
            output_dir: Directory to save plot
            show: Whether to display the plot
        """
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        current_scores = [self.results.get(m, 0) for m in metrics]
        
        data = {'Model': ['Current Model'], 'Metric': metrics, 'Score': current_scores}
        
        if other_results:
            for model_name, scores in other_results.items():
                for metric, score in scores.items():
                    if metric in metrics:
                        data['Model'].append(model_name)
                        data['Metric'].append(metric)
                        data['Score'].append(score)
                        
        plt.figure(figsize=(12, 6))
        
        # Create grouped bar chart
        x = np.arange(len(metrics))
        width = 0.8 / (len(data['Model']) + 1)
        
        for i, model in enumerate(data['Model']):
            model_metrics = [data['Score'][j] for j in range(len(data['Score'])) 
                          if data['Model'][j] == model]
            plt.bar(x + i * width, model_metrics, width, label=model)
            
        plt.xlabel('Metrics')
        plt.ylabel('Score')
        plt.title('Model Performance Comparison')
        plt.xticks(x + width * (len(data['Model']) - 1) / 2, metrics)
        plt.legend()
        plt.ylim([0, 1.1])
        plt.grid(True, alpha=0.3, axis='y')
        
        if output_dir:
            output_path = Path(output_dir) / 'metrics_comparison.png'
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            logger.info(f"Metrics comparison saved to {output_path}")
            
        if show:
            plt.show()
            
        plt.close()


def evaluate_model(model, 
                   dataloader, 
                   device: str = 'cuda',
                   threshold: float = 0.5) -> Dict[str, Any]:
    """Quick evaluation function
    
    Args:
        model: PyTorch model
        dataloader: Data loader
        device: Device to run on
        threshold: Classification threshold
        
    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in dataloader:
            text_features = batch[0].to(device)
            image_features = batch[1].to(device)
            labels = batch[2].to(device)
            
            outputs = model(text_features, image_features)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of fake class
            
    evaluator = Evaluator()
    results = evaluator.evaluate(all_preds, all_labels, all_probs)
    
    return results


def compare_models(results_dict: Dict[str, Dict], output_dir: Optional[str] = None):
    """Compare multiple model results
    
    Args:
        results_dict: Dictionary mapping model names to their results
        output_dir: Directory to save comparison plots
    """
    evaluator = Evaluator()
    evaluator.plot_metrics_comparison(results_dict, output_dir=output_dir)


if __name__ == "__main__":
    # Test the evaluator
    # Sample predictions and labels
    predictions = [0, 1, 1, 0, 1, 0, 1, 0, 0, 1]
    labels = [0, 1, 0, 0, 1, 0, 1, 1, 0, 1]
    probabilities = [0.2, 0.8, 0.6, 0.3, 0.9, 0.1, 0.7, 0.4, 0.3, 0.8]
    
    # Evaluate
    evaluator = Evaluator(class_names=['Real', 'Fake'])
    results = evaluator.evaluate(predictions, labels, probabilities)
    
    # Print results
    evaluator.print_results()
    
    # Plot confusion matrix
    evaluator.plot_confusion_matrix(show=False)
    
    # Plot ROC curve
    evaluator.plot_roc_curve(show=False)
    
    print("Evaluation complete!")
