"""
Model Evaluation Module for Cryptocurrency Volatility Prediction
Provides comprehensive evaluation metrics and visualizations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import mean_absolute_percentage_error
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class CryptoModelEvaluator:
    """Model evaluator class for cryptocurrency volatility prediction"""
    
    def __init__(self):
        """Initialize model evaluator"""
        self.evaluation_results = {}
        self.predictions = {}
        
    def calculate_metrics(self, y_true, y_pred, model_name):
        """
        Calculate comprehensive evaluation metrics
        
        Args:
            y_true (np.array): True values
            y_pred (np.array): Predicted values
            model_name (str): Name of the model
            
        Returns:
            dict: Dictionary of evaluation metrics
        """
        metrics = {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'mape': mean_absolute_percentage_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mae_percentage': mean_absolute_error(y_true, y_pred) / np.mean(y_true) * 100
        }
        
        # Additional metrics
        metrics['mean_true'] = np.mean(y_true)
        metrics['std_true'] = np.std(y_true)
        metrics['mean_pred'] = np.mean(y_pred)
        metrics['std_pred'] = np.std(y_pred)
        
        # Directional accuracy (if applicable)
        if len(y_true) > 1:
            true_direction = np.diff(y_true) > 0
            pred_direction = np.diff(y_pred) > 0
            metrics['directional_accuracy'] = np.mean(true_direction == pred_direction)
        
        self.evaluation_results[model_name] = metrics
        return metrics
    
    def evaluate_model(self, model, X_test, y_test, model_name):
        """
        Evaluate a single model
        
        Args:
            model: Trained model
            X_test (np.array): Test features
            y_test (np.array): Test targets
            model_name (str): Name of the model
            
        Returns:
            dict: Evaluation metrics
        """
        # Make predictions
        if hasattr(model, 'predict'):
            y_pred = model.predict(X_test)
        else:
            # For LSTM models
            y_pred = model.predict(X_test).flatten()
        
        # Store predictions
        self.predictions[model_name] = {
            'y_true': y_test,
            'y_pred': y_pred
        }
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_test, y_pred, model_name)
        
        print(f"\n{model_name} Evaluation Results:")
        print(f"MSE: {metrics['mse']:.6f}")
        print(f"RMSE: {metrics['rmse']:.6f}")
        print(f"MAE: {metrics['mae']:.6f}")
        print(f"MAPE: {metrics['mape']:.4f}")
        print(f"R²: {metrics['r2']:.4f}")
        print(f"MAE %: {metrics['mae_percentage']:.2f}%")
        if 'directional_accuracy' in metrics:
            print(f"Directional Accuracy: {metrics['directional_accuracy']:.4f}")
        
        return metrics
    
    def evaluate_all_models(self, models, X_test, y_test):
        """
        Evaluate all models
        
        Args:
            models (dict): Dictionary of trained models
            X_test (np.array): Test features
            y_test (np.array): Test targets
            
        Returns:
            pd.DataFrame: Summary of all model performances
        """
        print("Evaluating all models...")
        
        for model_name, model in models.items():
            try:
                self.evaluate_model(model, X_test, y_test, model_name)
            except Exception as e:
                print(f"Error evaluating {model_name}: {e}")
        
        # Create summary dataframe
        summary_df = pd.DataFrame(self.evaluation_results).T
        summary_df = summary_df.sort_values('r2', ascending=False)
        
        return summary_df
    
    def plot_predictions_vs_actual(self, model_name, save_path=None):
        """
        Plot predictions vs actual values
        
        Args:
            model_name (str): Name of the model
            save_path (str): Path to save the plot
        """
        if model_name not in self.predictions:
            print(f"No predictions found for {model_name}")
            return
        
        y_true = self.predictions[model_name]['y_true']
        y_pred = self.predictions[model_name]['y_pred']
        
        # Create plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Scatter plot
        ax1.scatter(y_true, y_pred, alpha=0.6)
        ax1.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        ax1.set_xlabel('Actual Values')
        ax1.set_ylabel('Predicted Values')
        ax1.set_title(f'{model_name} - Predictions vs Actual')
        ax1.grid(True, alpha=0.3)
        
        # Residuals plot
        residuals = y_true - y_pred
        ax2.scatter(y_pred, residuals, alpha=0.6)
        ax2.axhline(y=0, color='r', linestyle='--')
        ax2.set_xlabel('Predicted Values')
        ax2.set_ylabel('Residuals')
        ax2.set_title(f'{model_name} - Residuals Plot')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f'{save_path}/{model_name}_predictions.png', dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_time_series_predictions(self, model_name, dates=None, save_path=None):
        """
        Plot time series predictions
        
        Args:
            model_name (str): Name of the model
            dates (array): Date array for x-axis
            save_path (str): Path to save the plot
        """
        if model_name not in self.predictions:
            print(f"No predictions found for {model_name}")
            return
        
        y_true = self.predictions[model_name]['y_true']
        y_pred = self.predictions[model_name]['y_pred']
        
        if dates is None:
            dates = range(len(y_true))
        
        plt.figure(figsize=(15, 6))
        plt.plot(dates, y_true, label='Actual', alpha=0.7)
        plt.plot(dates, y_pred, label='Predicted', alpha=0.7)
        plt.xlabel('Time')
        plt.ylabel('Volatility')
        plt.title(f'{model_name} - Time Series Predictions')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(f'{save_path}/{model_name}_timeseries.png', dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_interactive_comparison(self, save_path=None):
        """
        Create interactive comparison plot using Plotly
        
        Args:
            save_path (str): Path to save the HTML file
        """
        if not self.predictions:
            print("No predictions available for comparison")
            return
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Predictions vs Actual', 'Residuals Distribution', 
                          'Model Performance Comparison', 'Error Distribution'],
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        colors = px.colors.qualitative.Set3
        
        # Plot 1: Predictions vs Actual
        for i, (model_name, pred_data) in enumerate(self.predictions.items()):
            fig.add_trace(
                go.Scatter(
                    x=pred_data['y_true'],
                    y=pred_data['y_pred'],
                    mode='markers',
                    name=f'{model_name}',
                    marker=dict(color=colors[i % len(colors)], opacity=0.6)
                ),
                row=1, col=1
            )
        
        # Add perfect prediction line
        all_true = np.concatenate([pred_data['y_true'] for pred_data in self.predictions.values()])
        fig.add_trace(
            go.Scatter(
                x=[all_true.min(), all_true.max()],
                y=[all_true.min(), all_true.max()],
                mode='lines',
                name='Perfect Prediction',
                line=dict(color='red', dash='dash')
            ),
            row=1, col=1
        )
        
        # Plot 2: Residuals distribution
        for i, (model_name, pred_data) in enumerate(self.predictions.items()):
            residuals = pred_data['y_true'] - pred_data['y_pred']
            fig.add_trace(
                go.Histogram(
                    x=residuals,
                    name=f'{model_name}',
                    opacity=0.7,
                    marker=dict(color=colors[i % len(colors)])
                ),
                row=1, col=2
            )
        
        # Plot 3: Model performance comparison
        metrics_df = pd.DataFrame(self.evaluation_results).T
        
        fig.add_trace(
            go.Bar(
                x=list(metrics_df.index),
                y=metrics_df['r2'],
                name='R² Score',
                marker_color='lightblue'
            ),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Bar(
                x=list(metrics_df.index),
                y=metrics_df['rmse'],
                name='RMSE',
                marker_color='lightcoral'
            ),
            row=2, col=1
        )
        
        # Plot 4: Error distribution
        for i, (model_name, pred_data) in enumerate(self.predictions.items()):
            errors = np.abs(pred_data['y_true'] - pred_data['y_pred'])
            fig.add_trace(
                go.Box(
                    y=errors,
                    name=f'{model_name}',
                    marker_color=colors[i % len(colors)]
                ),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            title_text="Model Performance Comparison",
            showlegend=True,
            height=800
        )
        
        fig.update_xaxes(title_text="Actual Values", row=1, col=1)
        fig.update_yaxes(title_text="Predicted Values", row=1, col=1)
        fig.update_xaxes(title_text="Residuals", row=1, col=2)
        fig.update_yaxes(title_text="Count", row=1, col=2)
        fig.update_xaxes(title_text="Models", row=2, col=1)
        fig.update_yaxes(title_text="Score", row=2, col=1)
        fig.update_xaxes(title_text="Models", row=2, col=2)
        fig.update_yaxes(title_text="Absolute Error", row=2, col=2)
        
        if save_path:
            fig.write_html(f'{save_path}/model_comparison.html')
        
        fig.show()
    
    def generate_evaluation_report(self, save_path=None):
        """
        Generate comprehensive evaluation report
        
        Args:
            save_path (str): Path to save the report
        """
        if not self.evaluation_results:
            print("No evaluation results available")
            return
        
        # Create summary dataframe
        summary_df = pd.DataFrame(self.evaluation_results).T
        
        # Generate report
        report = f"""
# Cryptocurrency Volatility Prediction - Model Evaluation Report

## Summary Statistics

{summary_df.to_string()}

## Best Performing Model
**Model**: {summary_df['r2'].idxmax()}
**R² Score**: {summary_df['r2'].max():.4f}
**RMSE**: {summary_df.loc[summary_df['r2'].idxmax(), 'rmse']:.6f}
**MAE**: {summary_df.loc[summary_df['r2'].idxmax(), 'mae']:.6f}

## Model Rankings

### By R² Score:
{summary_df['r2'].sort_values(ascending=False).to_string()}

### By RMSE:
{summary_df['rmse'].sort_values().to_string()}

### By MAE:
{summary_df['mae'].sort_values().to_string()}

## Key Insights

1. **Best Model**: {summary_df['r2'].idxmax()} achieved the highest R² score of {summary_df['r2'].max():.4f}
2. **Worst Model**: {summary_df['r2'].idxmin()} had the lowest R² score of {summary_df['r2'].min():.4f}
3. **Average R² Score**: {summary_df['r2'].mean():.4f}
4. **Standard Deviation of R²**: {summary_df['r2'].std():.4f}

## Recommendations

1. **Primary Model**: Use {summary_df['r2'].idxmax()} for production deployment
2. **Ensemble Approach**: Consider combining top 3 models for improved robustness
3. **Feature Importance**: Analyze feature importance for the best performing model
4. **Hyperparameter Tuning**: Further optimize the best model's hyperparameters
        """
        
        if save_path:
            with open(f'{save_path}/evaluation_report.md', 'w') as f:
                f.write(report)
        
        print(report)
        return report
    
    def plot_feature_importance(self, model, feature_names, model_name, top_n=20, save_path=None):
        """
        Plot feature importance for tree-based models
        
        Args:
            model: Trained model with feature_importances_ attribute
            feature_names (list): List of feature names
            model_name (str): Name of the model
            top_n (int): Number of top features to show
            save_path (str): Path to save the plot
        """
        if not hasattr(model, 'feature_importances_'):
            print(f"{model_name} does not have feature importance attribute")
            return
        
        # Get feature importance
        importance = model.feature_importances_
        
        # Create dataframe
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False).head(top_n)
        
        # Create plot
        plt.figure(figsize=(12, 8))
        sns.barplot(data=importance_df, x='importance', y='feature')
        plt.title(f'{model_name} - Top {top_n} Feature Importance')
        plt.xlabel('Importance')
        plt.ylabel('Features')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(f'{save_path}/{model_name}_feature_importance.png', dpi=300, bbox_inches='tight')
        
        plt.show()
        
        return importance_df

if __name__ == "__main__":
    # Example usage
    evaluator = CryptoModelEvaluator()
    
    # Load test data and models (example)
    # This would typically be done after training models
    print("Model evaluation module ready for use")
    print("Use evaluate_model() or evaluate_all_models() to evaluate trained models")
