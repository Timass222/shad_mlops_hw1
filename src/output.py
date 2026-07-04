import os
import json
import logging

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def write_submission(submission, output_dir, filename='sample_submission.csv'):
    output_path = os.path.join(output_dir, filename)
    submission.to_csv(output_path, index=False)
    logger.info('Submission saved to: %s', output_path)
    return output_path


def write_feature_importance_json(importances, output_dir, filename='feature_importances.json'):
    output_path = os.path.join(output_dir, filename)
    with open(output_path, 'w') as f:
        json.dump(importances, f, indent=2)
    logger.info('Feature importances saved to: %s', output_path)
    return output_path


def write_score_density_plot(proba, output_dir, filename='score_distribution.png'):
    output_path = os.path.join(output_dir, filename)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(proba, bins=50, density=True, color='steelblue', edgecolor='black', alpha=0.8)
    ax.set_xlabel('Predicted score')
    ax.set_ylabel('Density')
    ax.set_title('Distribution of predicted fraud scores')
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    logger.info('Score density plot saved to: %s', output_path)
    return output_path
