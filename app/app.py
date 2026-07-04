import os
import sys
import time
import logging
from watchdog.observers.polling import PollingObserver
from watchdog.events import FileSystemEventHandler

sys.path.append(os.path.abspath('./src'))
from loader import load_input_file
from preprocessing import load_train_data, run_preproc
from scorer import make_pred, get_top_feature_importances
from output import write_submission, write_feature_importance_json, write_score_density_plot

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/app/logs/service.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ProcessingService:
    def __init__(self):
        logger.info('Initializing ProcessingService...')
        self.input_dir = '/app/input'
        self.output_dir = '/app/output'
        self.train = load_train_data()
        logger.info('Service initialized')

    def process_single_file(self, file_path):
        try:
            logger.info('Processing file: %s', file_path)

            # 1. Load input file
            input_df = load_input_file(file_path)

            # 2. Preprocessing
            logger.info('Starting preprocessing')
            processed_df = run_preproc(self.train, input_df)

            # 3. Scoring
            logger.info('Making prediction')
            submission, proba = make_pred(processed_df, file_path)

            # 4. Output
            logger.info('Preparing output files')
            write_submission(submission, self.output_dir)
            write_feature_importance_json(get_top_feature_importances(n=5), self.output_dir)
            write_score_density_plot(proba, self.output_dir)

        except Exception as e:
            logger.error('Error processing file %s: %s', file_path, e, exc_info=True)
            return


class FileHandler(FileSystemEventHandler):
    def __init__(self, service):
        self.service = service

    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith(".csv"):
            logger.debug('New file detected: %s', event.src_path)
            self.service.process_single_file(event.src_path)

if __name__ == "__main__":
    logger.info('Starting ML scoring service...')
    service = ProcessingService()
    observer = PollingObserver(timeout=2)
    observer.schedule(FileHandler(service), path=service.input_dir, recursive=False)
    observer.start()
    logger.info('File observer started')
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info('Service stopped by user')
        observer.stop()
    observer.join()
