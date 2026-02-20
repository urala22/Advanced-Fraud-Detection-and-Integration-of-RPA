import flwr as fl
import joblib
from pathlib import Path
from utils.logging_utils import get_logger
from utils.data_utils import load_variant5_test, PREPROCESSOR_PATH
from utils.metrics_utils import evaluate_and_persist, append_metrics_history, f1_optimal_threshold
from utils.model_utils import predict_proba_linear, fedavg_params

LOGGER = get_logger('server')
OUTPUT_DIR = 'outputs'
NUM_ROUNDS = 10
GLOBAL_COEF = None
GLOBAL_INTERCEPT = None
N_FEATURES = None

class StrategyWithEval(fl.server.strategy.FedAvg):
    def aggregate_fit(self, server_round, results, failures):
        global GLOBAL_COEF, GLOBAL_INTERCEPT, N_FEATURES
        aggregated = super().aggregate_fit(server_round, results, failures)
        if aggregated is None:
            return None
        params = []
        weights = []
        for _, fitres in results:
            n = int(fitres.metrics.get('n_samples', 0))
            arrs = fl.common.parameters_to_ndarrays(fitres.parameters)
            coef = arrs[0].ravel()
            intercept = float(arrs[1].ravel()[0])
            params.append((coef, intercept))
            weights.append(n)
            N_FEATURES = coef.shape[0]
        GLOBAL_COEF, GLOBAL_INTERCEPT = fedavg_params(params, weights)
        X_test, y_test = load_variant5_test()
        proba = predict_proba_linear(X_test, GLOBAL_COEF, GLOBAL_INTERCEPT)[:, 1]
        threshold = f1_optimal_threshold(y_test, proba)
        LOGGER.info(f'Round {server_round}: Evaluating global model (features={N_FEATURES})')
        metrics = evaluate_and_persist(y_true=y_test, y_prob=proba, threshold=threshold, out_dir=OUTPUT_DIR, round_num=server_round)
        append_metrics_history(metrics, out_dir=OUTPUT_DIR, round_num=server_round)
        return aggregated

def main():
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    strategy = StrategyWithEval(fraction_fit=1.0, fraction_evaluate=0.0, min_fit_clients=5, min_available_clients=5)
    fl.server.start_server(server_address='0.0.0.0:8080', config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS), strategy=strategy)

if __name__ == '__main__':
    main()
