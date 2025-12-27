"""
A MaskCrypt server that overrides the MAIN TEST ENTRY POINT.
Includes the 'self.accuracy' fix to prevent AttributeError.
"""
import logging
import json
import os
import torch
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from maskcrypt_algorithm import Algorithm as MaskCryptAlgorithm
from plato.servers import fedavg_he
from plato.trainers import basic
from plato.config import Config

# =============================================================================
# 1. THE NUCLEAR SAFE TRAINER
# =============================================================================
class SafeTrainer(basic.Trainer):
    # We override 'test' to guarantee execution and metric calculation
    def test(self, testset, sampler=None, **kwargs):
        logging.info("--------------------------------------------------")
        logging.info("[SafeTrainer] STARTING NUCLEAR TEST LOOP")
        logging.info("--------------------------------------------------")
        
        # 1. Setup Device & Model
        device = Config().device()
        model = self.model
        model.eval()
        model.to(device)

        # 2. Manual Data Loading
        batch_size = Config().trainer.batch_size
        test_loader = torch.utils.data.DataLoader(
            testset, batch_size=batch_size, shuffle=False
        )

        all_preds = []
        all_targets = []

        # 3. The Loop
        with torch.no_grad():
            for examples, labels in test_loader:
                examples, labels = examples.to(device), labels.to(device)
                outputs = model(examples)
                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())

        # 4. Calculate Metrics
        acc = accuracy_score(all_targets, all_preds)
        f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
        p = precision_score(all_targets, all_preds, average='macro', zero_division=0)
        r = recall_score(all_targets, all_preds, average='macro', zero_division=0)

        metrics = {
            'accuracy': acc,
            'f1_macro': f1,
            'precision_macro': p,
            'recall_macro': r
        }

        # 5. Write to File
        try:
            with open("server_metrics.json", "w") as f:
                json.dump(metrics, f)
            logging.info(f"[SafeTrainer] Calculated & Saved Metrics: {metrics}")
        except Exception as e:
            logging.error(f"[SafeTrainer] CRITICAL ERROR WRITING FILE: {e}")

        # 6. CRITICAL FIX: Set self.accuracy so the framework doesn't crash
        self.accuracy = acc

        # 7. Return Accuracy
        return acc

# =============================================================================
# 2. THE SERVER CLASS
# =============================================================================
class Server(fedavg_he.Server):
    def __init__(self, model=None, datasource=None, algorithm=None, trainer=None, callbacks=None):
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        print("!!! NUCLEAR OPTION + ACCURACY FIX LOADED !!!")
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        
        selected_algorithm = algorithm or MaskCryptAlgorithm
        super().__init__(model, datasource, selected_algorithm, SafeTrainer, callbacks)
        self.last_selected_clients = []

    # ---------------------------------------------------------------------
    # CSV Logging + Console Printing
    # ---------------------------------------------------------------------
    def get_logged_items(self) -> dict:
        logged_items = super().get_logged_items()
        
        metrics = {"f1_macro": 0.0, "recall_macro": 0.0, "precision_macro": 0.0}
        found_data = False

        # Read the file we just wrote
        if os.path.exists("server_metrics.json"):
            try:
                with open("server_metrics.json", "r") as f:
                    data = json.load(f)
                    metrics.update(data)
                    found_data = True
            except: pass
        
        # Update CSV items
        logged_items.update({
            "f1_macro": metrics.get('f1_macro', 0.0),
            "recall_macro": metrics.get('recall_macro', 0.0),
            "precision_macro": metrics.get('precision_macro', 0.0),
        })
        
        # Print to Console
        if found_data:
            logging.info("--------------------------------------------------")
            logging.info(f"[Server] METRICS REPORT:")
            logging.info(f"   Accuracy:  {metrics.get('accuracy', 0):.4f}")
            logging.info(f"   F1 Score:  {metrics.get('f1_macro', 0):.4f}")
            logging.info(f"   Recall:    {metrics.get('recall_macro', 0):.4f}")
            logging.info("--------------------------------------------------")
        else:
            logging.warning("[Server] No custom metrics found in server_metrics.json!")
            
        return logged_items

    # ---------------------------------------------------------------------
    # Standard MaskCrypt Logic
    # ---------------------------------------------------------------------
    def choose_clients(self, pool, count):
        if self.current_round % 2 != 0 or not self.last_selected_clients:
            self.last_selected_clients = self._select_clients_with_strategy(pool, count)
        else:
            self.client_selection_strategy.on_clients_selected(self.last_selected_clients, self.context)
        return self.last_selected_clients

    def customize_server_payload(self, p):
        return self.encrypted_model if self.current_round % 2 != 0 else self.final_mask

    async def aggregate_weights(self, u, b, w):
        if self.current_round % 2 != 0: 
            self._mask_consensus(u)
            return b
        return await super().aggregate_weights(u, b, w)

    def _mask_consensus(self, u):
        self.final_mask = self.algorithm.build_consensus_mask([x.payload for x in u])

    def weights_aggregated(self, u):
        super().weights_aggregated(u)
        if self.current_round % 2 == 0:
            logging.info("[Server] Even Round detected. Syncing aggregated weights to Trainer.")
            self.trainer.model.load_state_dict(self.algorithm.model.state_dict(), strict=True)
            logging.info(">>>> SUCCESS: MaskCrypt Model Updated. <<<<")
    
    def aggregate_client_results(self, summaries, **kwargs):
        aggregated_results, total_samples = super().aggregate_client_results(summaries, **kwargs)
        if total_samples == 0: return aggregated_results, 0
        f1_sum = sum(s.get('results',{}).get('test_results',{}).get('f1_macro',0)*s.get('results',{}).get('test_results',{}).get('samples',0) for s in summaries)
        total = sum(s.get('results',{}).get('test_results',{}).get('samples',0) for s in summaries)
        if total > 0: aggregated_results['f1_macro'] = f1_sum / total
        return aggregated_results, total_samples