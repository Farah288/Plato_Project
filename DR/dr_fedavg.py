import os
import logging
import copy
import torch
import sys

from plato.algorithms import fedavg
from plato.servers import fedavg as plato_fedavg_server

# -----------------------------------------------------------------------------
# 1. THE ALGORITHM CLASS
# -----------------------------------------------------------------------------
class DRFedAvg(fedavg.Algorithm):
    def __init__(self, trainer=None):
        super().__init__(trainer=trainer)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def load_model(self, model_state_dict, **kwargs):
        if self.model is not None and model_state_dict is not None:
            self.model.load_state_dict(copy.deepcopy(model_state_dict), strict=True)
            self.model.to(self.device)

# -----------------------------------------------------------------------------
# 2. THE SERVER CLASS
# -----------------------------------------------------------------------------
class Server(plato_fedavg_server.Server):
    def __init__(self, model=None, algorithm=None, trainer=None):
        super().__init__(model=model, algorithm=DRFedAvg, trainer=trainer)
        self.custom_metrics = {}

    def init_trainer(self):
        super().init_trainer()
        if self.trainer is not None:
            self.trainer.is_server = True

    # *** THE FIX: Manual Aggregation + Type Casting ***
    def weights_aggregated(self, updates):
        """
        Manually aggregates client updates.
        Fixes: Stagnation, Payload Crash, Zero Div, Device Error, and TYPE CASTING Error.
        """
        # 1. DEBUG: Measure Old Weights
        old_weight_sum = 0
        for param in self.trainer.model.parameters():
            old_weight_sum += param.data.sum().item()
        logging.info(f"[DEBUG] Checksum BEFORE: {old_weight_sum:.4f}")

        # 2. SETUP
        total_samples = sum(update.report.num_samples for update in updates)
        num_clients = len(updates)
        
        # Zero Division Guard
        if total_samples == 0:
            logging.warning("!!!!!! WARNING: Total samples is 0. Defaulting to EQUAL weighting. !!!!!!")
            use_equal_weights = True
        else:
            use_equal_weights = False

        # --- TYPE CASTING FIX: Initialize avg_update as FLOAT ---
        # We cannot use zeros_like directly if the param is Long/Int.
        # We force everything to float to allow decimal math.
        avg_update = {}
        server_state = self.trainer.model.state_dict()
        
        for name, param in server_state.items():
            # Create a zero tensor of the same shape, but FORCE FLOAT type
            avg_update[name] = torch.zeros_like(param, dtype=torch.float)

        # --- Device Fix ---
        try:
            target_device = next(self.trainer.model.parameters()).device
        except StopIteration:
            target_device = torch.device('cpu') 

        updates_applied = 0

        # 3. AGGREGATION LOOP
        for update in updates:
            payload = update.payload
            
            # Dictionary Payload Check
            if isinstance(payload, dict):
                client_weights = payload
            else:
                client_weights = self.algorithm.extract_weights(payload)

            # Weight Calculation
            if use_equal_weights:
                weight = 1.0 / num_clients
            else:
                weight = update.report.num_samples / total_samples

            # Add to average
            for name, data in client_weights.items():
                if name in avg_update:
                    # FIX: Cast data to float before multiplying!
                    # This prevents Long * Float errors.
                    weighted_data = data.to(target_device).float() * weight
                    avg_update[name] += weighted_data
                    updates_applied += 1
        
        if updates_applied == 0:
            logging.error("!!!!!! FATAL ERROR: No weights were matched! !!!!!!")
            return

        # 4. SYNC: Apply the calculated average
        # When loading back, we must cast back to the original type if needed.
        # But load_state_dict is usually smart enough to cast Float -> Long if strict=False is allowed,
        # otherwise we manually cast back.
        
        final_update = {}
        for name, data in avg_update.items():
            # Cast back to original type of server model
            original_dtype = server_state[name].dtype
            final_update[name] = data.to(dtype=original_dtype)

        self.trainer.model.load_state_dict(final_update, strict=True)
        self.algorithm.model.load_state_dict(final_update, strict=True)

        # 5. DEBUG: Measure New Weights
        new_weight_sum = 0
        for param in self.trainer.model.parameters():
            new_weight_sum += param.data.sum().item()
        
        logging.info(f"[DEBUG] Checksum AFTER:  {new_weight_sum:.4f}")

        if old_weight_sum == new_weight_sum:
            logging.error("!!!!!! WARNING: Weights did not change! Math failed. !!!!!!")
        else:
            logging.info(">>>> SUCCESS: Weights aggregated & synced manually. <<<<")

    def aggregate_client_results(self, summaries, **kwargs):
        aggregated_results, total_samples = super().aggregate_client_results(summaries, **kwargs)
        
        if total_samples == 0:
            return aggregated_results, 0

        f1_sum = 0.0
        recall_sum = 0.0
        precision_sum = 0.0
        
        for summary in summaries:
            client_results = summary.get('results', {}).get('test_results', {})
            client_samples = client_results.get('samples', 0)
      
            if total_samples > 0 and client_samples > 0:
                 weight = client_samples / total_samples
            else:
                weight = 0.0
            
            f1_sum += client_results.get('f1_macro', 0.0) * weight
            recall_sum += client_results.get('recall_macro', 0.0) * weight
            precision_sum += client_results.get('precision_macro', 0.0) * weight

        aggregated_results['f1_macro'] = f1_sum
        aggregated_results['recall_macro'] = recall_sum
        aggregated_results['precision_macro'] = precision_sum
        
        self.custom_metrics = aggregated_results
        return aggregated_results, total_samples

    def get_logged_items(self) -> dict:
        logged_items = super().get_logged_items()
        logged_items.update({
            "f1_macro": self.custom_metrics.get('f1_macro', 0.0),
            "recall_macro": self.custom_metrics.get('recall_macro', 0.0),
            "precision_macro": self.custom_metrics.get('precision_macro', 0.0),
        })
        return logged_items