#DR/DRTrainingStrategy.py
import asyncio
from plato.trainers.strategies.training_step import DefaultTrainingStepStrategy
import time # Needed for time.time() inside run_sync_training
from types import SimpleNamespace # Needed for SimpleNamespace inside run_sync_training
from plato.config import Config # Needed for Config().clients.do_test, etc.
from plato.trainers.strategies.training_step import DefaultTrainingStepStrategy 
# Ensure you also have the necessary imports for the functions you are calling:
import torch 
import copy
import logging


class DRTrainingStrategy(DefaultTrainingStepStrategy):

    async def train(self, context):
    
        # CRITICAL STEP 1: Execute your custom payload loading logic (Fix 1a)
        # This ensures the model update runs before training starts.
        self.load_payload(context, context.server_payload)
        
        # ------------------------------------------------------------------
        # CRITICAL STEP 2: Delegate the synchronous training loop to the executor
        # ------------------------------------------------------------------
        
        trainer = context.trainer
        loop = asyncio.get_event_loop()
        
        # Define a synchronous function to run the trainer's core methods
        def run_sync_training():
            # This code is lifted directly from DefaultTrainingStrategy.train
            
            # 1. Run the trainer's main training method
            training_time = trainer.train(context.trainset, context.sampler) 
            
            # 2. Extract weights and perform testing (This is done by DefaultTrainingStrategy)
            weights = context.algorithm.extract_weights()
            
            accuracy = 0
            test_results = {}
            should_test = hasattr(Config().clients, "do_test") and Config().clients.do_test
            run_test = should_test # Simplified check
            
            if run_test:
                test_output = context.trainer.test(context.testset, context.testset_sampler)
                if isinstance(test_output, dict):
                    # Extract the simple float for the system's "accuracy"
                    accuracy = test_output.get('accuracy', 0.0) 
                    # Extract the full metrics for your "test_results"
                    test_results = test_output.get('test_results', {}) 
                else:
                    # Fallback if it somehow returns just a float
                    accuracy = test_output

            # 3. Build the report object (Simplified report structure)
            num_samples = context.state.get("num_samples", 0) # Use num_samples from context
            
            report = SimpleNamespace(
                client_id=context.client_id,
                num_samples=num_samples,
                accuracy=accuracy,
                training_time=training_time,
                comm_time=time.time(),
                update_response=False,
            )

            report.test_results = test_results

            return report, weights

        # Run the synchronous training function in the thread pool
        # NOTE: You need to ensure 'SimpleNamespace' and 'time' are imported in DRTrainingStrategy.py
        report, payload = await loop.run_in_executor(None, run_sync_training)

        return report, payload
    
    def load_payload(self, context, server_payload) -> None:
        """
        Overrides the default function. This is the new, correct place

        to ensure the model is updated from the server payload.

        """
        # 1. Call the base function to handle data processing and cleanup.
        #super().load_payload(context, server_payload)
        client_id = context.client_id if context.client_id is not None else context.owner.client_id
        
        # 2. Extract the model state dict. (Plato often sends the weights as the first tuple item)
        model_state_dict = None

        if isinstance(server_payload,(list, tuple)) and len(server_payload) > 0:
            model_state_dict = server_payload[0]
        elif isinstance(server_payload, dict):
            model_state_dict = server_payload

        # 3. Manually call the trainer's model loading function (The FINAL FIX)

        if model_state_dict is not None:
            # We call the custom load_model function we fixed in DRTrainer
            if hasattr(context.trainer, 'load_model'):
                context.trainer.load_model(model_state_dict=model_state_dict)
            
            client_id = context.client_id if context.client_id is not None else context.owner.client_id
            print(f"[Client #{client_id}] FIX 1a: Model update FORCED.")
            #logging.info("[Client #%d] FIX 1a: Model update forced by DRTrainingStrategy.", context.client_id)