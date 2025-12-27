# In DRTrainer class:
import copy
import logging # Ensure you have 'import logging' at the top of the file
import os
import torch
import pickle

from plato.config import Config
from plato.trainers.composable import ComposableTrainer
# Import the custom strategy you just created in the same 'DR' package
from .dr_testing_strategy import DRTestingStrategy 

class DRTrainer(ComposableTrainer):
    """
    A custom trainer that inherits ComposableTrainer and injects 
    the DRTestingStrategy for custom evaluation metrics.
    """

    def __init__(self, model=None, callbacks=None):
        """Initialize trainer with the custom DRTestingStrategy."""
        
        # Instantiate your custom strategy
        dr_testing_strategy = DRTestingStrategy()

        # Call the parent ComposableTrainer's initializer
        # Inject ONLY the testing_strategy; keep all others as None to use defaults.
        super().__init__(
            model=model,
            callbacks=callbacks,
            loss_strategy=None,
            optimizer_strategy=None,
            training_step_strategy=None,
            lr_scheduler_strategy=None,
            model_update_strategy=None,
            data_loader_strategy=None,
            # THIS IS THE ONLY CHANGE: Injecting the custom strategy
            testing_strategy=dr_testing_strategy, 
        )
        
        # Retain the convenience attribute initialization from the base Trainer if needed
        self._loss_criterion = None

    #Fixing Return Type Handling
    def test(self, testset, sampler=None, **kwargs):
        # 1. Run the test (returns Dictionary from Strategy)
        result = super().test(testset, sampler, **kwargs)
        
        # 2. Check if we are the Server (using the flag we set in Server.__init__)
        # We also keep the ID check as a fallback.
        is_server = getattr(self, 'is_server', False) or (self.client_id == 0)

        if is_server and isinstance(result, dict):
            # Server needs a FLOAT to avoid crash
            return result.get('accuracy', 0.0)
            
        # Clients need the DICT for aggregation
        return result


    # This fixes the model stagnation!
    def get_weights(self, model=None, **kwargs):
        """
        Ensures the final, locally trained model's state dictionary is 
        correctly returned to the client and sent to the server.
        """
        if model is None:
            model = self.model
        
        print(f"[CLIENT #{self.client_id}] FIX 1b: EXTRACTING TRAINED WEIGHTS.")
        
        #logging.info("[CLIENT #%d] Extracted trained weights for server.", self.client_id)
            
        # Return the complete weight dictionary (state_dict) of the trained model
        return model.cpu().state_dict()
    
    def load_model(self, filename=None, location=None, **kwargs):
    #Loads pre-trained model weights from a file, OR loads a state dictionary 
    #passed directly from the server via kwargs. This fixes the stagnant model issue.
        
        model_state_dict = kwargs.get('model_state_dict')
        

        if model_state_dict is not None and self.model is not None:
            # FIX: If a state dict is passed directly (from server payload), load it.
            logging.info("[CLIENT #%d] --- INBOUND MODEL STATE LOADED ---", self.client_id)
            self.model.load_state_dict(copy.deepcopy(model_state_dict), strict=True)
            self.model.to(self.device)
            return # Exit, as we loaded the model state successfully
        
        # If no state dict was passed, fall back to the base method's file loading logic
        # This calls the base ComposableTrainer.load_model which loads from disk
        super().load_model(filename, location, **kwargs)

    def save_accuracy(self, accuracy, filename=None):
        """
        Overrides base method to save a dictionary instead of a float.
        """
        model_path = Config().params["model_path"]
        model_name = Config().trainer.model_name

        if not os.path.exists(model_path):
            os.makedirs(model_path)

        if filename is not None:
            accuracy_path = f"{model_path}/{filename}"
        else:
            accuracy_path = f"{model_path}/{model_name}.acc"

        # Use pickle to save the dictionary object
        with open(accuracy_path, "wb") as file:
            pickle.dump(accuracy, file)

    def load_accuracy(self, filename=None):
        """
        Overrides base method to load a dictionary.
        """
        model_path = Config().params["model_path"]
        model_name = Config().trainer.model_name

        if filename is not None:
            accuracy_path = f"{model_path}/{filename}"
        else:
            accuracy_path = f"{model_path}/{model_name}.acc"

        # Use pickle to load the dictionary object
        with open(accuracy_path, "rb") as file:
            return pickle.load(file)
            
