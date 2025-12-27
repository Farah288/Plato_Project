import sys
import os
import torch
import numpy as np

# 1. Setup path
sys.path.append(os.getcwd())

# 2. Import Correctly (Class is named 'DataSource', not 'DRDataSource')
from plato.datasources.dr_datasource import DataSource

def verify():
    print("--- STARTING VERIFICATION ---")
    
    # 3. Initialize
    datasource = DataSource()
    
    # 4. Check Client 1
    # We simulate Client 1 asking for data.
    # The IIDPartitioner gives it a UNIQUE slice of the total dataset.
    trainset_1 = datasource.get_train_set(client_id=1)
    indices_1 = trainset_1.indices
    
    print(f"\n[Client 1]")
    print(f"Total Images Assigned: {len(indices_1)}")
    print(f"Sample IDs: {indices_1[:5]} ...")

    # 5. Check Client 2
    trainset_2 = datasource.get_train_set(client_id=2)
    indices_2 = trainset_2.indices
    
    print(f"\n[Client 2]")
    print(f"Total Images Assigned: {len(indices_2)}")
    print(f"Sample IDs: {indices_2[:5]} ...")

    # 6. The Proof
    # Check for ANY overlap.
    set1 = set(indices_1)
    set2 = set(indices_2)
    intersection = set1.intersection(set2)
    
    print("\n--- FINAL VERDICT ---")
    if len(intersection) == 0:
        print("✅ SUCCESS: Intersection is 0.")
        print("Client 1 and Client 2 have COMPLETELY DIFFERENT data.")
    else:
        print(f"❌ FAILURE: They share {len(intersection)} images.")

if __name__ == "__main__":
    verify()