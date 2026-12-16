"""ChromaBind policy server.

Serves the frozen Cosmos3 policy (actions) and, from the same model, the three auxiliary calls the
ChromaBind client makes: reasoner text generation (planning), digit-token attention maps (locator)
and SAM masks (candidate blocks / spot fill).  Implemented in
cosmos-framework/cosmos_framework/scripts/action_policy_server_robolab.py; see scripts/run_bench.sh
for the exact command line.
"""
from cosmos_framework.scripts.action_policy_server_robolab import main

import torch

# One server per GPU shares the node's CPUs with an Isaac Sim client; four intra-op threads was the
# setting used for all reported runs.
torch.set_num_threads(4)
try:
    torch.set_num_interop_threads(2)
except RuntimeError:
    pass

if __name__ == "__main__":
    main()
