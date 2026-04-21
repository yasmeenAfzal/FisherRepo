'''import yaml

global cfg
if 'cfg' not in globals():
    with open('config.yml', 'r') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
'''

import yaml

# Load your YAML configuration
with open("config.yml", "r") as f:
    cfg = yaml.load(f, Loader=yaml.FullLoader)

# Ensure fed is integer
cfg['control']['fed'] = int(cfg['control']['fed'])
cfg['global_model_rate'] = 1.0   # was 0.5