"""Make locally produced pilot checkpoint metadata primitive and weights_only-loadable.

Early pilot checkpoints stored torch.__version__ as TorchVersion instead of str.
Only PyTorch's own str subclass is allowlisted, never unrestricted pickle loading.
No model tensor, selection criterion, or prediction changes.
"""
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
for name in ['detector','cnn','vit']:
    folder=ROOT/'artifacts'/name
    if not (folder/'summary.json').exists():
        continue  # Never touch a checkpoint while its training run is active.
    path=folder/'best.pt'
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        data=torch.load(path,map_location='cpu',weights_only=True)
    if type(data['config']['torch']) is not str:
        data['config']['torch']=str(data['config']['torch'])
        torch.save(data,path)
    torch.load(path,map_location='cpu',weights_only=True)
    print(f'{name}: verified weights_only checkpoint reload')
