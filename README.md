# FedSPR

Federated Prototype Refinement via Sinkhorn-Knopp. Zero-parameter Prototype Classifier with optimal-transport-driven prototype refinement for cross-class generalization in federated learning.

## Usage

```bash
pip install -r requirements.txt
python fedspr.py --dataset cifar10 --rounds 60 --use_large_backbone 1 --num_users 8 --train_ep 4 --lr 0.02 --ways 3 --stdev 2
```

Datasets are automatically downloaded to `./data/`. TensorBoard curves are saved to `./tensorboard/`.

Reproduce all paper results: `bash run.sh`
