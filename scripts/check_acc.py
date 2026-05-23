import torch
from ml.models import get_model
from ml.config.config import ModelConfig
from ml.data.dataloader import get_dataloaders
from ml.training.evaluator import Evaluator

def quick_eval():
    device = torch.device('cpu')
    model = get_model(ModelConfig.BACKBONE, 2, pretrained=True)
    model.load(ModelConfig.model_path(), device='cpu')
    dataloaders = get_dataloaders()
    evaluator = Evaluator(model, device)
    metrics = evaluator.evaluate(dataloaders['test'])
    print(f"FINAL ACCURACY: {metrics['accuracy']:.4f}")

if __name__ == "__main__":
    quick_eval()
