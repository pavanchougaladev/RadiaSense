"""Training-loop starter: dataset should yield (image tensor, target dict) pairs."""
import torch
from .aimr_model import build_aimr_maskrcnn

def train(model, train_loader, device="cuda", epochs=5, lr=1e-4):
    model.to(device); model.train()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr)
    history=[]
    for epoch in range(epochs):
        running=0.0; steps=0
        for images,targets in train_loader:
            images=[im.to(device) for im in images]
            targets=[{k:v.to(device) for k,v in t.items()} for t in targets]
            loss_dict=model(images,targets); loss=sum(loss_dict.values())
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            running+=float(loss.detach()); steps+=1
        history.append({"epoch":epoch+1,"loss":running/max(steps,1)})
        print(history[-1])
    return history

if __name__=="__main__":
    print("Import train() with your dataset loader; annotated instance masks are required.")
    print("Example model:",build_aimr_maskrcnn(num_classes=2))
