"""Train 12-flag photo-quality MLP head on frozen DeIT embeddings, 5-fold CV + full fit."""
import os, json, time, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, f1_score
ROOT=os.environ.get('PAWSPARK_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); DATA=os.environ.get('PAWSPARK_DATA', os.path.join(ROOT,'data','csv')); OUT=os.environ.get('PAWSPARK_OUT', os.path.join(ROOT,'out')); os.makedirs(OUT, exist_ok=True)
FLAGS=["Subject Focus","Eyes","Face","Near","Action","Accessory","Group","Collage","Human","Occlusion","Info","Blur"]
df=pd.read_csv(os.path.join(DATA,'petfinder-pawpularity-score/train.csv'))
E=np.load(os.path.join(OUT,'paw_emb_deit.npy')).astype(np.float32)
F=df[FLAGS].values.astype(np.float32); y=df.Pawpularity.values.astype(np.float32)
torch.set_num_threads(2)
class FlagHead(nn.Module):
    def __init__(self,d=192):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(d,256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
                                 nn.Linear(256,128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.1))
        self.flags=nn.Linear(128,12)
    def forward(self,x): return self.flags(self.trunk(x))
def train_model(Xtr,Ftr,Xva=None,Fva=None,epochs=45,seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    model=FlagHead(); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=2e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    ds=TensorDataset(torch.tensor(Xtr),torch.tensor(Ftr)); dl=DataLoader(ds,batch_size=256,shuffle=True,num_workers=0)
    bce=nn.BCEWithLogitsLoss(); best=(1e9,0,None); hist=[]
    for ep in range(1,epochs+1):
        model.train(); tot=0
        for xb,fb in dl:
            opt.zero_grad(); loss=bce(model(xb),fb); loss.backward(); opt.step(); tot+=loss.item()*len(xb)
        sched.step()
        if Xva is not None:
            model.eval()
            with torch.no_grad(): pv=torch.sigmoid(model(torch.tensor(Xva))).numpy()
            lossv=float(bce(torch.tensor(pv).clamp(1e-6,1-1e-6).logit(), torch.tensor(Fva)).item())
            aucs=[roc_auc_score(Fva[:,i],pv[:,i]) for i in range(12)]
            if lossv<best[0]: best=(lossv,ep,pv.copy())
            if ep%15==0: print(f'ep {ep} train {tot/len(ds):.4f} val {lossv:.4f} auc {np.mean(aucs):.4f}',flush=True)
    return model,best

kf=KFold(5,shuffle=True,random_state=42); splits=list(kf.split(E)); oof=np.zeros_like(F); best_epochs=[]
for fold,(tr,va) in enumerate(splits):
    mu=E[tr].mean(0); sd=E[tr].std(0)+1e-6
    Xtr=(E[tr]-mu)/sd; Xva=(E[va]-mu)/sd
    model,best=train_model(Xtr,F[tr],Xva,F[va],epochs=45,seed=fold)
    oof[va]=best[2]; best_epochs.append(best[1])
    print('fold',fold,'best epoch',best[1],'loss',round(best[0],4),flush=True)
per_auc={FLAGS[i]:round(float(roc_auc_score(F[:,i],oof[:,i])),4) for i in range(12)}
per_f1={FLAGS[i]:round(float(f1_score(F[:,i],(oof[:,i]>=0.5).astype(int))),4) for i in range(12)}
metrics={'macro_auc':round(float(np.mean(list(per_auc.values()))),4),'per_flag_auc':per_auc,'per_flag_f1@0.5':per_f1,'best_epochs':best_epochs}
print(json.dumps(metrics,indent=1)); np.save(os.path.join(OUT,'paw_oof_flag_probs.npy'),oof.astype(np.float32))
json.dump(metrics,open(os.path.join(OUT,'flag_head_cv.json'),'w'),indent=1)
# full fit
mu=E.mean(0); sd=E.std(0)+1e-6
model,_=train_model((E-mu)/sd,F,None,None,epochs=45,seed=123)
torch.save({'state_dict':model.state_dict(),'mu':mu,'sd':sd},os.path.join(OUT,'paw_flag_head.pt'))
print('saved full flag head')
