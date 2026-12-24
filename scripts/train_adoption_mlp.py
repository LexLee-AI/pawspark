"""Browser-deployable Adoption Speed MLP on 49 features; 5-fold CV + ONNX export."""
import os, json, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
ROOT=os.environ.get('PAWSPARK_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); DATA=os.environ.get('PAWSPARK_DATA', os.path.join(ROOT,'data','csv')); OUT=os.environ.get('PAWSPARK_OUT', os.path.join(ROOT,'out')); os.makedirs(OUT, exist_ok=True)
df=pd.read_csv(os.path.join(DATA,'petfinder-adoption-prediction/train/train.csv'))
y=df.AdoptionSpeed.values.astype(int)
num_cols=['Age','Quantity','Fee','VideoAmt','PhotoAmt','has_name','name_len','desc_len','desc_words','age_is_0','free']
cat_cols=['Type','MaturitySize','FurLength','Vaccinated','Dewormed','Sterilized','Health','Gender','State']
Xnum=pd.DataFrame({'Age':df.Age,'Quantity':df.Quantity,'Fee':df.Fee,'VideoAmt':df.VideoAmt,'PhotoAmt':df.PhotoAmt,
 'has_name':(df.Name.fillna('No Name Yet').str.strip()!='No Name Yet').astype(float),'name_len':df.Name.fillna('').str.len(),
 'desc_len':df.Description.fillna('').str.len(),'desc_words':df.Description.fillna('').str.split().str.len(),
 'age_is_0':(df.Age==0).astype(float),'free':(df.Fee==0).astype(float)})
Xcat=df[cat_cols].astype(str)
sc=StandardScaler().fit(Xnum); oh=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(Xcat)
X=np.hstack([sc.transform(Xnum),oh.transform(Xcat)]).astype(np.float32)
cats=[list(map(str,c)) for c in oh.categories_]
torch.set_num_threads(2)
class M(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(0.2),nn.Linear(64,32),nn.LayerNorm(32),nn.GELU(),nn.Linear(32,5))
    def forward(self,x): return self.net(x)
def train_fold(Xtr,ytr,Xva=None,yva=None,epochs=70,seed=0):
    torch.manual_seed(seed); m=M(X.shape[1]); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs); ce=nn.CrossEntropyLoss()
    dl=DataLoader(TensorDataset(torch.tensor(Xtr),torch.tensor(ytr)),batch_size=512,shuffle=True)
    best=(1e9,0,None)
    for ep in range(1,epochs+1):
        m.train()
        for xb,yb in dl:
            opt.zero_grad(); loss=ce(m(xb),yb); loss.backward(); opt.step()
        sched.step()
        if Xva is not None:
            m.eval()
            with torch.no_grad():
                logits=m(torch.tensor(Xva)); lv=float(ce(logits,torch.tensor(yva)).item())
            if lv<best[0]: best=(lv,ep,logits.numpy())
    return m,best
skf=StratifiedKFold(5,shuffle=True,random_state=42); oof=np.zeros(len(y),dtype=int); best_eps=[]
for fold,(tr,va) in enumerate(skf.split(X,y)):
    m,best=train_fold(X[tr],y[tr],X[va],y[va],seed=fold); pred=best[2].argmax(1); oof[va]=pred; best_eps.append(best[1])
    print('fold',fold,'best',best[1],'acc',round(float((pred==y[va]).mean()),4),flush=True)
metrics={'acc':round(float(accuracy_score(y,oof)),4),'macro_f1':round(float(f1_score(y,oof,average='macro')),4),
 'qwk':round(float(cohen_kappa_score(y,oof,weights='quadratic')),4),'confusion':confusion_matrix(y,oof).tolist(),'best_epochs':best_eps}
print(metrics)
# full fit at median best epoch
ep=int(np.median(best_eps)); m,_=train_fold(X,y,epochs=max(ep,35),seed=123)
m.eval(); torch.save({'state_dict':m.state_dict(),'num_cols':num_cols,'cat_cols':cat_cols,'categories':cats,
 'num_mean':sc.mean_.tolist(),'num_scale':sc.scale_.tolist()},os.path.join(OUT,'adopt_mlp.pt'))
# export ONNX
torch.onnx.export(m,torch.randn(1,X.shape[1]),os.path.join(OUT,'adopt_mlp.onnx'),input_names=['features'],output_names=['logits'],opset_version=17,dynamic_axes={'features':{0:'batch'},'logits':{0:'batch'}})
json.dump({'features':{'numeric':num_cols,'categorical':cat_cols,'categories':cats,'num_mean':sc.mean_.tolist(),'num_scale':sc.scale_.tolist()},'classes':[0,1,2,3,4],'cv_metrics':metrics},open(os.path.join(OUT,'adopt_mlp_model.json'),'w'),indent=1)
np.save(os.path.join(OUT,'adopt_oof_mlp.npy'),oof.astype(np.int8))
print('saved onnx',os.path.getsize(os.path.join(OUT,'adopt_mlp.onnx')))
