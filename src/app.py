import io, torch, joblib, pandas as pd
from fastapi import FastAPI, UploadFile, File, Form
from PIL import Image
from torch import nn
from torchvision import models, transforms as T

classes = ['foot-and-mouth', 'healthy', 'lumpy']
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

model = models.efficientnet_v2_s()
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 3)
model.load_state_dict(torch.load('models/effnetv2_best.pt', map_location='cpu'))
model.eval()
from xgboost import XGBClassifier
sm = joblib.load('models/symptom_meta.joblib')
sm['xgb'] = XGBClassifier()
sm['xgb'].load_model('models/xgb_model.json')

app = FastAPI(title="Livestock Health")

@app.post("/predict")
async def predict(photo: UploadFile = File(...), symptoms: str = Form(...),
                  age: int = Form(...), temperature: float = Form(...)):
    image = Image.open(io.BytesIO(await photo.read())).convert('RGB')
    with torch.no_grad():
        probs = model(tf(image).unsqueeze(0)).softmax(1)[0].tolist()
    img = dict(zip(classes, probs))

    row = pd.DataFrame(0, index=[0], columns=sm['columns'], dtype=float)
    for name in symptoms.split(','):
        name = name.strip().lower()
        if name in row.columns:
            row[name] = 1
    row['age'] = age
    row['temperature'] = temperature
    sym = dict(zip(sm['le'].classes_, sm['xgb'].predict_proba(row)[0].tolist()))
    top = max(sym, key=sym.get)

    if top in ['anthrax', 'blackleg'] and sym[top] > 0.8:
        result, urgency = top, 'HIGH'
    elif img['healthy'] > 0.7:
        result = 'photo looks healthy, but symptoms suggest possible ' + top
        urgency = 'MEDIUM'
    else:
        fmd = 0.6 * img['foot-and-mouth'] + 0.4 * sym['foot and mouth']
        lsd = 0.6 * img['lumpy'] + 0.4 * sym['lumpy virus']
        result = 'foot and mouth' if fmd > lsd else 'lumpy virus'
        urgency = 'HIGH' if max(fmd, lsd) > 0.6 else 'MEDIUM'

    note = ''
    if (img['foot-and-mouth'] > 0.7 and sym['foot and mouth'] < 0.1) or (img['lumpy'] > 0.7 and sym['lumpy virus'] < 0.1):
        note = 'Photo and symptoms do not match. Please show the animal to a vet.'
    return {'result': result, 'urgency': urgency, 'advice': 'Please confirm with a vet.', 'note': note, 'image': img, 'symptoms': sym}



from fastapi.responses import FileResponse

@app.get("/")
def home():
    return FileResponse('src/index.html')

@app.get("/symptoms")
def symptom_list():
    return [c for c in sm['columns'] if c not in ('age', 'temperature')]
