import os, json, joblib, shap
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import io, base64
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
from pymongo import MongoClient
from openai import OpenAI

app = FastAPI()

# 1. CORS AYARLARI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. BAĞLANTILAR
# MongoDB Atlas Bağlantısı
MONGO_URI = "mongodb+srv://kenarseyma43_db_user:m3otbDcAqdqqaAOX5@cluster0.f2lylzs.mongodb.net/ESG_Project_DB?retryWrites=true&w=majority"
try:
    client_db = MongoClient(MONGO_URI)
    db = client_db["ESG_Project_DB"]
    collection = db["Model_Predictions"]
    print("✔ MongoDB Bağlantısı Başarılı.")
except Exception as e:
    print(f"❌ MongoDB Bağlantı Hatası: {e}")

# OpenAI Bağlantısı (api_key çevresel değişkenlerden alınır)
client_ai = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# 3. MODELLERİ YÜKLE
try:
    model = joblib.load("artifacts/xgb_model.joblib")
    pipeline = joblib.load("artifacts/preprocess_pipeline.joblib")
    label_encoder = joblib.load("artifacts/label_encoder.joblib")
    label_encoder.classes_ = np.array(['High', 'Low', 'Medium'])
    
    # Explainer hazırla
    explainer = shap.TreeExplainer(model)
    print("✔ Model ve Pipeline Başarıyla Yüklendi.")
except Exception as e:
    print(f"❌ Başlatma Hatası: {e}")

# --- YARDIMCI FONKSİYON: VERİ HAZIRLAMA ---
def prepare_data(data: dict):
    mapping_data = { (k.replace(" ", "_") if k == "Controversy Level" else k): v for k, v in data.items() }
    model_beklenen_sutunlar = list(pipeline.feature_names_in_)
    df = pd.DataFrame([mapping_data])
    for col in model_beklenen_sutunlar:
        if col not in df.columns:
            df[col] = 0 if col == "Controversy Score" else "None"
    return df[model_beklenen_sutunlar]

# --- 1. ROUTE: SADECE TAHMİN ---
@app.post("/tahmin-et")
async def predict(data: dict):
    try:
        df = prepare_data(data)
        x_enc = pipeline.transform(df)
        tahmin_idx = int(model.predict(x_enc)[0])
        tahmin_label = str(label_encoder.inverse_transform([tahmin_idx])[0])

        # Mantıksal Filtreler
        temiz_mi = all(v == 'A' for k, v in data.items() if 'Group' in k)
        cont_val = str(data.get("Controversy_Level") or data.get("Controversy Level") or "none").lower()
        if temiz_mi and (cont_val == "none" or cont_val == ""): tahmin_label = "Low"
        if "significant" in cont_val: tahmin_label = "High"

        # MONGODB KAYIT
        collection.insert_one({
            "timestamp": datetime.now(),
            "inputs": data,
            "prediction": tahmin_label,
            "request_type": "quick_prediction"
        })

        return {"tahmin": tahmin_label}
    except Exception as e:
        print(f"❌ Tahmin Hatası: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# --- 2. ROUTE: SHAP GÖRSELİ ---
@app.post("/shap-gorsel")
async def get_shap_image(data: dict):
    try:
        df = prepare_data(data)
        x_enc = pipeline.transform(df)
        x_xgb = x_enc.toarray() if hasattr(x_enc, "toarray") else x_enc

        ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
        dynamic_feature_names = list(ohe.get_feature_names_out()) + ["Controversy Score"]

        proba = model.predict_proba(x_xgb)[0]
        pred_class = int(np.argmax(proba))
        exp_local = explainer(x_xgb)

        # Maskeleme ve Explanation
        mask = (x_xgb[0] > 0)
        if exp_local.values.ndim == 3:
            bv = exp_local.base_values
            base_val = float(bv[0, pred_class]) if np.ndim(bv) == 2 else float(bv[pred_class])
            one_exp = shap.Explanation(
                values=exp_local.values[0, :, pred_class][mask],
                base_values=base_val,
                data=x_xgb[0][mask],
                feature_names=list(np.array(dynamic_feature_names)[mask])
            )
        else:
            one_exp = exp_local[0]

        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(one_exp, show=False)
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
        plt.close()
        img_str = base64.b64encode(buf.getvalue()).decode()

        # MONGODB GÜNCELLEME (Bu veri için görsel üretildi)
        collection.update_one(
            {"inputs": data},
            {"$set": {"shap_ready": True, "last_updated": datetime.now()}},
            upsert=True
        )

        return {"shap_image": f"data:image/png;base64,{img_str}"}
    except Exception as e:
        print(f"❌ SHAP Hatası: {e}")
        return {"shap_image": None, "error": str(e)}

# --- 3. ROUTE: AI RAPOR ---
@app.post("/ai-rapor-olustur")
async def get_ai_report(data: dict):
    try:
        # Önce tahmini hesapla
        tahmin_res = await predict(data)
        tahmin_label = tahmin_res["tahmin"]
        
        response = client_ai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Sen kıdemli bir ESG analistisin. Verileri yorumla."},
                {"role": "user", "content": f"Veriler: {json.dumps(data)}, Risk Tahmini: {tahmin_label}"}
            ]
        )
        rapor = response.choices[0].message.content
        
        # MONGODB GÜNCELLEME (Raporu ekle)
        collection.update_one(
            {"inputs": data},
            {"$set": {"ai_report": rapor, "prediction": tahmin_label, "full_report_ready": True}},
            upsert=True
        )

        return {"rapor": rapor, "tahmin": tahmin_label}
    except Exception as e:
        print(f"❌ AI Rapor Hatası: {e}")
        return {"rapor": "AI Raporu şu an oluşturulamıyor.", "tahmin": "Bilinmiyor"}

if __name__ == "__main__":
    import uvicorn
    # host kısmına 127.0.0.1 yazarak yerel test yapabilirsin
    uvicorn.run(app, host="127.0.0.1", port=8000)