# Oraliq nazorat 2 — kompleks analitik keys

«Ma'lumotlar tahlili» fanidan 2-oraliq nazorat. Onlayn do'kon sotuvlari (Kaggle «US Regional Sales Data», 7 991 buyurtma, 2018-05 … 2020-12) bo'yicha tahlil: chegirma va miqdor/foyda munosabati, haftalik tushum vaqt qatori (STL, ADF/KPSS, ARIMA, Random Forest), kechikkan yetkazishni bashorat qilish va mijoz/mahsulot klasterlari.

## Papka tarkibi
| Fayl | Nima |
|---|---|
| `Oraliq nazorat 2 - Toshpolatov A.docx` / `.pdf` | Hisobot |
| `oraliq2_tahlil.py` | Butun tahlil kodi (taxminan 6 soniyada ishlaydi) |
| `oraliq2_natijalar.json` | Kod natijalari (skript `results.json` nomi bilan yozadi) |
| `figures/` | Hisobotdagi 4 ta rasm |
| `prepare_data.py` | Xom CSV dan `sales_clean.csv` ni hosil qiladi |

## Ishga tushirish
Python 3.13 bilan sinalgan, kutubxona versiyalari `requirements.txt` da.

```bash
pip install -r requirements.txt
# 1) Datasetni Kaggle'dan yuklab, data/US_Regional_Sales_Data.csv sifatida saqlang:
#    https://www.kaggle.com/datasets/talhabu/us-regional-sales-data
# 2) Tozalangan faylni hosil qiling
python prepare_data.py data/US_Regional_Sales_Data.csv data/sales_clean.csv
# 3) Tahlilni ishga tushiring (natijalar joriy papkaga yoziladi)
python oraliq2_tahlil.py data/sales_clean.csv data/US_Regional_Sales_Data.csv
```

Ma'lumot fayllari (`data/*.csv`) litsenziyasi aniq bo'lmagani uchun repoga qo'shilmagan.

## Asosiy xulosalar
- Chegirma buyurtma miqdorini oshirmaydi (Spearman ρ = −0,014, p = 0,20), lekin marjani deyarli 1:1 kamaytiradi.
- Haftalik tushumda trend ham, ahamiyatli mavsumiylik ham yo'q; oddiy o'rtacha murakkab modellar bilan teng.
- Kechikkan yetkazishni oldindan bashorat qilib bo'lmadi (ROC-AUC ≈ 0,5); mijozlar klasterlari aniq ajralmaydi.
