# Joriy nazorat — amaliy loyiha, 2-qism

«Ma'lumotlar tahlili» fanidan amaliy loyihaning 2-qismi: onlayn do'kon oylik tushumini modellashtirish, prognozlash va biznes xulosalar. 1-qismda tozalangan ma'lumot (Kaggle «US Regional Sales Data») ishlatiladi.

## Papka tarkibi
| Fayl | Nima |
|---|---|
| `joriy_nazorat_2.ipynb` | Butun tahlil (natijalari bilan, ~20 soniyada ishlaydi) |
| `results_joriy2.json` | Hisobotdagi hamma raqam shu fayldan olingan |
| `Joriy nazorat 2 - Toshpolatov A.docx` / `.pdf` | Hisobot |
| `Joriy nazorat 2 taqdimot - Toshpolatov A.docx` / `.pdf` | Taqdimot |
| `figures/` | Notebook yaratgan grafiklar |
| `prepare_data.py` | Xom CSV dan `sales_clean.csv` ni hosil qiladi |

## Nima qilingan
- Vazifa: oylik tushum prognozi (haftalik qator bilan tekshirilgan).
- Modellar: o'rtacha, naive, o'tgan yil (bazaviy); ARIMA, SARIMA, chiziqli regressiya, Random Forest, Gradient Boosting, Prophet.
- Tekshiruv: vaqt bo'yicha bo'lish (25 oy / 6 oy), kengayuvchi oyna (bir oy oldinga, 13 marta), haftalik qatorda 5 oyna; metrikalar MAE, RMSE, MAPE, R².
- Natija: hech bir model oddiy o'rtachadan statistik jihatdan ahamiyatli yaxshi emas; kelgusi 6 oy uchun prognoz — oyiga 2,36 mln $ (95% oraliq 1,89–2,82 mln $).

## Ishga tushirish
Python 3.13 bilan sinalgan, versiyalar `requirements.txt` da.

```bash
pip install -r requirements.txt
# 1) Datasetni Kaggle'dan yuklab, data/US_Regional_Sales_Data.csv sifatida saqlang:
#    https://www.kaggle.com/datasets/talhabu/us-regional-sales-data
# 2) Tozalangan faylni hosil qiling (1-qismdagi tozalash qadamlari bilan bir xil)
python prepare_data.py data/US_Regional_Sales_Data.csv data/sales_clean.csv
# 3) Notebookni oching va hamma kataklarni ishga tushiring
jupyter notebook joriy_nazorat_2.ipynb
```

Ma'lumot fayllari (`data/*.csv`) litsenziyasi aniq bo'lmagani uchun repoga qo'shilmagan. Tasodifiy jarayonlar uchun `random_state = 0`.
