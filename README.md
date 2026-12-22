# EduPredict

An explainable machine learning project that identifies students at risk of failing. Data Science course, submitted to Sir Fiaz Gul by Aamna Qureshi (FA23-BCS-002) and Hira Khurshid (FA23-BCS-038).

| Item | Where |
|---|---|
| Notebook (complete pipeline, already executed) | `notebooks/EduPredict.ipynb` |
| Report and slides | `docs/` |
| Android app | `EduPredict.apk` |
| Same app as a web page | `app/index.html` |
| Tables, figures, data dictionary, trained models | `outputs/` |

## Run it again

```
pip install -r requirements.txt
python src/build_notebook.py   # trains everything and writes the notebook (about 10 minutes)
python src/export_app.py       # puts the models into the app
node src/test_app.js           # checks the app against Python
python src/build_docs.py       # report and slides
bash android/build.sh          # APK (needs the Android SDK and Java)
```

`src/pipeline.py` is the source of the notebook. In Google Colab, upload the notebook and uncomment the install line; it downloads the dataset itself.

Edit `app/template.html`, not `app/index.html`, which is generated.
